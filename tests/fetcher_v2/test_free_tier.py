"""Staying inside Open-Meteo's free allowance: the cost plan, the start check, the
fresh-file check, pacing by cost, Retry-After, the run record and the two workflows.

No mocks. Recorded real answers (this machine, api.open-meteo.com), replayed with their
own rate-limit headers by the local servers in _replay.py:

  om_cost_probes.json                 URL and rate-limit headers of 13 requests of different
                                      shapes, 11 Dec 2026 23:50 UTC. They are the 13 priced
                                      probes of the free-tier study, sent again because the
                                      study kept the bodies and not the headers.
  om_models_verify_low_allowance.json the fetcher's model-check request and its answer, 11 Dec
                                      2026 23:49 UTC, when 104.36 weighted calls were left of
                                      the day (X-RateLimit-Window 86400).
  om_models_verify_minute_window.json the same request on 12 Dec 2026 just after the daily
                                      reset: the header reports the minute window (60 s).
  om_daily_15pts.json.gz              the daily request the fetcher made until the trim of
                                      12 Dec 2026 (15 variables, 16 + 3 days) for five
                                      three-point resorts (15 points) and its answer.

The 429 answer with Retry-After is not recorded: nobody has been refused with that header
in view yet. Its text is the minute-limit message in Open-Meteo's server source.

test_live_five_resorts makes real requests (40 weighted calls since the trim; 80 before
it) and runs only with FETCH_LIVE_OM=1 and FETCH_LIVE_OUT set to a scratch path. Run on
12 Dec 2026 00:05 UTC, before the trim, it passed: 80.036 planned, 80.036 charged, no retries.
"""

from __future__ import annotations

import ast
import gzip
import json
import logging
import math
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone

import pytest

from _replay import InterceptProxy, ReplayServer
from conftest import REPO, fixture_bytes, load_fixture

PROBES = load_fixture("om_cost_probes.json")["probes"]
LOW = load_fixture("om_models_verify_low_allowance.json")
MINUTE = load_fixture("om_models_verify_minute_window.json")
DAILY15 = load_fixture("om_daily_15pts.json.gz")
REFRESH_YML = (REPO / ".github" / "workflows" / "refresh_v2.yml").read_text()
MONITOR_YML = (REPO / ".github" / "workflows" / "monitor.yml").read_text()
MINUTE_LIMIT = b'{"error":true,"reason":"Minutely API request limit exceeded. Please try again in one minute."}'
FIVE = "Alta,Whistler Blackcomb,Zermatt,Baqueira-Beret,Niseko United"


def _rate_headers(rec):
    return {k: v for k, v in rec["headers"].items() if k.startswith("X-RateLimit") and v is not None}


# ----------------------------------------------------------------------------- cost plan


def test_thirteen_probes_were_recorded():
    assert len(PROBES) == 13
    assert all(p["url"].startswith("https://api.open-meteo.com/v1/forecast?") for p in PROBES)
    assert len({p["headers"]["X-RateLimit-Cost"] for p in PROBES}) >= 6      # different shapes, different prices


@pytest.mark.parametrize("probe", PROBES, ids=[p["name"] for p in PROBES])
def test_om_weight_equals_the_cost_open_meteo_charged(f, probe):
    charged = float(probe["headers"]["X-RateLimit-Cost"])
    assert f.om_url_weight(probe["url"]) == pytest.approx(charged, abs=1e-5)


def test_model_check_costs_what_the_plan_says(f):
    for rec in (LOW, MINUTE):
        assert rec["url"] == f._om_verify_url()
        assert f.om_url_weight(rec["url"]) == float(rec["headers"]["X-RateLimit-Cost"]) == 2.0


def test_batched_request_costs_the_sum_of_its_points(f):
    """15 points in one request: Open-Meteo charged 15 times the one-point price."""
    assert len(DAILY15["url"].split("latitude=")[1].split("&")[0].split(",")) == 15 == len(DAILY15["body"])
    charged = float(DAILY15["headers"]["X-RateLimit-Cost"])
    assert f.om_url_weight(DAILY15["url"]) == pytest.approx(charged, abs=1e-4)
    n_vars = len(DAILY15["url"].split("&daily=")[1].split("&")[0].split(","))
    assert n_vars == 15 and "forecast_days=16&past_days=3" in DAILY15["url"]
    assert charged == pytest.approx(15 * f.om_weight(n_vars, 19), abs=1e-4)


def test_om_weight_formula(f):
    assert f.om_weight(5, 7) == 1.0                          # never under 1 a point
    assert f.om_weight(25, 10) == 2.5
    assert f.om_weight(15, 19) == pytest.approx(1.5 * 19 / 14)
    assert f.om_weight(25, 10, 90) == 225.0


def test_planned_cost_of_the_full_roster(f):
    R = f.build_resorts()
    assert len(R) == 308
    assert round(f.planned_run_cost(R), 1) == 1724.1         # it was 3,348.5 before the trim
    one = [r for r in R if r["name"] == "Alta"]              # a three-point resort
    assert round(f.planned_run_cost(one), 3) == round(2 + 3 * 1.0 + 2 * 1.0 + 1.6 + 1, 3) == 9.6
    hill = [r for r in R if r["name"] == "Asessippi"]        # a small hill: one point
    assert round(f.planned_run_cost(hill), 3) == round(2 + 9 * 18 / 140 + 1.6 + 1, 3) == 5.757
    assert f.planned_run_cost([]) == 2.0                     # the model check alone
    assert [k for k, _ in f.OM_FORECAST_CALLS] == ["daily_base", "daily_mid", "daily_top", "daily_hill",
                                                   "hourly_core", "hourly_top"]


RUN_COST_CEILING = 2000


def test_one_run_costs_no_more_than_the_ceiling(f):
    """The standing rule for adding resorts: one run costs 2,000 weighted calls or less.
    Then the five starts a 5.5-hour gap allows in one UTC day fit the 10,000 a day, and a
    run plus its retry fit the 5,000 an hour. A roster that passes the ceiling fails here,
    in the pull request that adds the resorts, and the schedule has to drop to three runs."""
    planned = f.planned_run_cost(f.build_resorts())
    assert planned <= RUN_COST_CEILING
    assert 5 * RUN_COST_CEILING <= 10_000 and 2 * RUN_COST_CEILING <= 5_000


# ----------------------------------------------------------------------------- whole runs


def _run(tmp_path, rules, only=None, out=None, timeout=240, **env_extra):
    cert_dir = tmp_path / "certs"
    cert_dir.mkdir(exist_ok=True)
    out = out or tmp_path / "out.json"
    with InterceptProxy(rules, str(cert_dir)) as proxy:
        env = proxy.env(dict(os.environ))
        env.pop("FETCH_MIN_AGE_H", None)
        env.update({"FETCH_RUN_BUDGET_S": "120", "FETCH_OM_RESERVE_S": "100"})
        env.update(env_extra)
        cmd = [sys.executable, str(REPO / "scripts" / "fetch_data_v2.py"), "--out", str(out)]
        if only:
            cmd += ["--only", only]
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout, cwd=str(REPO))
        log = [e for e in proxy.log if "host" in e]
    return p, log, out


def _verify_rule(rec):
    return {"host": "open-meteo", "path": "models=", "mode": "replay",
            "body": json.dumps(rec["body"]).encode(), "headers": _rate_headers(rec)}


DAILY_LIMIT = {"host": "open-meteo", "mode": "status", "code": 429, "body": fixture_bytes("om_error_daily_limit.json")}
ELSEWHERE_404 = {"host": "", "mode": "status", "code": 404}     # every other provider: a quick, final no


def _run_record(stderr):
    """The run's open_meteo record, as the fetcher logs it before validating."""
    m = re.findall(r"\[INFO\] Open-Meteo: (\{.*\})", stderr)
    assert len(m) == 1, stderr[-2000:]
    return ast.literal_eval(m[0])


def test_start_check_refuses_a_run_the_allowance_cannot_cover(f, tmp_path):
    """The whole roster against the recorded answer of 11 Dec, when the day had 104.36
    weighted calls left: one request (the model check), then exit 4 with nothing written
    and no other host asked."""
    left = float(LOW["headers"]["X-RateLimit-Remaining"])
    assert LOW["headers"]["X-RateLimit-Window"] == "86400"
    assert left < f.planned_run_cost(f.build_resorts()) * f.OM_START_MARGIN
    p, log, out = _run(tmp_path, [_verify_rule(LOW), ELSEWHERE_404])
    assert p.returncode == f.EXIT_NOT_STARTED == 4, p.stderr[-2000:]
    assert [(e["host"], "models=" in e["query"]) for e in log] == [("open-meteo.replay.invalid", True)]
    assert not out.exists() and list(tmp_path.glob("out*")) == []
    assert "Not started: Open-Meteo reports 104.356 weighted calls left, this run needs 1810.3" in p.stderr
    assert "file NOT written" not in p.stderr                 # it never got as far as validating


def test_start_check_lets_a_run_start_when_enough_is_left(f, tmp_path):
    """The same recorded answer, one resort: 9.6 planned against 104.36 left, so it starts."""
    alta = [r for r in f.build_resorts() if r["name"] == "Alta"]
    assert f.planned_run_cost(alta) * f.OM_START_MARGIN < float(LOW["headers"]["X-RateLimit-Remaining"])
    p, log, out = _run(tmp_path, [_verify_rule(LOW), DAILY_LIMIT, ELSEWHERE_404], only="Alta")
    om = [e for e in log if "open-meteo" in e["host"]]
    assert len(om) == 2, p.stderr[-2000:]                     # the model check, then the first forecast request
    assert "models=" in om[0]["query"] and "daily=" in om[1]["query"]
    assert p.returncode == f.EXIT_OM_QUOTA and "Not started" not in p.stderr
    rec = _run_record(p.stderr)
    assert rec["requests"] == 2 and rec["weighted_calls"] == 2.0
    assert rec["planned_weighted_calls"] == round(f.planned_run_cost(alta), 3)
    assert rec["remaining_at_start"] == rec["remaining_at_end"] == 104.356445
    assert rec["remaining_window_s_at_start"] == rec["remaining_window_s_at_end"] == 86400.0


def test_minute_window_answer_does_not_stop_a_run(f, tmp_path):
    """Just after the daily reset Open-Meteo reports its minute window (600 a minute), the
    tightest of the three. That number says nothing about the day, so the run carries on
    even though it is smaller than the roster's cost."""
    left = float(MINUTE["headers"]["X-RateLimit-Remaining"])
    assert MINUTE["headers"]["X-RateLimit-Window"] == "60" and left <= 600
    assert left < f.planned_run_cost(f.build_resorts())
    p, log, out = _run(tmp_path, [_verify_rule(MINUTE), DAILY_LIMIT, ELSEWHERE_404])
    om = [e for e in log if "open-meteo" in e["host"]]
    assert len(om) == 2 and "Not started" not in p.stderr, p.stderr[-2000:]
    assert p.returncode == f.EXIT_OM_QUOTA
    rec = _run_record(p.stderr)
    assert rec["remaining_at_start"] == left and rec["remaining_window_s_at_start"] == 60.0
    assert rec["planned_weighted_calls"] == 1724.1


def test_no_header_means_carry_on_as_before(f, tmp_path):
    """A host that sends no rate-limit headers: no start check, and the record says null
    instead of a worked-out number."""
    rule = dict(_verify_rule(LOW), headers={})
    p, log, out = _run(tmp_path, [rule, DAILY_LIMIT, ELSEWHERE_404], only="Alta")
    assert p.returncode == f.EXIT_OM_QUOTA and "Not started" not in p.stderr
    rec = _run_record(p.stderr)
    assert rec["weighted_calls"] is None
    assert rec["remaining_at_start"] is None and rec["remaining_at_end"] is None
    assert rec["remaining_window_s_at_start"] is None and rec["remaining_window_s_at_end"] is None
    assert rec["planned_weighted_calls"] == 9.6


def test_remaining_without_its_window_does_not_stop_a_run(f, tmp_path):
    """The recorded low-allowance answer sent without X-RateLimit-Window: the number cannot
    be told from the minute figure (at most 600, always under a full run's cost), so the
    whole roster carries on. Refusing here would skip every run, cleanly and unnoticed."""
    headers = {k: v for k, v in _rate_headers(LOW).items() if k != "X-RateLimit-Window"}
    assert set(headers) == {"X-RateLimit-Limit", "X-RateLimit-Remaining", "X-RateLimit-Cost", "X-RateLimit-Reset"}
    assert float(headers["X-RateLimit-Remaining"]) < f.planned_run_cost(f.build_resorts())
    p, log, out = _run(tmp_path, [dict(_verify_rule(LOW), headers=headers), DAILY_LIMIT, ELSEWHERE_404])
    om = [e for e in log if "open-meteo" in e["host"]]
    assert len(om) == 2 and "Not started" not in p.stderr, p.stderr[-2000:]
    assert p.returncode == f.EXIT_OM_QUOTA
    rec = _run_record(p.stderr)
    assert rec["remaining_at_start"] == 104.356445 and rec["remaining_window_s_at_start"] is None



def _real_file_updated(tmp_path, hours_ago):
    """A copy of a real file the fetcher wrote, with its update time set that long ago."""
    doc = load_fixture("forecasts_v2_replay_smoke.json.gz")
    when = datetime.now(timezone.utc) - timedelta(hours=hours_ago)
    doc["updated"] = when.strftime("%Y-%m-%dT%H:%M:%SZ")
    path = tmp_path / "forecasts_v2.json"
    path.write_text(json.dumps(doc))
    return path


@pytest.mark.parametrize("hours_ago,gap", [(2, "11"), (5, "5.5")])      # 5.5 is what the workflow sets
def test_fresh_file_check_ends_the_run_before_any_request(f, tmp_path, hours_ago, gap):
    path = _real_file_updated(tmp_path, hours_ago)
    before = path.read_bytes()
    p, log, out = _run(tmp_path, [ELSEWHERE_404], out=path, FETCH_MIN_AGE_H=gap)
    assert p.returncode == 4, p.stderr[-2000:]
    assert log == []                                          # zero requests, to anyone
    assert path.read_bytes() == before
    assert "Not started" in p.stderr and f"{hours_ago}.0 h ago, less than FETCH_MIN_AGE_H={gap}" in p.stderr


@pytest.mark.parametrize("hours_ago,env", [(12, {"FETCH_MIN_AGE_H": "11"}),    # old enough
                                           (6, {"FETCH_MIN_AGE_H": "5.5"}),     # old enough for the workflow's gap
                                           (2, {}),                             # no gap check (manual run)
                                           (2, {"FETCH_MIN_AGE_H": ""})])       # as the workflow passes it
def test_fresh_file_check_lets_a_due_or_manual_run_start(tmp_path, hours_ago, env):
    path = _real_file_updated(tmp_path, hours_ago)
    before = path.read_bytes()
    p, log, out = _run(tmp_path, [DAILY_LIMIT, ELSEWHERE_404], only="Alta", out=path, **env)
    assert [e for e in log if "open-meteo" in e["host"]], p.stderr[-2000:]
    assert p.returncode == 3 and "Not started" not in p.stderr
    assert path.read_bytes() == before                        # a failed run leaves the old file


def test_fresh_file_check_ignores_a_missing_or_broken_file(f, tmp_path):
    assert f.file_age_h(tmp_path / "none.json") is None
    bad = tmp_path / "bad.json"
    for text in ("", "not json", "[]", '{"updated": "yesterday"}', '{"updated": null}'):
        bad.write_text(text)
        assert f.file_age_h(bad) is None, text
    path = _real_file_updated(tmp_path, 7)
    assert f.file_age_h(path) == pytest.approx(7, abs=0.01)
    now = datetime(2026, 11, 27, 18, 0, tzinfo=timezone.utc)
    real = tmp_path / "real.json"
    real.write_bytes(gzip.decompress(fixture_bytes("forecasts_v2_run_20261127T1215Z.json.gz")))
    upd = json.loads(real.read_text())["updated"]
    want = (now - datetime.fromisoformat(upd.replace("Z", "+00:00"))).total_seconds() / 3600
    assert f.file_age_h(real, now) == pytest.approx(want) and 5 < want < 6


# ----------------------------------------------------------------------------- pacing


def test_worst_minute_of_a_full_run_stays_under_600(f):
    """The requests of a full run in the order and batches the run sends them, each
    followed by the pause the pacing gives it, with no time at all spent on the requests
    themselves (the fastest a run can go). No 60 seconds of it hold 600 weighted calls,
    the free tier's limit a minute. A roster or batch size that tips it over fails here."""
    R = f.build_resorts()
    reqs = f.planned_requests(R)
    assert len(reqs) == 51
    assert [k for k, _ in reqs[:2]] == ["models", "daily_base"] and reqs[-1][0] == "models"
    assert sum(c for _, c in reqs) == pytest.approx(f.planned_run_cost(R))
    assert max(reqs, key=lambda x: x[1]) == ("hourly_core", 60.0)   # 30 resorts, base and mid
    t, sent = 0.0, []
    for _, cost in reqs:
        sent.append((t, cost))
        t += max(f.OM_PAUSE_S, cost / f.OM_PACE_PER_S)
    assert t == pytest.approx(193.9, abs=0.05)                # the pacing alone: 3.2 minutes
    worst = max(max(sum(c for u, c in sent if t0 <= u < t0 + 60), sum(c for u, c in sent if t0 - 60 < u <= t0))
                for t0, _ in sent)
    assert worst == pytest.approx(597.3, abs=0.05) and worst < 600


def _local(f, s, url):
    """The same request, addressed to the local replay server."""
    assert url.startswith(f.OM_FREE_URL)
    return s.url + "/v1/forecast" + url[len(f.OM_FREE_URL):]


def test_requests_are_spaced_by_the_cost_open_meteo_reports(f):
    """The recorded 15-point daily answer with its own headers (cost 30.54): the next
    request waits 30.54 / 9 = 3.4 s, not the old fixed second."""
    cost = float(DAILY15["headers"]["X-RateLimit-Cost"])
    assert f.OM_PACE_PER_S == 9 and cost / 9 > 3.3
    f.OM_COUNTER.reset()
    with ReplayServer([{"path": "/v1/forecast", "mode": "replay", "body": json.dumps(DAILY15["body"]).encode(),
                        "headers": _rate_headers(DAILY15)}]) as s:
        url = _local(f, s, DAILY15["url"])
        assert f._om_request(url, 15, attempts=1) == DAILY15["body"]
        assert f._om_request(url, 15, attempts=1) is not None
        gap = s.log[1]["t"] - s.log[0]["t"]
    assert cost / 9 <= gap < cost / 9 + 1.5, gap
    assert f.OM_COUNTER.requests == 2
    assert f.OM_COUNTER.weighted == pytest.approx(2 * cost)
    assert f.OM_COUNTER.last_cost == cost
    assert f.OM_COUNTER.remaining == float(DAILY15["headers"]["X-RateLimit-Remaining"])
    assert f.OM_COUNTER.remaining_window_s == float(DAILY15["headers"]["X-RateLimit-Window"])
    f.OM_COUNTER.reset()


def test_requests_without_the_header_are_spaced_by_their_planned_cost(f):
    """No cost header (a failed request has none either): the wait comes from the request's
    shape, 12 top-point hourly points x 1.6 = 19.2 weighted calls = 2.1 s, and nothing is
    counted as charged."""
    f.OM_COUNTER.reset()
    url = f._om_url("hourly_top", [40.59] * 12, [-111.64] * 12, [2600, 2900, 3200] * 4)
    assert f.om_url_weight(url) == pytest.approx(19.2)
    with ReplayServer([{"path": "/v1/forecast", "mode": "replay", "om": load_fixture("om_hourly_probe.json")}]) as s:
        assert f._om_request(_local(f, s, url), 12, attempts=1) is not None
        assert f._om_request(_local(f, s, url), 12, attempts=1) is not None
        gap = s.log[1]["t"] - s.log[0]["t"]
    assert 19.2 / 9 <= gap < 19.2 / 9 + 1.5, gap
    assert f.OM_COUNTER.weighted is None and f.OM_COUNTER.remaining is None and f.OM_COUNTER.last_cost is None
    f.OM_COUNTER.reset()


def test_small_requests_keep_the_one_second_pause(f):
    assert f.OM_PAUSE_S == 1.0
    with ReplayServer([dict(_verify_rule(LOW), host="")]) as s:
        url = _local(f, s, LOW["url"])
        for _ in range(2):
            assert f._om_request(url, 2, attempts=1) is not None
        gap = s.log[1]["t"] - s.log[0]["t"]
    assert 1.0 <= gap < 2.5, gap                              # cost 2.0: 0.22 s by pace, 1 s by the floor
    f.OM_COUNTER.reset()


# ----------------------------------------------------------------------------- Retry-After


def _logged(f):
    records = []

    class Keep(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    return Keep(), records


def _fetch_429(f, rule, wait_on_429):
    h, records = _logged(f)
    level = f.logger.level
    f.logger.addHandler(h)
    f.logger.setLevel(logging.INFO)
    try:
        with ReplayServer([rule]) as s:
            c = f.HttpCounter()
            t0 = time.monotonic()
            body, _ = f._fetch(s.url + "/d", attempts=2, backoff_s=[8], timeout_s=5, headers=None, counter=c,
                               want_json=True, wait_on_429=wait_on_429)
            el = time.monotonic() - t0
    finally:
        f.logger.removeHandler(h)
        f.logger.setLevel(level)
    return body, el, c, "\n".join(records)


def test_refusal_with_retry_after_waits_that_long_plus_two_seconds(f):
    """Retry-After: 1 on a 429. The wait is 1 + 2 = 3 s: not the 60 s used when the header
    is absent, and not the 8 s backoff either. The header value is logged."""
    rule = {"path": "/d", "mode": "fail_first", "n": 1, "fail_code": 429, "fail_body": MINUTE_LIMIT,
            "fail_headers": {"Retry-After": "1"}, "body": fixture_bytes("om_daily_probe.json")}
    body, el, c, text = _fetch_429(f, rule, wait_on_429=60)
    assert body is not None and c.retries == 1
    assert 3.0 <= el < 6.0, el
    assert "HTTP 429 Retry-After: 1 s" in text and "retry in 3.0s after HTTP 429" in text


def test_refusal_without_retry_after_uses_the_fixed_wait(f):
    """No header: the caller's wait (60 s for Open-Meteo; 9 s here to keep the test short)."""
    rule = {"path": "/d", "mode": "fail_first", "n": 1, "fail_code": 429, "fail_body": MINUTE_LIMIT,
            "body": fixture_bytes("om_daily_probe.json")}
    body, el, c, text = _fetch_429(f, rule, wait_on_429=9)
    assert body is not None and c.retries == 1
    assert 9.0 <= el < 12.0, el
    assert "Retry-After" not in text and "retry in 9s after HTTP 429" in text


def test_open_meteo_requests_ask_for_the_60_second_fallback(f):
    src = (REPO / "scripts" / "fetch_data_v2.py").read_text()
    call = src.split("def _om_request(url, n_points, attempts):")[1].split("def ")[0]
    assert "wait_on_429=60" in call and f.RETRY_AFTER_SLACK_S == 2


def test_rate_limit_headers_of_a_refusal_reach_the_counter(f):
    """Open-Meteo puts X-RateLimit-Remaining on its 429 answers too (server source)."""
    rule = {"path": "/d", "mode": "status", "code": 429, "body": fixture_bytes("om_error_daily_limit.json"),
            "headers": {"X-RateLimit-Remaining": "0.0", "X-RateLimit-Window": "86400", "Retry-After": "40000"}}
    with ReplayServer([rule]) as s:
        c = f.HttpCounter()
        body, info = f._fetch(s.url + "/d", attempts=3, backoff_s=[0], timeout_s=5, headers=None, counter=c,
                              want_json=True, wait_on_429=60, give_up_on=f.OM_GIVE_UP_RE)
        n = len(s.log)
    assert body is None and n == 1 and "Daily API request limit exceeded" in info
    assert (c.remaining, c.remaining_window_s, c.weighted, c.last_cost) == (0.0, 86400.0, None, None)


def test_counter_ignores_headers_that_are_not_numbers(f):
    c = f.HttpCounter()
    for h in (None, {}, {"X-RateLimit-Cost": "abc", "X-RateLimit-Remaining": ""},
              {"X-RateLimit-Cost": "nan", "X-RateLimit-Remaining": "inf"}):
        c.note_headers(h)
    assert (c.weighted, c.remaining, c.remaining_window_s, c.last_cost) == (None, None, None, None)


# ----------------------------------------------------------------------------- validator


def test_health_warns_when_open_meteo_charged_over_the_plan(v, smoke):
    om = smoke["run"]["open_meteo"]
    base = v.health(smoke)

    def over():
        return [p for p in v.health(smoke) if "more than 10% over" in p]

    assert over() == []                                       # an older file without the fields
    om.update({"weighted_calls": 3348.5, "planned_weighted_calls": 3348.5})
    assert over() == []
    om["weighted_calls"] = round(3348.5 * 1.10, 3)            # exactly 10% over is still inside
    assert over() == []
    om["weighted_calls"] = 3700.0
    assert over() == ["Open-Meteo charged 3700 weighted calls, more than 10% over the 3348.5 planned for this run"]
    assert len(v.health(smoke)) == len(base) + 1
    for missing in (None, "3700", True):
        om["weighted_calls"] = missing
        assert over() == []
    assert v.validate(smoke, expected_count=None) == []       # the new fields do not trouble validation


# ----------------------------------------------------------------------------- workflows


def test_refresh_workflow_is_one_two_hourly_schedule_with_a_guard_input():
    import yaml
    doc = yaml.safe_load(REFRESH_YML)
    on = doc[True]                                            # YAML reads the key "on" as true
    assert on["schedule"] == [{"cron": "17 */2 * * *"}]
    assert on["workflow_dispatch"]["inputs"]["guard"]["type"] == "boolean"
    assert on["workflow_dispatch"]["inputs"]["guard"]["default"] is False
    steps = doc["jobs"]["refresh"]["steps"]
    names = [s.get("name") for s in steps]
    assert "Free tier: skip the 06:17 and 18:17 runs" not in names
    fetch = steps[names.index("Fetch forecast data")]
    assert fetch["if"] == "env.NOT_STARTED != '1'"            # set by the hold-back step only
    assert names.index("Hold back after a recent failed run") < names.index("Fetch forecast data")
    assert fetch["env"] == {"AEMET_API_KEY": "${{ secrets.AEMET_API_KEY }}",
                            "FETCH_MIN_AGE_H": "${{ (github.event_name == 'schedule' || inputs.guard) && '5.5' || '' }}"}
    assert "env" not in doc["jobs"]["refresh"]
    for word in ("OPEN_METEO", "HAS_OM_KEY", "SKIP_RUN", "apikey", "paid"):
        assert word not in REFRESH_YML, word


def test_refresh_workflow_treats_exit_4_as_a_clean_skip():
    import yaml
    steps = yaml.safe_load(REFRESH_YML)["jobs"]["refresh"]["steps"]
    by_name = {s.get("name"): s for s in steps}
    run = by_name["Fetch forecast data"]["run"]
    first = run.split('if [ "$CODE" -eq 4 ]; then')[1].split("elif")[0]
    assert "::notice::" in first and 'echo "NOT_STARTED=1" >> "$GITHUB_ENV"' in first
    assert "exit 1" not in first and "sleep" not in first and "python" not in first   # no failure, no retry
    assert by_name["Commit and push if changed"]["if"] == "env.NOT_STARTED != '1'"
    assert by_name["Source health"]["if"] == "env.NOT_STARTED != '1'"
    # the alert steps cannot fire on a skip: one needs the health step, the other a failure
    assert by_name["Raise or update the alert issue on health warnings"]["if"] == "env.HEALTH_WARN == '1'"
    assert by_name["Raise the alert issue on hard failure"]["if"] == "failure()"


def _fetch_step_for_real(tmp_path, rules, updated_hours_ago, **env_extra):
    """The workflow's fetch step, its shell exactly as written, running the real fetcher.
    The step has no --out, so it runs in a copy of scripts/ beside its own data/ folder:
    the fetcher's default output is then that copy's data/forecasts_v2.json, never the
    repo's. `python` is the interpreter running the tests; every host is the replay proxy."""
    import shutil
    import yaml
    steps = yaml.safe_load(REFRESH_YML)["jobs"]["refresh"]["steps"]
    script = {s.get("name"): s for s in steps}["Fetch forecast data"]["run"]
    tree = tmp_path / "repo"
    (tree / "scripts").mkdir(parents=True)
    (tree / "data").mkdir()
    for name in ("fetch_data_v2.py", "validate_forecasts_v2.py", "resorts_canada.py"):
        shutil.copyfile(REPO / "scripts" / name, tree / "scripts" / name)
    data = tree / "data" / "forecasts_v2.json"
    shutil.move(str(_real_file_updated(tmp_path, updated_hours_ago)), data)
    before = data.read_bytes()
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / "python").symlink_to(sys.executable)
    cert_dir = tmp_path / "certs"
    cert_dir.mkdir()
    env_file = tmp_path / "github_env"
    with InterceptProxy(rules, str(cert_dir)) as proxy:
        env = proxy.env(dict(os.environ))
        env.pop("FETCH_MIN_AGE_H", None)
        env.update({"FETCH_RUN_BUDGET_S": "120", "FETCH_OM_RESERVE_S": "100", "GITHUB_ENV": str(env_file),
                    "PATH": f"{bindir}:{env['PATH']}"})
        env.update(env_extra)
        p = subprocess.run(["bash", "-e", "-c", script], env=env, capture_output=True, text=True, timeout=400,
                           cwd=str(tree))
        log = [e for e in proxy.log if "host" in e]
    assert data.read_bytes() == before                        # none of these runs writes a file
    return p, log, env_file.read_text() if env_file.exists() else ""


def test_fetch_step_skips_cleanly_on_a_fresh_file_with_the_real_fetcher(tmp_path):
    """Exit 4 from the gap check, as a scheduled run meets it: no request, a notice, the
    mark for the later steps, and a green step."""
    p, log, marked = _fetch_step_for_real(tmp_path, [ELSEWHERE_404], 2, FETCH_MIN_AGE_H="5.5")
    assert p.returncode == 0, p.stdout + p.stderr[-2000:]
    assert log == [] and marked == "NOT_STARTED=1\n"
    assert "::notice::Run not started" in p.stdout and "retrying" not in p.stdout
    assert p.stderr.count("Not started:") == 1                # the fetcher ran once


def test_fetch_step_skips_cleanly_on_a_low_allowance_with_the_real_fetcher(tmp_path):
    """Exit 4 from the start check (the recorded 104-left answer), on a file that is due."""
    p, log, marked = _fetch_step_for_real(tmp_path, [_verify_rule(LOW), ELSEWHERE_404], 7, FETCH_MIN_AGE_H="5.5")
    assert p.returncode == 0, p.stdout + p.stderr[-2000:]
    assert len(log) == 1 and "models=" in log[0]["query"] and marked == "NOT_STARTED=1\n"
    assert "::notice::Run not started" in p.stdout and "retrying" not in p.stdout


def test_fetch_step_does_not_retry_a_used_up_quota_with_the_real_fetcher(f, tmp_path):
    """Exit 3 for real: Open-Meteo's recorded daily-limit refusal on the first request.
    The whole run produces no forecast, the fetcher exits 3, and the step fails without
    its second attempt (one model check went out, not two)."""
    p, log, marked = _fetch_step_for_real(tmp_path, [DAILY_LIMIT, ELSEWHERE_404], 7, FETCH_MIN_AGE_H="5.5")
    assert p.returncode == 1, p.stdout + p.stderr[-2000:]
    assert "::error::Open-Meteo's request limit is used up; not retrying" in p.stdout
    assert "retrying once" not in p.stdout and marked == ""
    assert len([e for e in log if "open-meteo" in e["host"]]) == 1
    assert p.stderr.count("Resorts: 308") == 1


RUNS_FIXTURE = REPO / "tests" / "fetcher_v2" / "fixtures" / "gh_refresh_runs.json"
FAILED_RUN = {"databaseId": 46110738326, "status": "completed", "conclusion": "failure",
              "updatedAt": "2026-11-28T05:10:59Z"}


def _hold_step():
    import yaml
    job = yaml.safe_load(REFRESH_YML)["jobs"]["refresh"]
    return job, {s.get("name"): s for s in job["steps"]}["Hold back after a recent failed run"]


def _hold_decision(tmp_path, runs_file, own_id, now):
    """The step's own Python, as written in the workflow, on a list of runs."""
    _, step = _hold_step()
    code = step["run"].split("<<'EOF'\n")[1].split("\nEOF\n")[0]
    script = tmp_path / "hold.py"
    script.write_text(code)
    p = subprocess.run([sys.executable, str(script), str(runs_file), str(own_id), now, "60"],
                       capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, p.stderr
    return p.stdout.strip()


def test_refresh_holds_back_for_an_hour_after_a_failed_run(f, tmp_path):
    """A failed run and its retry are 3,448 weighted calls and leave the old file in place,
    so the gap check would let the next trigger start a third full attempt in the same
    hour: 5,172, over Open-Meteo's 5,000. The workflow's own decision code, run on GitHub's
    real list of this workflow's runs (recorded 12 Dec 2026; the run of 28 Nov 05:08 failed)."""
    planned = f.planned_run_cost(f.build_resorts())
    assert 2 * planned < 5000 < 3 * planned                   # why a third start must wait
    runs = json.loads(RUNS_FIXTURE.read_text())["runs"]
    assert len(runs) == 7 and [r for r in runs if r["conclusion"] != "success"] == [FAILED_RUN]
    listing = tmp_path / "runs.json"
    listing.write_text(json.dumps(runs))
    # 26 minutes after the failed run ended (the monitor's old slot): held back
    assert _hold_decision(tmp_path, listing, 1, "2026-11-28T05:36:59Z") == \
        "run 46110738326 ended 26 minutes ago (failure)"
    assert _hold_decision(tmp_path, listing, 1, "2026-11-28T06:10:58Z") != ""
    # an hour after it ended: starts
    assert _hold_decision(tmp_path, listing, 1, "2026-11-28T06:10:59Z") == ""
    # the successful runs before and after it never hold a run back
    assert _hold_decision(tmp_path, listing, 1, "2026-11-28T12:13:00Z") == ""     # 17 s after a success
    assert _hold_decision(tmp_path, listing, 1, "2026-11-27T18:22:00Z") == ""
    # a run does not hold itself back
    assert _hold_decision(tmp_path, listing, 46110738326, "2026-11-28T05:36:59Z") == ""
    # GitHub could not be asked (no file, an empty one, an error text): the run carries on
    assert _hold_decision(tmp_path, tmp_path / "absent.json", 1, "2026-11-28T05:36:59Z") == ""
    for text in ("", "HTTP 403: Resource not accessible by integration", "{}", "[null, {}]"):
        listing.write_text(text)
        assert _hold_decision(tmp_path, listing, 1, "2026-11-28T05:36:59Z") == ""


def test_refresh_hold_back_step_is_wired_into_the_workflow(tmp_path):
    import shutil
    job, step = _hold_step()
    assert job["permissions"] == {"contents": "write", "issues": "write", "actions": "read"}
    assert step["if"] == "github.event_name == 'schedule' || inputs.guard"   # a plain manual run is not held
    assert step["env"] == {"GH_TOKEN": "${{ github.token }}"}
    run = step["run"]
    assert ("gh run list --workflow refresh_v2.yml --limit 20 --json databaseId,status,conclusion,updatedAt "
            '> "$RUNNER_TEMP/runs.json"') in run
    assert '"$GITHUB_RUN_ID" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" 60 <<' in run
    assert 'echo "NOT_STARTED=1" >> "$GITHUB_ENV"' in run and "exit 1" not in run
    # The step's shell run for real on a machine where gh cannot be reached (not on the
    # PATH): a warning, nothing marked, exit 0, so the fetch step runs.
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / "python3").symlink_to(sys.executable)
    path = f"{bindir}:/usr/bin:/bin"
    if shutil.which("gh", path=path):
        pytest.skip("gh is installed in a system folder here")
    env_file = tmp_path / "github_env"
    p = subprocess.run(["bash", "-e", "-c", run], capture_output=True, text=True, timeout=60,
                       env={"PATH": path, "RUNNER_TEMP": str(tmp_path), "GITHUB_RUN_ID": "1",
                            "GITHUB_ENV": str(env_file)})
    assert p.returncode == 0, p.stderr
    assert "::warning::Could not list earlier refresh runs; carrying on" in p.stdout
    assert "Run not started" not in p.stdout and not env_file.exists()


def test_monitor_starts_a_refresh_when_the_data_is_overdue():
    import yaml
    doc = yaml.safe_load(MONITOR_YML)
    job = doc["jobs"]["monitor"]
    # odd hours: between two of the refresh's own triggers (minute 17 of the even hours)
    assert doc[True]["schedule"] == [{"cron": "43 1-23/2 * * *"}]
    assert job["permissions"] == {"contents": "read", "issues": "write", "actions": "write"}
    by_name = {s.get("name"): s for s in job["steps"]}
    check = by_name["Check data freshness and live site"]["run"]
    assert re.findall(r"float\('\$AGE_H'\) > (\d+)", check) == ["6", "13"]       # start a run, then alert
    assert 'echo "overdue=true" >> "$GITHUB_OUTPUT"' in check
    start = by_name["Start a refresh when the data is overdue"]
    assert start["if"] == "steps.checks.outputs.overdue == 'true'"
    assert start["run"] == "gh workflow run refresh_v2.yml -f guard=true"
    assert start["env"] == {"GH_TOKEN": "${{ github.token }}"}
    names = [s.get("name") for s in job["steps"]]
    assert names.index("Start a refresh when the data is overdue") < names.index("Raise or update the alert issue")
    # a start that fails (API error, workflow disabled) must not stop the alert steps after it
    assert start["continue-on-error"] is True
    for later in job["steps"][names.index("Start a refresh when the data is overdue") + 1:]:
        assert later["if"] in ("steps.checks.outputs.healthy == 'false'", "steps.checks.outputs.healthy == 'true'")
    assert "every 6" not in MONITOR_YML and "> 8" not in MONITOR_YML and "> 12" not in MONITOR_YML


def test_four_runs_a_day_fit_the_free_allowance(f):
    """Step 4 of the free-tier design: the gap between runs is 5.5 hours (refresh workflow),
    the monitor starts a run once the file is over 6 hours old, and the most starts that
    gap allows in one UTC day, 24 / 5.5 rounded up, cost less than the day's 10,000."""
    gap = re.findall(r"inputs\.guard\) && '([\d.]+)' \|\| ''", REFRESH_YML)
    assert gap == ["5.5"]
    assert "under 5.5 hours old" in REFRESH_YML and "11" not in REFRESH_YML.replace("3.11", "")
    assert re.findall(r"float\('\$AGE_H'\) > (\d+)", MONITOR_YML) == ["6", "13"]
    planned = f.planned_run_cost(f.build_resorts())
    starts = math.ceil(24 / float(gap[0]))
    assert starts == 5 and starts * planned < 10_000
    assert 4 * planned == pytest.approx(6896.4, abs=0.1)     # a normal day
    assert (starts + 1) * planned > 10_000                    # a sixth start would not fit


# ----------------------------------------------------------------------------- live


@pytest.mark.skipif(os.environ.get("FETCH_LIVE_OM") != "1",
                    reason="live Open-Meteo run (40 weighted calls); set FETCH_LIVE_OM=1 and FETCH_LIVE_OUT")
def test_live_five_resorts(f, v):
    """Five resorts against the real Open-Meteo: it charges exactly what the plan says,
    the allowance drops by at least that much, and nothing is refused."""
    out = os.environ["FETCH_LIVE_OUT"]
    assert "forecasts_v2.json" not in out
    env = {k: val for k, val in os.environ.items() if k not in ("OPEN_METEO_URL", "FETCH_MIN_AGE_H")}
    p = subprocess.run([sys.executable, str(REPO / "scripts" / "fetch_data_v2.py"), "--only", FIVE, "--out", out],
                       env=env, capture_output=True, text=True, timeout=900, cwd=str(REPO))
    with open(out + ".log", "w") as fh:
        fh.write(p.stderr)
    assert p.returncode == 0, p.stderr[-3000:]
    with open(out) as fh:
        doc = json.load(fh)
    om = doc["run"]["open_meteo"]
    five = [r for r in f.build_resorts() if r["name"] in FIVE.split(",")]
    assert len(five) == 5 and om["planned_weighted_calls"] == round(f.planned_run_cost(five), 3) == 40.0
    assert om["weighted_calls"] == pytest.approx(om["planned_weighted_calls"], abs=0.01)
    assert om["retries"] == 0 and om["failed_chunks"] == [] and "HTTP 429" not in p.stderr
    assert om["remaining_at_start"] is not None and om["remaining_at_end"] is not None
    if om["remaining_window_s_at_start"] == om["remaining_window_s_at_end"] and om["remaining_window_s_at_start"] >= 3600:
        # same hour or day window at both ends: the allowance fell by at least what was charged
        # after the first answer (the first answer's own cost is already inside remaining_at_start)
        assert om["remaining_at_start"] - om["remaining_at_end"] >= om["weighted_calls"] - 2.0 - 0.01
    assert v.validate(doc, expected_count=5) == []
    assert all(r["quality"]["forecast_ok"] for r in doc["resorts"])
