"""The trimmed Open-Meteo requests: every value the file still carries is the value the
old, wider requests gave.

No mocks. The comparisons live in _trim_compare.py and run two ways:

- live (test_live_old_shape_against_new): real requests through the fetcher's own
  _om_request, for five resorts in five regions and one small hill. Runs only with
  FETCH_LIVE_OM=1 and FETCH_LIVE_DIR set to a scratch folder, where it keeps every answer
  (trim_live_*.json.gz) and a summary (trim_live_*.txt).
- offline: the same comparisons over the answers that live run recorded on 12 Dec 2026
  00:30 UTC for Alta, Zermatt and Asessippi (fixtures/om_trim_old_and_new.json.gz: the
  old-shape answers without the current block, the old hourly answers with it, the
  new-shape answers, and what each new request was charged), plus one whole fetcher run
  replaying the new-shape answers. fixtures/om_trim_pretrim_blocks.json.gz holds the resort
  blocks the fetcher built from those old answers BEFORE its requests and its assembling
  code were trimmed, so the assembling code is checked against the old code's output too.

What the live runs of 12 Dec 2026 found (six resorts, 112 band-days):
- with the current block still in both shapes (step 2): no value differs.
- without it (step 3): no value differs from the old requests sent without current.
- the fields the trim stops fetching are null; weather_code and sunshine_s, asked at the top
  point only, are null at the base and mid of a three-point resort.
- a day's hourly snowfall adds up to its daily row within 0.01 cm on days 0-5 everywhere.
  On day 6 it did not at Zermatt (mid 8.09 against 8.26 cm, summit 5.83 against 5.95): the
  last day of the 7-day hourly request differs from the 15-day daily request there. That is
  Open-Meteo's answer in the old shape too, so the check holds days 0-5 and reports day 6.
"""

from __future__ import annotations

import copy
import gzip
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import _trim_compare as tc
from _replay import InterceptProxy
from conftest import REPO, SCRIPTS, load_fixture

LIVE_NAMES = ["Alta", "Whistler Blackcomb", "Zermatt", "Baqueira-Beret", "Niseko United", "Asessippi"]
# Rows against hours: a day's hourly snowfall must add up to its daily row this closely on
# days 0-5 (ROW_DAYS); day 6, the last day of the hourly request, is reported, not required.
ROW_TOLERANCE_CM = 0.01
ROW_DAYS = range(0, 6)
RECORDED = load_fixture("om_trim_old_and_new.json.gz")["records"]
PRETRIM = {b["name"]: b for b in load_fixture("om_trim_pretrim_blocks.json.gz")["blocks"]}


def _summary(f, r, rec):
    """Everything the comparisons found for one resort, as data and as text lines."""
    run_utc = datetime.fromisoformat(rec["run_utc"].replace("Z", "+00:00"))
    unexpected, expected, _old_block, new_block = tc.built_differences(f, r, rec)
    rows = tc.rows_against_hours(rec["new"], run_utc)
    res = {
        "name": r["name"],
        "raw": tc.raw_differences(rec),
        "unexpected": unexpected,
        "expected": expected,
        "nulls": tc.nulled_field_problems(new_block, bool(r.get("single_point"))),
        "cost_bad": [c for c in rec["costs"] if c["charged"] is None or abs(c["charged"] - c["planned"]) > 1e-4],
        "charged": sum(c["charged"] or 0 for c in rec["costs"]),
        "rows_worst": max(abs(a - b) for _, _, a, b in rows),
        "rows_bad": [(band, i, a, round(b, 3)) for band, i, a, b in rows if abs(a - b) > ROW_TOLERANCE_CM + 1e-9],
        "rows": rows,
        "new_block": new_block,
    }
    lines = [f"== {r['name']} (run {rec['run_utc']}, current block in the requests: {rec['new_has_current']})"]
    lines += [f"   {c['kind']:12s} {c['points']} point(s): charged {c['charged']}, planned {c['planned']:.3f}"
              for c in rec["costs"]]
    lines.append(f"   raw values that differ between old and new answers: {len(res['raw'])}")
    lines += [f"     {t}" for t in res["raw"]]
    lines.append(f"   built block, differences outside the expected ones: {len(unexpected)}")
    lines += [f"     {p}: {x!r} -> {y!r}" for p, x, y in unexpected[:40]]
    lines.append(f"   built block, base and mid weather_code / sunshine_s now null: {len(expected)}")
    lines.append(f"   fields that should be null and are not: {res['nulls']}")
    lines.append(f"   daily row against the sum of its hours, days 0-6: worst {res['rows_worst']:.3f} cm, "
                 f"{len(res['rows_bad'])} of {len(rows)} over {ROW_TOLERANCE_CM} cm")
    return res, lines


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def change_report(f, resorts_by_name, records):
    """The text shown to the owner before the current block is dropped: everything in the
    built file that changes for the same moment, not only the 72-hour headline."""
    out = ["What changes in the file when the requests stop carrying the current block.",
           f"Real answers recorded {records[0]['run_utc']} to {records[-1]['run_utc']}: for each resort the old",
           "hourly request WITH the current block (what the site shows today) and the new requests WITHOUT it,",
           "sent seconds apart, both built into a resort block by the same code.",
           "Not listed: the now block, temp_c and summit_temp_c, which become null (no page shows them), and",
           "the fields the trim stopped fetching, which are null on both sides.",
           "",
           "1. Snowfall of each day's hours (cm): with the current block, without it, and the day's row",
           "   from the daily request. Only days where the two hourly answers differ by more than 0.05 cm.",
           "   Without the current block the hours add up to the row; with it they often do not.",
           "",
           f"   {'resort':20s} {'band':7s} {'date':10s} {'with':>7s} {'without':>8s} {'day row':>8s}"]
    n_days = 0
    for rec in records:
        for band, ds, a, b, row in tc.hour_sums_with_and_without_current(rec):
            if abs(a - b) > 0.05:
                n_days += 1
                out.append(f"   {rec['name']:20s} {band:7s} {ds} {a:7.2f} {b:8.2f} "
                           + (f"{row:8.2f}" if row is not None else f"{'-':>8s}"))
    out += [f"   ({n_days} band-days differ)", "",
            "2. 72-hour snowfall (cm), the headline. Day rows 0-2 never carried the current block and are",
            "   the same in both.", "",
            f"   {'resort':20s} {'band':7s} {'old 72h':>8s} {'new 72h':>8s} {'change':>8s}   {'day rows 0-2':>12s}"]
    changes = {}
    for rec in records:
        r = resorts_by_name[rec["name"]]
        run_utc = datetime.fromisoformat(rec["run_utc"].replace("Z", "+00:00"))
        old = tc.build(f, r, {**rec["old"], **rec["old_current"]}, run_utc)
        new = tc.build(f, r, rec["new"], run_utc)
        for band in ("base", "mid", "summit"):
            a, b = old["next_72h"][f"{band}_cm"], new["next_72h"][f"{band}_cm"]
            if a is None and b is None:
                continue
            days = f.strict_sum([d[band]["snowfall_cm"] for d in new["days"] if 0 <= d["index"] <= 2])
            assert None not in (a, b, days), (r["name"], band, a, b, days)
            out.append(f"   {r['name']:20s} {band:7s} {a:8.1f} {b:8.1f} {b - a:+8.1f}   {days:12.1f}")
        changes[rec["name"]] = tc.current_block_changes(f, r, rec)
    total = sum(len(c) for c in changes.values())
    out += ["", f"3. Every value in the built resort blocks that differs: {total} in all "
                f"({', '.join(f'{n} {len(c)}' for n, c in changes.items())}).",
            "   Past days and today move most: recent snowfall (recent.modelled), the Kuchera amounts,",
            "   the rain/snow phase and rain amount, the lift-hours snowfall and the powder temperature.", ""]
    for name, ch in changes.items():
        out.append(f"   {name}: {len(ch)} value(s)")
        for path, x, y in ch:
            delta = f"   ({y - x:+.1f})" if _num(x) and _num(y) else ""
            out.append(f"      {path}: {x!r} -> {y!r}{delta}")
    return out, changes


@pytest.mark.skipif(os.environ.get("FETCH_LIVE_OM") != "1" or not os.environ.get("FETCH_LIVE_DIR"),
                    reason="live Open-Meteo requests (about 200 weighted calls); set FETCH_LIVE_OM=1 and FETCH_LIVE_DIR")
def test_live_old_shape_against_new(f, resorts_by_name):
    """Old shape, new shape, old shape again, back to back for each resort. The old shape
    carries the current block exactly when the new requests do, so the only difference
    between the two is the trim itself."""
    assert f.OM_URL == f.OM_FREE_URL
    out_dir = Path(os.environ["FETCH_LIVE_DIR"])
    cur = tc.new_has_current(f)
    tag = "with_current" if cur else "no_current"
    f.OM_COUNTER.reset()
    records, results, text, reruns = [], [], [], []
    for name in LIVE_NAMES:
        r = resorts_by_name[name]
        rec = tc.fetch_record(f, r)
        if tc.model_changed(rec):                      # a model update fell inside the test: once more
            reruns.append(name)
            rec = tc.fetch_record(f, r)
        records.append(rec)
        res, lines = _summary(f, r, rec)
        res["model_changed"] = tc.model_changed(rec)
        lines.append(f"   old shape identical before and after the new one: {not res['model_changed']}")
        results.append(res)
        text += lines
    used = f.OM_COUNTER.weighted
    text.append(f"weighted calls charged for this test: {used}; reruns after a model update: {reruns}; "
                f"remaining {f.OM_COUNTER.remaining} (window {f.OM_COUNTER.remaining_window_s} s)")
    with gzip.open(out_dir / f"trim_live_{tag}.json.gz", "wt", encoding="utf-8") as fh:
        json.dump({"recorded_utc": records[0]["run_utc"], "records": records}, fh)
    (out_dir / f"trim_live_{tag}.txt").write_text("\n".join(text) + "\n")
    if not cur:
        report, _ = change_report(f, resorts_by_name, records)
        (out_dir / "current_block_change.txt").write_text("\n".join(report) + "\n")

    for res in results:
        n = res["name"]
        assert not res["model_changed"], f"{n}: the old shape changed during the test twice; run it again"
        assert res["raw"] == [], f"{n}: {res['raw']}"
        assert res["unexpected"] == [], f"{n}: {res['unexpected'][:10]}"
        assert res["nulls"] == [], f"{n}: {res['nulls']}"
        assert res["cost_bad"] == [], f"{n}: {res['cost_bad']}"
        one = [resorts_by_name[n]]
        assert res["charged"] == pytest.approx(f.planned_run_cost(one) - 2.0 - 1.0, abs=1e-3)   # less check and models
        if not cur:
            early = [x for x in res["rows_bad"] if x[1] in ROW_DAYS]
            assert early == [], f"{n}: {early[:10]}"


# ----------------------------------------------------------------------------- recorded answers


def _run_utc(rec):
    return datetime.fromisoformat(rec["run_utc"].replace("Z", "+00:00"))


@pytest.fixture(params=RECORDED, ids=[r["name"] for r in RECORDED])
def rec(request):
    return request.param


def test_recording_is_three_resorts_in_the_final_shape(f):
    assert [r["name"] for r in RECORDED] == ["Alta", "Zermatt", "Asessippi"]
    assert all(r["new_has_current"] is False for r in RECORDED) and not tc.new_has_current(f)
    for r in RECORDED:
        assert all("current" not in resp for resp in list(r["old"].values()) + list(r["new"].values()))


def test_recorded_new_answers_equal_the_old_ones_value_for_value(rec):
    """Every variable the trimmed requests still ask, at every point and time, against the
    old 15-variable daily, 17-variable hourly and pressure-level answers fetched seconds before."""
    assert tc.raw_differences(rec) == []
    n_values = sum(len(v) for lab, resp in rec["new"].items() if lab != "plev_summit"
                   for block in ("hourly", "daily") for k, v in (resp.get(block) or {}).items() if k != "time")
    # that many values were compared: 240 hours x (7 + 7 + 16) and 18 days x (7 + 5 + 7), or 16 and 9 for the hill
    assert n_values == (240 * 16 + 18 * 9 if rec["name"] == "Asessippi" else 240 * 30 + 18 * 19)


def test_recorded_blocks_differ_only_where_the_trim_says(f, resorts_by_name, rec):
    r = resorts_by_name[rec["name"]]
    unexpected, expected, old_block, new_block = tc.built_differences(f, r, rec)
    assert unexpected == []
    # base and mid weather_code and sunshine_s on the 15 forecast days of a three-point resort
    assert len(expected) == (0 if r["single_point"] else 2 * 2 * 15)
    assert tc.nulled_field_problems(new_block, r["single_point"]) == []
    top = "base" if r["single_point"] else "summit"
    assert all(d[top]["weather_code"] is not None and d[top]["sunshine_s"] is not None
               for d in new_block["days"] if d["index"] >= 0)
    # what the pages read is all still there
    assert new_block["quality"]["forecast_ok"] is True
    assert new_block["next_72h"]["base_cm"] is not None and new_block["week"]["base_cm"] is not None
    assert [d["index"] for d in new_block["days"]] == list(range(-3, 15))
    assert all(d["sunrise_local"] and d["sunset_local"] for d in new_block["days"])
    assert any(v is not None for d in new_block["days"] for v in d["derived"]["slr_kuchera"].values())


def test_recorded_block_equals_the_one_the_pretrim_fetcher_built(f, resorts_by_name, rec):
    """The block built now from the new answers against the block the fetcher built from
    the old answers before the trim (old requests, old assembling code). Only the fields
    the trim declared null differ, so no derivation lost a value it still had the data
    for. (The comparison above builds both sides with today's code and could not see that.)"""
    r = resorts_by_name[rec["name"]]
    old_block = PRETRIM[rec["name"]]
    new_block = tc.build(f, r, rec["new"], _run_utc(rec))
    unexpected, declared = tc.pretrim_differences(r, old_block, new_block)
    assert unexpected == []
    assert declared and all(y is None and x is not None for _, x, y in declared)
    gone = {p.split(".")[-1] for p, _, _ in declared}
    assert gone == set(tc.NULL_DAY_FIELDS) | {"wind_chill_min_c", "precip_prob_max_pct", "storm_incoming",
                                               "storm_reasons"} | (set() if r["single_point"] else
                                                                   set(tc.TOP_ONLY_DAY_FIELDS))
    # fixed values from the pre-trim block, still there
    today = next(d for d in new_block["days"] if d["index"] == 0)
    old_today = next(d for d in old_block["days"] if d["index"] == 0)
    assert today["derived"] == dict(old_today["derived"], wind_chill_min_c=None)
    if rec["name"] == "Alta":
        assert today["derived"]["slr_kuchera"] == {"base": 19.9, "mid": 22.2, "summit": 24.1}
        assert today["derived"]["snow_kuchera_cm"] == {"base": 8.6, "mid": 11.1, "summit": 7.9}
        assert new_block["next_72h"]["summit_cm"] == old_block["next_72h"]["summit_cm"] == 23.2
        assert new_block["recent"]["modelled"]["base"]["h72_cm"] == 1.8


def test_change_report_lists_everything_the_current_block_moved(f, resorts_by_name):
    """The report the owner reads before the current block is dropped, built here from the
    recorded answers. It must show the moves outside the 72-hour headline: at Alta the
    headline moved 0.2 cm while today's Kuchera amount moved 4.7 cm."""
    report, changes = change_report(f, resorts_by_name, RECORDED)
    assert {n: len(c) for n, c in changes.items()} == {"Alta": 36, "Zermatt": 14, "Asessippi": 6}
    text = "\n".join(report)
    for line in ("day +0 (2026-12-11) derived.snow_kuchera_cm.base: 13.3 -> 8.6   (-4.7)",
                 "day +0 (2026-12-11) derived.lift_hours_snowfall_cm: 2.8 -> 1.8   (-1.0)",
                 "recent.modelled.base.h24_cm: 3.2 -> 1.8   (-1.4)",
                 "next_72h.summit_cm: 23.0 -> 23.2   (+0.2)",
                 "day +1 (2026-12-13) derived.phase.mid: 'none' -> 'snow'",
                 "Alta                 summit  2026-12-11    3.57     2.31     2.31",
                 "Every value in the built resort blocks that differs: 56 in all"):
        assert line in text, line
    # the answers themselves: where the two hourly answers differ, the one without the
    # current block is the one whose hours add up to the day's row
    differ = [(rec["name"], band, ds, a, b, row) for rec in RECORDED
              for band, ds, a, b, row in tc.hour_sums_with_and_without_current(rec) if abs(a - b) > 0.05]
    assert len(differ) == 9
    assert all(abs(b - row) <= ROW_TOLERANCE_CM + 1e-9 for *_, b, row in differ)
    assert sum(abs(a - row) > 0.05 for *_, a, _b, row in differ) == 9


def test_recorded_now_block_and_current_temperatures_are_null(f, resorts_by_name, rec):
    b = tc.build(f, resorts_by_name[rec["name"]], rec["new"], _run_utc(rec))
    assert b["now"] == {"local_time": b["now"]["local_time"], "base": None, "summit": None}
    assert b["now"]["local_time"] is not None
    assert b["temp_c"] is None and b["summit_temp_c"] is None


def test_recorded_requests_were_charged_what_the_plan_says(f, resorts_by_name, rec):
    r = resorts_by_name[rec["name"]]
    for c in rec["costs"]:
        assert c["charged"] == pytest.approx(f.om_url_weight(c["url"]), abs=1e-4), c["kind"]
        assert "current=" not in c["url"]
    kinds = {c["kind"]: round(c["charged"], 3) for c in rec["costs"]}
    if r["single_point"]:
        assert kinds == {"daily_hill": 1.157, "hourly_top": 1.6}
    else:
        assert kinds == {"daily_base": 1.0, "daily_mid": 1.0, "daily_top": 1.0, "hourly_core": 2.0, "hourly_top": 1.6}
    # the plan for this resort alone: the 2-call check, these requests, 1 model comparison
    assert sum(c["charged"] for c in rec["costs"]) == pytest.approx(f.planned_run_cost([r]) - 3.0, abs=1e-3)


def test_recorded_day_rows_equal_the_sum_of_their_hours(rec):
    rows = tc.rows_against_hours(rec["new"], _run_utc(rec))
    bands = 1 if rec["name"] == "Asessippi" else 3
    assert len(rows) == 7 * bands
    bad = [(band, i, a, round(b, 2)) for band, i, a, b in rows if abs(a - b) > ROW_TOLERANCE_CM + 1e-9]
    assert [x for x in bad if x[1] in ROW_DAYS] == []
    # day 6 as Open-Meteo answered it (see the module docstring)
    assert bad == ([("mid", 6, 8.09, 8.26), ("summit", 6, 5.83, 5.95)] if rec["name"] == "Zermatt" else [])


def test_file_built_from_the_recorded_answers_validates_and_sweeps_clean(f, v, smoke, resorts_by_name):
    """The nulled fields pass the validator (their keys are still required), and the
    consistency sweep no longer reads them."""
    blocks = [tc.build(f, resorts_by_name[r["name"]], r["new"], _run_utc(r)) for r in RECORDED]
    doc = copy.deepcopy(smoke)
    doc.update(updated=RECORDED[-1]["run_utc"], resorts=blocks)
    doc["run"]["resort_count"] = len(blocks)
    assert v.validate(doc, expected_count=3) == []
    for k in tc.NULL_DAY_FIELDS + tc.TOP_ONLY_DAY_FIELDS:
        assert k in v.DAYPOINT_KEYS
    assert {"storm_incoming", "storm_reasons"} <= set(v.FLAG_KEYS) and "wind_chill_min_c" in v.DERIVED_KEYS
    assert {"now", "temp_c", "summit_temp_c"} <= set(v.RESORT_KEYS)
    broken = copy.deepcopy(doc)
    del broken["resorts"][0]["days"][5]["base"]["temp_min_c"]
    del broken["resorts"][1]["flags"]["storm_incoming"]
    broken["resorts"][2]["now"] = None
    errs = v.validate(broken, expected_count=3)
    assert any("missing keys ['temp_min_c']" in e for e in errs)
    assert any("missing keys ['storm_incoming']" in e for e in errs)
    assert any("wrong type for ['now']" in e for e in errs)

    sys.path.insert(0, str(SCRIPTS))
    import consistency_sweep
    rules = consistency_sweep.sweep(doc)
    assert rules["R07"].checked == 3 and rules["R07"].hits == []
    assert rules["R02"].checked == 21 and rules["R02"].hits == []
    # the bluebird and powder rules read a one-point hill at its single point (they used to
    # look for a summit point it does not have, and reported Asessippi five times)
    assert rules["R08"].checked == 21 and rules["R08"].hits == []
    assert rules["R02b"].checked == 21 and rules["R02b"].hits == []
    hill = doc["resorts"][2]
    assert hill["name"] == "Asessippi" and hill["single_point"] is True
    assert all(d["summit"] is None and d["base"] is not None for d in hill["days"])
    hill_days = [d for d in hill["days"] if 0 <= d["index"] <= 6]
    assert any(d["derived"]["powder_temp_c"] is not None for d in hill_days)       # the rules had something to check
    assert all(d["derived"]["bluebird"] is not None for d in hill_days)
    src = (SCRIPTS / "consistency_sweep.py").read_text()
    for gone in ('get("precip_prob_pct")', 'get("temp_min_c")', "storm_incoming=", "storm_prob"):
        assert gone not in src.split("def sweep(data):")[1].replace("storm_incoming={flags", ""), gone
    # a file that still carries a storm flag is reported
    doc["resorts"][0]["flags"]["storm_incoming"] = True
    assert len(consistency_sweep.sweep(doc)["R07"].hits) == 1


# ----------------------------------------------------------------------------- request shape


def test_request_shapes(f):
    """What each request kind asks for, and what it is charged (variables / 10 x days / 14,
    at least 1 a point)."""
    def q(kind):
        url = f._om_url(kind, [1.0], [2.0], [300])
        import urllib.parse
        return url, urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)

    core = ["snowfall", "rain", "precipitation", "freezing_level_height", "snowfall_height", "temperature_2m",
            "wind_gusts_10m"]
    top_extra = ["cloud_cover", "cloud_cover_low", "cloud_cover_mid", "visibility", "wind_speed_700hPa",
                 "temperature_850hPa", "temperature_700hPa", "temperature_600hPa", "temperature_500hPa"]
    amounts = ["snowfall_sum", "rain_sum", "precipitation_sum", "temperature_2m_max", "wind_gusts_10m_max"]
    want = {"hourly_core": ("hourly", core, 1.0),
            "hourly_top": ("hourly", core + top_extra, 1.6),
            "daily_base": ("daily", amounts + ["sunrise", "sunset"], 1.0),
            "daily_mid": ("daily", amounts, 1.0),
            "daily_top": ("daily", amounts + ["weather_code", "sunshine_duration"], 1.0),
            "daily_hill": ("daily", amounts + ["sunrise", "sunset", "weather_code", "sunshine_duration"], 9 * 18 / 140)}
    assert [k for k, _ in f.OM_FORECAST_CALLS] == ["daily_base", "daily_mid", "daily_top", "daily_hill",
                                                   "hourly_core", "hourly_top"]
    for kind, (block, names, weight) in want.items():
        url, query = q(kind)
        assert query[block][0].split(",") == names, kind
        assert set(query) == {"latitude", "longitude", "elevation", block, "forecast_days", "past_days", "timezone",
                              "wind_speed_unit", "precipitation_unit", "temperature_unit"}, kind
        assert (query["forecast_days"], query["past_days"]) == ((["15"] if block == "daily" else ["7"]), ["3"])
        assert f.om_url_weight(url) == pytest.approx(weight), kind
    with pytest.raises(ValueError):
        f._om_url("plev", [1.0], [2.0], [300])
    for gone in ("DAILY_VARS", "HOURLY_VARS", "CURRENT_VARS", "now_point"):
        assert not hasattr(f, gone), gone


def test_daily_answer_is_used_to_its_last_day(f, rec):
    """The daily request asks 15 forecast days and all of them are kept (the old request
    asked 16 and its last day, null in Europe, was dropped)."""
    for lab, resp in rec["new"].items():
        if lab.startswith("daily_"):
            times = resp["daily"]["time"]
            assert len(times) == 18 and list(f._daily_by_date(resp)) == times
            assert all(v is not None for v in resp["daily"]["snowfall_sum"])
    old = rec["old"]["daily_base"]
    assert len(old["daily"]["time"]) == 19
    # the old 16th day: null at Zermatt, a real value in North America; never part of the file
    assert (old["daily"]["snowfall_sum"][-1] is None) == (rec["name"] == "Zermatt")


# ----------------------------------------------------------------------------- whole run


def test_fetcher_run_replaying_the_recorded_answers(f, v, resorts_by_name, tmp_path):
    """The unmodified fetcher through the intercept proxy, for Alta and the small hill
    Asessippi, each request kind answered with its recorded real answer. One request per
    kind, the pressure levels at the top points only, no current block, and the written
    days equal the ones built straight from the recording. Day indices follow the wall
    clock, so the run only lines up on the recording's local date; on other dates the test
    is skipped, not faked."""
    recs = {r["name"]: r for r in RECORDED}
    alta, hill = recs["Alta"], recs["Asessippi"]
    for r in (alta, hill):
        off = timedelta(seconds=r["new"]["daily_base"]["utc_offset_seconds"])
        if (datetime.now(timezone.utc) + off).date() != (_run_utc(r) + off).date():
            pytest.skip(f"recorded answers are for {(_run_utc(r) + off).date()} local time")
    order = [r["name"] for r in f.build_resorts() if r["name"] in ("Alta", "Asessippi")]
    assert order == ["Alta", "Asessippi"]
    om = "open-meteo"
    rules = [
        {"host": om, "path": "models=", "mode": "replay", "om": load_fixture("om_models_probe.json")},
        {"host": om, "path": "temperature_850hPa", "mode": "replay",
         "om": [alta["new"]["hourly_summit"], hill["new"]["hourly_base"]]},
        {"host": om, "path": "hourly=", "mode": "replay", "om": [alta["new"]["hourly_base"], alta["new"]["hourly_mid"]]},
        {"host": om, "path": "sunset,weather_code", "mode": "replay", "om": [hill["new"]["daily_base"]]},
        {"host": om, "path": "weather_code", "mode": "replay", "om": [alta["new"]["daily_summit"]]},
        {"host": om, "path": "sunrise", "mode": "replay", "om": [alta["new"]["daily_base"]]},
        {"host": om, "path": "daily=", "mode": "replay", "om": [alta["new"]["daily_mid"]]},
        {"host": "", "mode": "status", "code": 404},          # every other provider: a quick, final no
    ]
    cert_dir = tmp_path / "certs"
    cert_dir.mkdir()
    out = Path(os.environ.get("FETCH_REPLAY_OUT") or tmp_path / "out.json")
    assert out.name != "forecasts_v2.json"
    with InterceptProxy(rules, str(cert_dir)) as proxy:
        env = proxy.env(dict(os.environ))
        env.pop("FETCH_MIN_AGE_H", None)
        env.update({"FETCH_RUN_BUDGET_S": "120", "FETCH_OM_RESERVE_S": "100"})
        p = subprocess.run([sys.executable, str(REPO / "scripts" / "fetch_data_v2.py"), "--only", "Alta,Asessippi",
                            "--out", str(out)], env=env, capture_output=True, text=True, timeout=240, cwd=str(REPO))
        log = [e for e in proxy.log if om in e.get("host", "")]
    assert p.returncode == 0, p.stderr[-3000:]
    assert [e["rule"] for e in log] == [0, 5, 6, 4, 3, 2, 1, 0, 0]      # check, 4 daily kinds, 2 hourly, 2 model groups
    assert all("current=" not in e["query"] for e in log)
    plev = [e for e in log if "hPa" in e["query"]]
    a, h = resorts_by_name["Alta"], resorts_by_name["Asessippi"]
    assert len(plev) == 1 and f"elevation={a['summit_m']},{h['base_m']}&" in plev[0]["query"]
    doc = json.loads(out.read_text())
    assert v.validate(doc, expected_count=2) == []
    assert doc["run"]["open_meteo"]["requests"] == 9 and doc["run"]["open_meteo"]["failed_chunks"] == []
    assert doc["run"]["open_meteo"]["planned_weighted_calls"] == round(f.planned_run_cost([a, h]), 3) == 13.357
    for got, r in zip(doc["resorts"], (alta, hill)):
        want = tc.build(f, resorts_by_name[r["name"]], r["new"], _run_utc(r))
        assert got["name"] == r["name"] and got["quality"]["forecast_ok"] is True
        # the run's own hour differs from the recording's, and only day 0 reads it
        assert [d for d in got["days"] if d["index"] != 0] == [d for d in want["days"] if d["index"] != 0]
        assert got["week"]["base_cm"] == want["week"]["base_cm"] and got["extended"] == want["extended"]
        assert got["now"]["base"] is None and got["temp_c"] is None and got["flags"]["storm_incoming"] is None
    assert any(v_ is not None for d in doc["resorts"][0]["days"] for v_ in d["derived"]["slr_kuchera"].values())
