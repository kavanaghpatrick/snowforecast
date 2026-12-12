"""Canada in the fetcher: the roster, one-point small hills, the Canadian model group,
Open-Meteo pacing (batch size, connect timeout, free host only) and the OnTheSnow
open/closed flag on pages that list every lift.

No mocks. Recorded payloads (all 11 Dec 2026, fetched with the fetcher's own URLs and
user agents):

  ots_tremblant.html.gz             onthesnow.com/quebec/tremblant/skireport. Trimmed: the page
                                    head through its structured data, then the two script
                                    chunks that carry the report date and the resort object;
                                    each cut is marked in the file.
  om_small_hill_asessippi.json.gz   Open-Meteo daily, hourly and pressure-level answers for
                                    Asessippi's single point (432 m), and the model-comparison
                                    answers for that point and for Whistler Blackcomb's summit.
  om_urls_before_canada.json.gz     the per-resort Open-Meteo request URLs the fetcher built
                                    at commit 7da62b0, before any of this work.
"""

from __future__ import annotations

import copy
import gzip
import json
import logging
import math
import os
import socket
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from _replay import ReplayServer
from conftest import FIXTURES, HERE, REPO, RUN_UTC, SCRIPTS, load_fixture

TREMBLANT = gzip.decompress((FIXTURES / "ots_tremblant.html.gz").read_bytes()).decode("utf-8")
SNOW_RE = re.compile(r'\\"snow\\":\{(.*?)\}')     # the fetcher's OTS_SNOW_RE, restated
CA = "Canada"


@pytest.fixture(scope="module")
def rec():
    return load_fixture("om_small_hill_asessippi.json.gz")


def _clean_env(**extra):
    env = {k: v for k, v in os.environ.items()
           if k.upper() not in ("OPEN_METEO_URL", "OPEN_METEO_API_KEY", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")}
    env["NO_PROXY"] = "127.0.0.1"
    env.update(extra)
    return env


def _py(code, **env):
    """Run a few lines against the fetcher in a fresh interpreter (its settings are read at import)."""
    p = subprocess.run([sys.executable, "-c", f"import sys; sys.path.insert(0, {str(SCRIPTS)!r})\n{code}"],
                       env=_clean_env(**env), capture_output=True, text=True, timeout=120, cwd=str(REPO))
    assert p.returncode == 0, p.stderr[-2000:]
    return p


def _driver(func, names, rules, **env):
    with tempfile.TemporaryDirectory() as tmp, ReplayServer(rules) as s:
        out = Path(tmp) / "out.json"
        p = subprocess.run([sys.executable, str(HERE / "_provider_driver.py"), func, ",".join(names),
                            RUN_UTC.strftime("%Y-%m-%dT%H:%M:%SZ"), str(out)],
                           env=_clean_env(OPEN_METEO_URL=s.url + "/v1/forecast", **env),
                           capture_output=True, text=True, timeout=180, cwd=str(REPO))
        assert p.returncode == 0, p.stderr[-2000:]
        res = json.loads(out.read_text())
        res["_log"] = list(s.log)
        res["_stderr"] = p.stderr
    return res


# ----------------------------------------------------------------------------- roster


def test_canada_follows_the_usa_with_province_as_region(f):
    R = f.build_resorts()
    areas = f.resorts_canada.CANADA_SKI_AREAS
    assert len(R) == 98 + len(areas) == 309            # 86 + 11 Lake Tahoe + 211 Canadian + Ridder
    countries = [r["country"] for r in R]
    assert countries[:33] == ["USA"] * 33
    assert countries[33:33 + len(areas)] == [CA] * len(areas)
    assert CA not in countries[33 + len(areas):]
    for r, a in zip(R[33:], areas):
        name, lat, lon, province, base_m, summit_m, note, url = a
        assert (r["name"], r["lat"], r["lon"], r["region"]) == (name, lat, lon, province)
        assert (r["base_m"], r["summit_m"], r["elev_note"], r["ots_url"]) == (base_m, summit_m, note, url)
        assert r["tenki"] is None
    assert sum(1 for r in R if r["country"] == CA and r["ots_url"]) == 54


def test_canadian_resort_without_station_explains_its_empty_depth(f):
    assert f.resorts_canada.CANADA_STATIONS == {} or isinstance(f.resorts_canada.CANADA_STATIONS, dict)
    for r in f.build_resorts():
        if r["country"] != CA:
            assert f.CANADA_NO_STATION_NOTE not in r["notes"] and f.CANADA_NO_DEPTH_SOURCE_NOTE not in r["notes"]
            continue
        assert "Summit elevation not sourced, summit forecast skipped" not in r["notes"]
        if r["station_cfg"]:
            continue
        want = f.CANADA_NO_STATION_NOTE if r["ots_url"] else f.CANADA_NO_DEPTH_SOURCE_NOTE
        assert want in r["notes"], r["name"]


def test_station_hook_reads_canada_stations():
    """An entry in resorts_canada.CANADA_STATIONS becomes the resort's station_cfg rows, in
    order, and the no-station note goes away. Set as configuration in a fresh interpreter."""
    p = _py("""
import json, resorts_canada
resorts_canada.CANADA_STATIONS["Whistler Blackcomb"] = [("SNOTEL", "1:BC:TEST", "Test Pillow", None),
                                                        ["SLF", "X2", "Second", "imis"]]
import fetch_data_v2 as f
r = {x["name"]: x for x in f.build_resorts()}
print(json.dumps({"cfg": r["Whistler Blackcomb"]["station_cfg"], "notes": r["Whistler Blackcomb"]["notes"],
                  "other": r["Revelstoke"]["station_cfg"], "rows": f._cfg(r["Whistler Blackcomb"], "SLF")}))
""")
    got = json.loads(p.stdout.strip().splitlines()[-1])
    assert got["cfg"] == [["SNOTEL", "1:BC:TEST", "Test Pillow", None], ["SLF", "X2", "Second", "imis"]]
    assert got["rows"] == [[1, "X2", "Second", "imis"]]
    assert got["notes"] == [] and got["other"] == []


def test_choose_depth_canada_prefers_the_resort_report_then_a_station(f, resorts_by_name):
    r = dict(resorts_by_name["Lake Louise"], notes=[], stations=[])
    assert f.choose_depth(r)["value_cm"] is None
    st = f._station_row("SNOTEL", "x", "Test", r["lat"], r["lon"], r["base_m"], r)
    st.update(depth_cm=88.0, observed_utc="2026-12-11T12:00:00Z", _fresh=True)
    r["stations"] = [st]
    assert f.choose_depth(r)["provider"] == "SNOTEL"
    r["ots_report"] = {"base_cm": 60.0, "mid_cm": None, "summit_cm": 110.0,
                       "last24_cm": 0.0, "last48_cm": 3.0, "last72_cm": 3.0}
    d = f.choose_depth(r)
    assert (d["provider"], d["value_cm"], d["kind"]) == ("OnTheSnow", 60.0, "resort_report")


def test_sources_summary_names_canada(f, rec, resorts_by_name):
    out = [_assemble(f, rec, resorts_by_name, "Asessippi")]
    assert f.sources_block(out)["base_depth"]["Canada"] == "none this run"
    assert list(f.sources_block(out)["base_depth"]) == ["USA", "Canada", "Austria", "Switzerland",
                                                        "Japan", "France", "Spain", "Kazakhstan"]
    out[0]["depth"]["provider"] = "OnTheSnow"
    assert f.sources_block(out)["base_depth"]["Canada"] == "OnTheSnow resort reports (1 of 1)"


# ----------------------------------------------------------------------------- small hills


def test_small_hill_rule(f, v):
    assert f.SMALL_HILL_VERTICAL_M == v.SMALL_HILL_VERTICAL_M == 300
    R = f.build_resorts()
    for r in R:
        small = r["summit_m"] is not None and r["summit_m"] - r["base_m"] < 300
        assert r["single_point"] is small, r["name"]
        if small:
            assert f._om_points(r) == [("base", r["base_m"])]
            assert f._om_top_point(r) == [("summit", r["base_m"])]
            note = f.SINGLE_POINT_NOTE.format(vertical=r["summit_m"] - r["base_m"])
            assert note in r["notes"]
        else:
            assert f._om_points(r) == [("base", r["base_m"]), ("mid", r["mid_m"]), ("summit", r["summit_m"])]
            assert f._om_top_point(r) == [("summit", r["summit_m"])]
    assert sum(r["single_point"] for r in R) == 161
    assert {r["name"] for r in R if r["single_point"] and r["country"] != CA} == {
        "Boreal", "Soda Springs", "Tahoe Donner", "Donner Ski Ranch", "Granlibakken"}


TAHOE_ADDED = ["Northstar", "Sugar Bowl", "Mt. Rose", "Sierra-at-Tahoe", "Diamond Peak", "Homewood", "Boreal",
               "Soda Springs", "Tahoe Donner", "Donner Ski Ranch", "Granlibakken"]
ADDED_SINCE = TAHOE_ADDED + ["Ridder"]                    # in roster order: Kazakhstan comes last


def test_the_86_earlier_resorts_ask_open_meteo_for_the_same_points():
    """Against the request URLs the fetcher built before Canada was added (free host, no
    key), for every resort outside Canada: the model comparison is byte for byte the same,
    the forecast requests go to the same points (latitude, longitude, elevation, as text),
    and since the trim of 12 Dec 2026 they ask only for variables that were asked then."""
    before = load_fixture("om_urls_before_canada.json.gz")["urls"]
    p = _py("""
import json
import fetch_data_v2 as f
urls = {}
for r in f.build_resorts():
    if r["country"] == "Canada":
        continue
    u = {}
    for kind, fn in f.OM_FORECAST_CALLS:
        pts = fn(r)
        if pts:
            u[kind] = f._om_url(kind, [r["lat"]] * len(pts), [r["lon"]] * len(pts), [e for _, e in pts])
    top = f._om_top_point(r)
    u["models"] = f._om_url("models", [r["lat"]], [r["lon"]], [e for _, e in top], f.models_for(r))
    urls[r["name"]] = u
print(json.dumps(urls))
""")
    now = json.loads(p.stdout.strip().splitlines()[-1])
    added = [n for n in now if n not in before]
    assert added == ADDED_SINCE                           # added later, so not in the recording
    now = {n: u for n, u in now.items() if n in before}
    assert len(before) == 86 and list(now) == list(before)

    def q(url):
        return urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)

    def points(*urls):
        return [p for u in urls for p in zip(*(q(u)[k][0].split(",") for k in ("latitude", "longitude", "elevation")))]

    def names(url, key):
        return set(q(url)[key][0].split(","))

    for name, old in before.items():
        new = now[name]
        assert new["models"] == old["models"], name
        assert set(new) == {"daily_base", "daily_mid", "daily_top", "hourly_core", "hourly_top", "models"}, name
        assert points(new["daily_base"], new["daily_mid"], new["daily_top"]) == points(old["daily"]), name
        assert points(new["hourly_core"], new["hourly_top"]) == points(old["hourly"]), name
        assert points(new["hourly_top"]) == points(old["plev"]), name
        for kind in ("daily_base", "daily_mid", "daily_top"):
            assert names(new[kind], "daily") <= names(old["daily"], "daily"), (name, kind)
        assert names(new["hourly_core"], "hourly") <= names(old["hourly"], "hourly"), name
        assert names(new["hourly_top"], "hourly") <= names(old["hourly"], "hourly") | names(old["plev"], "hourly")
        for kind, url in new.items():
            if kind != "models":
                assert "current=" not in url and q(url)["past_days"] == q(old["daily"])["past_days"] == ["3"]
                assert q(url)["timezone"] == ["auto"] and url.endswith(old["hourly"].split("&timezone=auto")[1])


def test_small_hill_is_one_point_in_a_mixed_batch(f, resorts_by_name):
    """The top-point hourly request: Alta's summit and the hill's single point in one batch,
    the hill's answer kept under its base band."""
    pts = load_fixture("om_hourly_probe.json")
    res = _driver("openmeteo_hourly_top", ["Alta", "Asessippi"],
                  [{"path": "/v1/forecast", "mode": "replay", "om": pts}])
    assert len(res["_log"]) == 1
    a, s = resorts_by_name["Alta"], resorts_by_name["Asessippi"]
    assert f"elevation={a['summit_m']},{s['base_m']}&" in res["_log"][0]["query"]
    assert set(res["om"]["alta"]) == {"summit"}
    assert set(res["om"]["asessippi"]) == {"base"}
    assert res["om"]["asessippi"]["base"] == pts[1 % len(pts)]


def test_request_kinds_of_a_small_hill_and_of_a_three_point_resort(f, resorts_by_name):
    a, s = resorts_by_name["Alta"], resorts_by_name["Asessippi"]
    asked = {name: {kind: fn(r) for kind, fn in f.OM_FORECAST_CALLS if fn(r)}
             for name, r in (("Alta", a), ("Asessippi", s))}
    assert asked["Asessippi"] == {"daily_hill": [("base", 432)], "hourly_top": [("base", 432)]}
    assert asked["Alta"] == {"daily_base": [("base", a["base_m"])], "daily_mid": [("mid", a["mid_m"])],
                             "daily_top": [("summit", a["summit_m"])],
                             "hourly_core": [("base", a["base_m"]), ("mid", a["mid_m"])],
                             "hourly_top": [("summit", a["summit_m"])]}
    # every forecast point gets exactly one daily and one hourly request
    for r in f.build_resorts():
        for block in ("daily", "hourly"):
            got = sorted(p for kind, fn in f.OM_FORECAST_CALLS if kind.startswith(block) for p in fn(r))
            assert got == sorted(f._om_points(r)), (r["name"], block)


def test_station_window_of_a_small_hill_uses_its_real_summit(f, resorts_by_name):
    r = copy.deepcopy(resorts_by_name["Asessippi"])      # 432 to 545 m, one forecast point
    assert r["single_point"] and (r["base_m"], r["summit_m"]) == (432, 545)

    def row(elev):
        return f._station_row("SNOTEL", "x", "test", r["lat"] + 1 / 111.195, r["lon"], elev, r)

    assert f._station_rule_failure(row(545 + 300), r) is None
    assert "above the 545 m summit" in f._station_rule_failure(row(545 + 301), r)
    assert f._station_rule_failure(row(432 - 300), r) is None
    assert "below the 432 m base" in f._station_rule_failure(row(432 - 301), r)


def _labels(rec, name="Asessippi"):
    return {"daily_base": rec["daily_base"], "hourly_base": rec["hourly_base"],
            "plev_summit": rec["plev"], "models_summit": rec["models"][name]}


def _run_utc(rec):
    return datetime.fromisoformat(rec["recorded_utc"].replace("Z", "+00:00"))


def _assemble(f, rec, resorts_by_name, name, models_ok=True):
    r = dict(resorts_by_name[name], notes=list(resorts_by_name[name]["notes"]), stations=[])
    return f.assemble_resort(r, {r["id"]: _labels(rec, name)}, _run_utc(rec), models_ok, f.models_for)


@pytest.mark.parametrize("below", [100, 0, -50])
def test_depth_from_a_station_below_the_base_says_so(f, rec, resorts_by_name, below):
    """Mont Sutton's only station is in the village, 189 m under the base; its 0 cm is real but
    is not the slopes. The resort's notes name the station and the height difference."""
    base = resorts_by_name["Asessippi"]
    r = dict(base, notes=list(base["notes"]))
    row = f._station_row("BCRFC", "x", "Valley", r["lat"] + 1 / 111.195, r["lon"], r["base_m"] - below, r)
    f._set_latest(row, _run_utc(rec), 12.0)
    r["stations"] = [row]
    out = f.assemble_resort(r, {r["id"]: _labels(rec)}, _run_utc(rec), True, f.models_for)
    assert (out["depth"]["value_cm"], out["depth"]["kind"]) == (12.0, "measured")
    note = f"Depth is from BCRFC Valley, a station {below} m below the 432 m base"
    assert (note in out["quality"]["notes"]) == (below > 0)
    assert sum("Depth is from" in n for n in out["quality"]["notes"]) == (1 if below > 0 else 0)


def _doc(smoke, rec, resorts):
    doc = copy.deepcopy(smoke)
    doc["updated"] = rec["recorded_utc"]
    doc["run"]["resort_count"] = len(resorts)
    doc["resorts"] = resorts
    return doc


def test_small_hill_shape(f, v, rec, smoke, resorts_by_name):
    """What a one-point resort looks like in the file, from the recorded answers."""
    r = _assemble(f, rec, resorts_by_name, "Asessippi")
    assert v.validate(_doc(smoke, rec, [r])) == []
    # identity: real heights kept, flagged, noted, no "summit not sourced" note
    assert r["single_point"] is True
    assert (r["elevation_m"], r["mid_elevation_m"], r["summit_elevation_m"]) == (432, 489, 545)
    assert "Small hill (113 m of vertical): one forecast point at the base elevation stands for the " \
           "whole hill, with no separate mid-mountain or summit forecast" in r["quality"]["notes"]
    assert not any("Summit elevation not sourced" in n for n in r["quality"]["notes"])
    # the base band is complete
    assert r["quality"]["forecast_ok"] is True and r["quality"]["summit_forecast_ok"] is False
    assert [d["index"] for d in r["days"]] == list(range(-3, 15))
    assert all(d["base"] is not None and d["mid"] is None and d["summit"] is None for d in r["days"])
    assert r["seven_day_total_cm"] == r["week"]["base_cm"] is not None
    # the current conditions are no longer fetched: the keys stay, null
    assert r["temp_c"] is None and r["now"]["base"] is None and r["now"]["local_time"] is not None
    # everything named mid or summit is null or empty
    assert r["summit_temp_c"] is None and r["summit_seven_day_total_cm"] is None
    assert r["now"]["summit"] is None
    assert r["week"]["mid_cm"] is None and r["week"]["summit_cm"] is None
    assert r["extended"]["summit_cm"] is None and r["extended"]["base_cm"] is not None
    n = r["next_72h"]
    assert n["base_cm"] is not None and n["mid_cm"] is None and n["summit_cm"] is None
    assert n["summit_by_period"] == [] and n["by_day"]["mid"] == [] and n["by_day"]["summit"] == []
    assert len(n["by_day"]["base"]) >= 3
    assert n["mid_equals_summit"] is None and n["base_equals_mid"] is None
    assert r["recent"]["modelled"]["base"] is not None
    assert r["recent"]["modelled"]["mid"] is None and r["recent"]["modelled"]["summit"] is None
    assert r["model_cells"]["base"] is not None
    assert r["model_cells"]["mid"] is None and r["model_cells"]["summit"] is None
    assert set(r["quality"]["bands"].values()) == {None}
    # per-band derived objects: only the base band carries values
    for d in r["days"]:
        dv = d["derived"]
        for k in ("rain_risk", "mixed_risk", "phase", "rain_phase_mm"):
            assert set(dv[k]) == {"base", "mid", "summit"} and dv[k]["mid"] is None and dv[k]["summit"] is None
        for k in f.KUCHERA_BAND_FIELDS:
            assert set(dv[k]) == {"base"}
    short = [d for d in r["days"] if d["horizon"] == "short"]
    assert all(isinstance(d["derived"]["rain_risk"]["base"], bool) for d in short)
    # upper-mountain fields are read from the one point, so they are not lost
    assert all(isinstance(d["derived"]["wind_hold"], bool) for d in short)
    assert all(d["derived"]["wind_gust_lift_max_kmh"] is not None for d in short)
    assert all(d["derived"]["lift_hours_snowfall_cm"] is not None for d in short)
    assert all(d["derived"]["flat_light_hours"] is not None for d in short)
    assert all(isinstance(d["derived"]["bluebird"], bool) for d in short[1:])
    # the model comparison is there, at the same single point, with the Canadian model
    assert r["models"]["compared"] == ["best_match", "ecmwf_ifs025", "gem_seamless"]
    assert r["models"]["days"][1]["snowfall_cm"] == {"best_match": 1.6, "ecmwf_ifs025": 3.4, "icon_d2": None,
                                                     "gem_seamless": 2.8}


def test_small_hill_upper_fields_match_a_recompute_from_the_base_point(f, rec, resorts_by_name):
    r = _assemble(f, rec, resorts_by_name, "Asessippi")
    h = f.Hourly(rec["hourly_base"])
    by = {d["index"]: d for d in r["days"]}
    for i in range(1, 7):
        d, dv = by[i], by[i]["derived"]
        sr, ss = datetime.fromisoformat(d["sunrise_local"]), datetime.fromisoformat(d["sunset_local"])
        lift = [t for t in h.day_times(date.fromisoformat(d["date"])) if sr < datetime.fromisoformat(t) <= ss]
        assert lift
        assert dv["wind_gust_lift_max_kmh"] == f.rint(max(h.series("wind_gusts_10m", lift)))
        assert dv["lift_hours_snowfall_cm"] == f.r1(sum(h.series("snowfall", lift)))
        # 700 hPa wind never counts: the real summit (545 m) is far below 2,500 m
        assert dv["wind_hold"] is (dv["wind_gust_lift_max_kmh"] > f.THRESHOLDS["wind_gust_hold_kmh"])
        prev = by[i - 1]["base"]["snowfall_cm"]
        if dv["ski_score_cm"] is not None:
            assert dv["ski_score_cm"] == f.r1(prev + dv["lift_hours_snowfall_cm"])
    base_snow = [by[i]["base"]["snowfall_cm"] for i in range(7)]
    exp_best = base_snow.index(max(base_snow)) if any(x > 0 for x in base_snow) else None
    assert r["week"]["best_snow_day"] == exp_best
    assert r["flags"]["storm_incoming"] is None and r["flags"]["storm_reasons"] is None   # no longer fetched


def test_three_point_resort_is_not_flagged(f, v, rec, smoke, resorts_by_name):
    """The same recorded base answers given to a big resort: no single_point key at all, and
    the upper-mountain fields stay null because its summit point is missing."""
    r = _assemble(f, rec, resorts_by_name, "Whistler Blackcomb")
    assert "single_point" not in r
    assert all(d["derived"]["wind_hold"] is None for d in r["days"] if d["horizon"] == "short")
    assert v.validate(_doc(smoke, rec, [r])) == []


@pytest.mark.parametrize("change, needle", [
    (lambda r: r.update(single_point=False), "single_point is False, not true"),
    (lambda r: r.update(summit_elevation_m=None), "single_point needs a summit under 300 m above the base"),
    (lambda r: r.update(summit_elevation_m=432 + 300), "single_point needs a summit under 300 m above the base"),
    (lambda r: r["next_72h"].update(summit_cm=1.0), "next_72h.summit_cm"),
    (lambda r: r["days"][5].update(mid=copy.deepcopy(r["days"][5]["base"])), "days[].mid/summit"),
    (lambda r: r["now"].update(summit={"temp_c": None}), "now.summit"),
    (lambda r: r["quality"].update(summit_forecast_ok=True), "single_point resort with summit_forecast_ok"),
])
def test_validator_checks_a_single_point_resort(f, v, rec, smoke, resorts_by_name, change, needle):
    r = _assemble(f, rec, resorts_by_name, "Asessippi")
    change(r)
    errs = v.validate(_doc(smoke, rec, [r]))
    assert any(needle in e for e in errs), errs


# ----------------------------------------------------------------------------- models


def test_model_groups(f, v, resorts_by_name):
    assert f.MODEL_GROUPS == {"other": ("best_match", "ecmwf_ifs025"),
                              "alpine": ("best_match", "ecmwf_ifs025", "icon_d2"),
                              "canada": ("best_match", "ecmwf_ifs025", "gem_seamless")}
    assert {m for ms in f.MODEL_GROUPS.values() for m in ms} == v.MODEL_NAMES
    groups = {c: {f.model_group(r) for r in resorts_by_name.values() if r["country"] == c}
              for c in v.COUNTRIES}
    assert groups == {"USA": {"other"}, "Japan": {"other"}, "France": {"other"}, "Spain": {"other"},
                      "Kazakhstan": {"other"},
                      "Austria": {"alpine"}, "Switzerland": {"alpine"}, "Canada": {"canada"}}
    assert f.models_for(resorts_by_name["Tremblant"]) == ["best_match", "ecmwf_ifs025", "gem_seamless"]


def test_model_agreement_with_the_canadian_model(f, rec):
    """Recorded Whistler summit answer: 7-day totals 49.8 / 28.6 / 22.2 cm, so the third model
    is a real third opinion and agreement ends where the spread opens."""
    today = date.fromisoformat(rec["models"]["Whistler Blackcomb"]["daily"]["time"][0])
    m = f.model_agreement(rec["models"]["Whistler Blackcomb"], ["best_match", "ecmwf_ifs025", "gem_seamless"], today)
    assert m["compared"] == ["best_match", "ecmwf_ifs025", "gem_seamless"]
    assert list(m["days"][0]["snowfall_cm"]) == ["best_match", "ecmwf_ifs025", "icon_d2", "gem_seamless"]
    assert m["days"][3]["snowfall_cm"] == {"best_match": 19.5, "ecmwf_ifs025": 10.8, "icon_d2": None,
                                           "gem_seamless": 7.9}
    assert m["agree_through"] == 1          # day 2: 5.0 / 6.5 / 1.4 cm is a spread of over 3 cm
    # the keys of the groups that existed before are unchanged
    old = f.model_agreement(rec["models"]["Whistler Blackcomb"], ["best_match", "ecmwf_ifs025"], today)
    assert list(old["days"][0]["snowfall_cm"]) == ["best_match", "ecmwf_ifs025", "icon_d2"]


def test_model_batches_never_mix_groups(resorts_by_name):
    pts = load_fixture("om_models_probe.json")
    names = ["Alta", "Whistler Blackcomb", "Asessippi", "St. Anton", "Niseko United"]
    res = _driver("openmeteo_models", names, [{"path": "/v1/forecast", "mode": "replay", "om": pts}])
    qs = [urllib.parse.parse_qs(e["query"]) for e in res["_log"]]
    assert [q["models"][0] for q in qs] == ["best_match,ecmwf_ifs025", "best_match,ecmwf_ifs025,gem_seamless",
                                            "best_match,ecmwf_ifs025,icon_d2", "best_match,ecmwf_ifs025"]
    w, a = resorts_by_name["Whistler Blackcomb"], resorts_by_name["Asessippi"]
    # Canada's batch: Whistler's summit and the small hill's single point
    assert qs[1]["elevation"][0] == f"{w['summit_m']},{a['base_m']}"
    assert set(res["om"]) == {"alta", "whistler-blackcomb", "asessippi", "st-anton", "niseko-united"}


def test_pressure_levels_are_asked_at_the_top_point_only_and_kept_as_plev_summit(f, rec, resorts_by_name):
    """The pressure-level temperatures ride in the top-point hourly request (the summit, or
    a small hill's single point) and in no other; om_store keeps that answer as plev_summit
    too, where the Kuchera code reads it."""
    res = _driver("openmeteo_hourly_top", ["Alta", "Asessippi"],
                  [{"path": "/v1/forecast", "mode": "replay", "om": [rec["plev"]]}])
    a, s = resorts_by_name["Alta"], resorts_by_name["Asessippi"]
    assert len(res["_log"]) == 1
    q = res["_log"][0]["query"]
    assert f"elevation={a['summit_m']},{s['base_m']}&" in q
    assert all(v in q for v in f.PLEV_HEIGHT_M)
    for kind, _ in f.OM_FORECAST_CALLS:
        assert ("hPa" in f._om_url(kind, [1.0], [2.0], [300])) == (kind == "hourly_top"), kind
    labels = {}
    f.om_store(labels, "hourly_top", "base", rec["plev"])
    f.om_store(labels, "daily_hill", "base", rec["daily_base"])
    assert labels == {"hourly_base": rec["plev"], "plev_summit": rec["plev"], "daily_base": rec["daily_base"]}
    labels = {}
    f.om_store(labels, "hourly_core", "mid", rec["hourly_base"])
    f.om_store(labels, "daily_top", "summit", rec["daily_base"])
    assert labels == {"hourly_mid": rec["hourly_base"], "daily_summit": rec["daily_base"]}


# ----------------------------------------------------------------------------- pacing


def test_thirty_resorts_a_request(f):
    assert f.OM_BATCH_RESORTS == 30
    R = f.build_resorts()
    R = [r for r in R if not r["single_point"]] + [r for r in R if r["single_point"]]   # hills have no core point
    names = [r["name"] for r in R[:31]]
    pts = load_fixture("om_hourly_probe.json")
    res = _driver("openmeteo_hourly_core", names, [{"path": "/v1/forecast", "mode": "replay", "om": pts}])
    n_pts = [len(e["query"].split("latitude=")[1].split("&")[0].split(",")) for e in res["_log"]]
    assert n_pts == [sum(len(f._om_core_points(r)) for r in R[:30]), len(f._om_core_points(R[30]))] == [60, 2]
    assert len(res["om"]) == 31 and res["failed_chunks"] == []
    # the longest request the full roster makes stays a modest URL, and the heaviest stays
    # far under the free tier's 600 weighted calls a minute
    big = [r for r in R if not r["single_point"]][:30]
    p2 = [(r, e) for r in big for _, e in f._om_core_points(r)]
    url = f._om_url("hourly_core", [r["lat"] for r, _ in p2], [r["lon"] for r, _ in p2], [e for _, e in p2])
    assert len(p2) == 60 and len(url) < 4000
    heaviest = max(f.om_url_weight(f._om_url(kind, [1.0] * n, [2.0] * n, [300] * n))
                   for kind, fn in f.OM_FORECAST_CALLS for n in [30 * len(fn(big[0]) or fn(R[-1]))])
    assert heaviest == f.om_url_weight(url) == 60.0


def test_request_count_for_the_full_roster(f):
    """The arithmetic in the time-budget comment: 5 + 5 + 5 + 6 + 5 + 11 forecast requests,
    1 check and 13 model requests = 51 for 308 resorts."""
    R = f.build_resorts()

    def batches(rs, group=None):
        n, last, size = 0, object(), 0
        for r in rs:
            k = group(r) if group else None
            if k != last or size == f.OM_BATCH_RESORTS:
                n, last, size = n + 1, k, 0
            size += 1
        return n

    per_kind = {kind: batches([r for r in R if fn(r)]) for kind, fn in f.OM_FORECAST_CALLS}
    assert per_kind == {"daily_base": 5, "daily_mid": 5, "daily_top": 5, "daily_hill": 6,
                        "hourly_core": 5, "hourly_top": 11}
    assert batches(R, f.model_group) == 13
    assert sum(per_kind.values()) + 1 + 13 == 51


class _SilentTLSPeer:
    """Accepts TCP connections and never speaks: a TLS handshake against it hangs, which is
    how Open-Meteo's front end has been failing on new connections since 8 Dec 2026."""

    def __enter__(self):
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(8)
        self.port = self.sock.getsockname()[1]
        self.held = []
        self.stop = False

        def serve():
            self.sock.settimeout(0.2)
            while not self.stop:
                try:
                    c, _ = self.sock.accept()
                    self.held.append(c)
                except OSError:
                    continue

        self.thread = threading.Thread(target=serve, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *a):
        self.stop = True
        self.thread.join(2)
        for c in self.held:
            c.close()
        self.sock.close()


def _plain_fetch(f, url, **kw):
    return f._fetch(url, attempts=1, backoff_s=[0], headers=None, counter=f.HttpCounter(), want_json=True, **kw)


def test_hung_handshake_costs_the_connect_timeout_not_the_whole_timeout(f):
    with _SilentTLSPeer() as peer:
        url = f"https://127.0.0.1:{peer.port}/v1/forecast?latitude=1"
        t0 = time.monotonic()
        body, info = _plain_fetch(f, url, timeout_s=30, connect_timeout_s=1)
        el = time.monotonic() - t0
        assert body is None and "timed out" in info.lower()
        assert 0.9 <= el < 4, el
        # without the connect limit the same hang lasts the whole timeout, as before
        t0 = time.monotonic()
        body, info = _plain_fetch(f, url, timeout_s=3)
        el = time.monotonic() - t0
        assert body is None and 2.8 <= el < 6, el


def test_slow_but_live_answer_still_gets_the_full_timeout(f):
    daily = (FIXTURES / "om_daily_probe.json").read_bytes()
    with ReplayServer([{"path": "/d", "mode": "slow", "delay_s": 2.5, "body": daily}]) as s:
        t0 = time.monotonic()
        body, info = _plain_fetch(f, s.url + "/d", timeout_s=10, connect_timeout_s=0.5)
        el = time.monotonic() - t0
    assert body == json.loads(daily) and el >= 2.5


def test_open_meteo_requests_use_the_short_connect_timeout(f):
    assert f.OM_CONNECT_TIMEOUT_S == 10
    with _SilentTLSPeer() as peer:
        t0 = time.monotonic()
        got = f._om_request(f"https://127.0.0.1:{peer.port}/v1/forecast?latitude=1", 1, attempts=1)
        el = time.monotonic() - t0
    assert got is None
    assert 9.5 <= el < 20, el            # 60 s before


def test_time_budget_fits_the_workflow(f):
    """Two attempts of RUN_BUDGET_S plus the 60 s wait must fit the workflow's timeout with
    five minutes over for setup, writing and the commit, and the 124 OnTheSnow pages must
    fit the report phase with room to spare."""
    yml = (REPO / ".github" / "workflows" / "refresh_v2.yml").read_text()
    timeout_min = int(yml.split("timeout-minutes:")[1].split()[0])
    p = _py("import fetch_data_v2 as f; print(f.RUN_BUDGET_S, f.OM_RESERVE_S, f.REPORT_SPACING_S)",
            FETCH_RUN_BUDGET_S="", FETCH_OM_RESERVE_S="", FETCH_REPORT_SPACING_S="")
    budget, reserve, spacing = (float(x) for x in p.stdout.split())
    assert (budget, timeout_min) == (22 * 60, 50)
    assert 2 * budget + 60 + 5 * 60 <= timeout_min * 60
    pages = sum(1 for r in f.build_resorts() if r["ots_url"])
    assert pages == 124
    assert pages * spacing < (budget - reserve) / 3
    assert re.findall(r"- cron: '([^']+)'", yml) == ["17 */2 * * *"]


def _fetch_step_script(yml):
    """The shell of the workflow's fetch step, as written in the file."""
    block = yml.split("- name: Fetch forecast data")[1].split("run: |\n")[1].split("\n\n")[0]
    return "\n".join(line[10:] for line in block.splitlines())


def test_free_tier_schedule_fits_the_daily_quota(f):
    """Open-Meteo counts every point of a request (research: weight = variables / 10 x days / 14,
    at least 1 a point). One run of the 309-resort roster is 1,731.7 weighted calls since the
    requests were trimmed, so four runs a day fit the free 10,000 with room for a fifth start.
    The workflow is triggered every two hours and the fetcher's own gap check (FETCH_MIN_AGE_H,
    5.5 hours) lets at most five of those starts fall in one UTC day."""
    R = f.build_resorts()
    points = sum(len(f._om_points(r)) for r in R)
    tops = sum(len(f._om_top_point(r)) for r in R)
    three = sum(not r["single_point"] for r in R)
    assert (len(R), points, tops, three) == (309, 605, 309, 148)

    def weight(variables, days):
        return max(1.0, variables / 10 * max(1.0, days / 14))

    core, top = weight(7, 7 + 3), weight(7 + 5 + len(f.PLEV_HEIGHT_M), 7 + 3)
    daily, hill = weight(7, 15 + 3), weight(9, 15 + 3)        # 5, 7 and 7 variables all cost 1 a point
    assert (core, top, daily, round(hill, 3)) == (1.0, 1.6, 1.0, 1.157)
    per_run = (three * (2 * core + top + 3 * daily) + (len(R) - three) * (top + hill)
               + tops * weight(3, 7) + 2)
    assert round(per_run, 1) == 1731.7
    assert per_run == pytest.approx(f.planned_run_cost(R))   # the fetcher's own plan, same sum
    assert 2 * per_run < 5000                               # the free hourly limit: a run and its retry
    yml = (REPO / ".github" / "workflows" / "refresh_v2.yml").read_text()
    # one schedule line, every two hours; no run is skipped by the workflow itself any more
    assert re.findall(r"- cron: '([^']+)'", yml) == ["17 */2 * * *"]
    assert "SKIP_RUN" not in yml and "HAS_OM_KEY" not in yml and "Free tier: skip" not in yml
    # the gap check is on for scheduled runs and for guarded manual runs, off for a plain manual run
    gap = re.findall(r"FETCH_MIN_AGE_H: \$\{\{ \(github\.event_name == 'schedule' \|\| inputs\.guard\) "
                     r"&& '([\d.]+)' \|\| '' \}\}", yml)
    assert gap == ["5.5"]
    starts_a_day = math.ceil(24 / float(gap[0]))            # the most starts that gap allows in one UTC day
    assert starts_a_day == 5
    assert starts_a_day * per_run < 10_000
    assert (starts_a_day + 1) * per_run > 10_000            # why the gap cannot be shorter


@pytest.mark.parametrize("codes,calls,exit_code", [([0], 1, 0), ([2, 0], 2, 0), ([2, 2], 2, 2), ([1, 0], 2, 0),
                                                   ([3], 1, 1), ([4], 1, 0), ([2, 4], 2, 1), ([2, 3], 2, 3)])
def test_workflow_does_not_retry_when_the_quota_is_used_up(f, tmp_path, codes, calls, exit_code):
    """The fetch step's own shell, run for real with a stand-in for the fetcher that exits
    with the given codes: any failure is retried once, except exit 3 (Open-Meteo's daily or
    hourly limit is used up, so a second 22-minute attempt in the same hour cannot succeed)
    and exit 4 (the run did not start: a clean skip, marked for the later steps)."""
    assert (f.EXIT_OM_QUOTA, f.EXIT_NOT_STARTED) == (3, 4)
    yml = (REPO / ".github" / "workflows" / "refresh_v2.yml").read_text()
    script = _fetch_step_script(yml)
    assert script.count("python scripts/fetch_data_v2.py") == 2
    log = tmp_path / "calls"
    stub = ("python() { echo x >> \"$CALLS\"; n=$(wc -l < \"$CALLS\"); set -- $CODES; shift $((n - 1)); return $1; }\n"
            "sleep() { echo \"slept $1\"; }\n")
    p = subprocess.run(["bash", "-e", "-c", stub + script], capture_output=True, text=True, timeout=30,
                       env=dict(os.environ, CALLS=str(log), CODES=" ".join(map(str, codes)),
                                GITHUB_ENV=str(tmp_path / "github_env")))
    assert p.returncode == exit_code, p.stdout + p.stderr
    assert len(log.read_text().split()) == calls
    assert ("slept 60" in p.stdout) == (calls == 2)
    assert ("not retrying" in p.stdout) == (codes == [3])
    # exit 4 on the first attempt: a notice, and NOT_STARTED=1 for the steps that follow
    env_file = tmp_path / "github_env"
    marked = env_file.exists() and env_file.read_text() == "NOT_STARTED=1\n"
    assert marked == (codes == [4])
    assert ("::notice::Run not started" in p.stdout) == (codes == [4])
    # a failed first attempt followed by "not started" is a failed run, not a skip
    assert ("too low for a second one" in p.stdout) == (codes == [2, 4])
    for step in ("Commit and push if changed", "Source health"):
        assert f"- name: {step}\n        if: env.NOT_STARTED != '1'\n" in yml


# ----------------------------------------------------------------------------- free host only

SECRET = "sk-test-7Qx9vLm2"
URLS_CODE = ("import fetch_data_v2 as f\n"
             "for k, _ in f.OM_FORECAST_CALLS:\n    print(f._om_url(k, [1.0], [2.0], [300]))\n"
             "print(f._om_url('models', [1.0], [2.0], [300], ['best_match']))")


def test_requests_go_to_the_free_host_without_a_key():
    urls = _py(URLS_CODE).stdout.split()
    assert len(urls) == 7
    for u in urls:
        assert u.startswith("https://api.open-meteo.com/v1/forecast?latitude=1.0000&") and "apikey" not in u


def test_a_key_in_the_environment_changes_nothing():
    """The paid plan is ruled out. A leftover OPEN_METEO_API_KEY (the old optional secret)
    must not move the run to the customer host or put a key in any URL."""
    with_key = _py(URLS_CODE, OPEN_METEO_API_KEY=SECRET)
    assert with_key.stdout == _py(URLS_CODE).stdout
    assert SECRET not in with_key.stdout and "customer-api" not in with_key.stdout


def test_the_paid_plan_code_is_gone(f):
    for name in ("OM_API_KEY", "_om_drop_key", "OM_BAD_KEY_RE", "OM_KEY_REJECTED"):
        assert not hasattr(f, name), name
    assert f.OM_GIVE_UP_RE is f.OM_QUOTA_RE
    src = (SCRIPTS / "fetch_data_v2.py").read_text()
    for word in ("OPEN_METEO_API_KEY", "customer-api", "paid", "over quota"):
        assert word not in src, word
    assert src.count("apikey") == 3      # only the log-masking pattern and its two docstrings


def test_key_in_the_environment_never_reaches_the_server_or_the_log():
    """A full failing exchange with the old secret still set: no request carries it, and
    the log, the warnings and the notes never show it."""
    err = json.dumps({"error": True, "reason": "Cannot initialize WeatherVariable from invalid String value x"}).encode()
    res = _driver("openmeteo_models", ["Alta"],
                  [{"path": "/v1/forecast", "mode": "status", "code": 400, "body": err}],
                  OPEN_METEO_API_KEY=SECRET)
    assert len(res["_log"]) == 2                               # the batch, then the resort alone
    assert all("apikey" not in e["query"] for e in res["_log"])
    assert res["failed_chunks"] == ["models:0", "models:alta"]
    assert "Request failed after" in res["_stderr"] and "HTTP 400 reason" in res["_stderr"]
    assert SECRET not in res["_stderr"]
    assert SECRET not in json.dumps(res)


INVALID_KEY = b'{"reason":"The supplied API key is invalid.","error":true}'   # customer host, 11 Dec 2026


def test_an_api_key_refusal_is_an_ordinary_failed_request(rec):
    """The customer host's recorded "The supplied API key is invalid." answer (HTTP 400).
    There is no key to drop and no second host to try any more: the batch fails, each
    resort is tried once by itself, and nothing else happens."""
    res = _driver("openmeteo_models", ["Whistler Blackcomb", "Asessippi"],
                  [{"path": "/v1/forecast", "mode": "status", "code": 400, "body": INVALID_KEY}])
    assert len(res["_log"]) == 3                               # the batch, then each resort; a 400 is not retried
    assert res["om_counter"] == {"requests": 3, "retries": 0}
    assert res["om"] == {}
    assert res["failed_chunks"] == ["models:0", "models:whistler-blackcomb", "models:asessippi"]
    assert "did not accept" not in res["_stderr"] and "no further Open-Meteo calls" not in res["_stderr"]


@pytest.mark.parametrize("answer,word", [
    ({"mode": "status", "code": 429, "body": (FIXTURES / "om_error_daily_limit.json").read_bytes()}, "daily"),
    ({"mode": "status", "code": 429,
      "body": b'{"error":true,"reason":"Hourly API request limit exceeded. Please try again in the next hour."}'},
     "hourly"),
])
def test_used_up_quota_stops_open_meteo_at_once(answer, word):
    """Open-Meteo's recorded daily-limit answer (HTTP 429). Before, the batch was tried five
    times with 60 s waits and then every resort three times more; now one refusal ends the
    Open-Meteo calls of the run and every resort says why it has no forecast."""
    names = ["Alta", "Snowbird", "Whistler Blackcomb", "Asessippi"]
    t0 = time.monotonic()
    res = _driver("openmeteo_hourly_top", names, [dict(answer, path="/v1/forecast")])
    assert time.monotonic() - t0 < 30
    assert len(res["_log"]) == 1 and res["om"] == {}
    assert res["om_counter"] == {"requests": 1, "retries": 0}
    assert res["failed_chunks"][0] == "hourly_top:0"
    assert sorted(res["failed_chunks"][1:]) == ["hourly_top:alta", "hourly_top:asessippi", "hourly_top:snowbird",
                                                "hourly_top:whistler-blackcomb"]
    for r in res["resorts"]:
        assert r["notes"][-1] == (f"Open-Meteo hourly_top call skipped for this resort "
                                  f"(Open-Meteo's {word} request limit is used up)")
    assert f"Open-Meteo's {word} request limit is used up; no further Open-Meteo calls this run" in res["_stderr"]


def test_minute_limit_is_still_waited_out(f):
    """The per-minute limit clears by itself, so it must not stop the run."""
    reason = "Minutely API request limit exceeded. Please try again in one minute."
    assert not f.OM_GIVE_UP_RE.search(reason)
    assert f.OM_QUOTA_RE.search("Daily API request limit exceeded. Please try again tomorrow.")
    assert f.OM_QUOTA_RE.search("Hourly API request limit exceeded. Please try again in the next hour.")
    # the paid host's answers are no longer special
    assert not f.OM_QUOTA_RE.search("Your API key is over quota.")
    assert not f.OM_QUOTA_RE.search("The supplied API key is invalid.")


def test_redaction_in_the_http_layer(f):
    assert f._redact(f"https://h/v1/forecast?latitude=1&apikey={SECRET}&x=1") == \
        "https://h/v1/forecast?latitude=1&apikey=***&x=1"
    assert f._redact("no key here") == "no key here"
    records = []

    class Keep(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    h = Keep()
    level = f.logger.level
    f.logger.addHandler(h)
    f.logger.setLevel(logging.INFO)     # the retry line is logged at INFO
    try:
        with ReplayServer([{"path": "/d", "mode": "status", "code": 503}]) as s:
            body = f.http_json(f"{s.url}/d?apikey={SECRET}", attempts=2, backoff_s=[0], timeout_s=5)
            seen = [e["query"] for e in s.log]
    finally:
        f.logger.removeHandler(h)
        f.logger.setLevel(level)
    assert body is None and seen == [f"apikey={SECRET}"] * 2
    text = "\n".join(records)
    assert "retry in 0s after HTTP 503" in text and "Request failed after 2 attempt(s)" in text
    assert "apikey=***" in text and SECRET not in text


def test_workflow_passes_no_open_meteo_key():
    yml = (REPO / ".github" / "workflows" / "refresh_v2.yml").read_text()
    assert "OPEN_METEO" not in yml and "paid" not in yml.lower()
    assert "AEMET_API_KEY: ${{ secrets.AEMET_API_KEY }}" in yml


# ----------------------------------------------------------------------------- OnTheSnow flag


def test_tremblant_status_is_found_past_the_lift_and_run_lists(f):
    """The recorded page names 14 lifts and 102 runs between the snow figures and the status:
    16,497 characters, where the parser used to look 600 ahead and found nothing."""
    m = next(m for m in f.OTS_SNOW_RE.finditer(TREMBLANT) if '\\"base\\"' in m.group(1))
    st = f.OTS_STATUS_RE.search(TREMBLANT, m.end())
    assert st.start() - m.end() == 16497
    assert f.OTS_STATUS_RE.search(TREMBLANT, m.end(), m.end() + 600) is None
    report, observed = f.parse_onthesnow(TREMBLANT)
    assert observed == "2026-12-11"
    assert report == {"base": 0, "middle": 0, "summit": None, "last24": 0, "last48": 0, "last72": 0,
                      "_open_flag": 1, "_opening_date": "2026-11-26"}


def _tremblant(flag=None, day=None, cut_runs=False):
    """The recorded page with its own status changed to closed, its report dated today, or
    its payload cut inside the run list (as when the page splits the object across chunks)."""
    html = TREMBLANT
    m = next(m for m in SNOW_RE.finditer(html) if '\\"base\\"' in m.group(1))
    own = '\\"status\\":{\\"openFlag\\":1,\\"openingDate\\":\\"2026-11-26\\"'
    at = html.index(own, m.end())
    if cut_runs:
        cut = html.index('\\"runs\\":{', m.end()) + 400
        assert cut < at
        html = html[:cut] + html[at - 200:]
        at = html.index(own, m.end())
    if flag is not None:
        html = html[:at] + own.replace('openFlag\\":1', f'openFlag\\":{flag}') + html[at + len(own):]
    if day is not None:
        assert html.count("2026-12-11") >= 2
        html = html.replace("2026-12-11", day)
    return html


def test_closed_flag_is_read_from_the_same_resort_object(f):
    report, _ = f.parse_onthesnow(_tremblant(flag=2))
    assert (report["_open_flag"], report["_opening_date"]) == (2, "2026-11-26")
    # an unparseable sibling list falls back to the first status before the next snow object
    report, _ = f.parse_onthesnow(_tremblant(flag=2, cut_runs=True))
    assert (report["_open_flag"], report["_opening_date"]) == (2, "2026-11-26")


def test_status_of_another_resort_is_never_borrowed(f):
    """When this resort's object ends without a status, the next resort's status (the nearby
    resorts follow in the same payload) must not be taken for it."""
    m = next(m for m in f.OTS_SNOW_RE.finditer(TREMBLANT) if '\\"base\\"' in m.group(1))
    own = '\\"status\\":{\\"openFlag\\":1,\\"openingDate\\":\\"2026-11-26\\",\\"closingDate\\":\\"2027-04-18\\"},'
    at = TREMBLANT.index(own, m.end())
    html = TREMBLANT[:at] + TREMBLANT[at + len(own):]
    assert f.OTS_STATUS_RE.search(html, m.end()) is not None       # later resorts still have theirs
    report, _ = f.parse_onthesnow(html)
    assert "_open_flag" not in report


def _ots_run(f, resorts_by_name, html):
    with ReplayServer([{"path": "/ots/", "mode": "replay", "body": html.encode("utf-8"), "ctype": "text/html"}]) as s:
        r = dict(resorts_by_name["Tremblant"], notes=[])
        r["ots_url"] = f"{s.url}/ots/tremblant"
        w, ps = [], {}
        f.onthesnow_all([r], w, ps)
        ua = s.log[0]["ua"]
    assert ua == f.BROWSER_UA and ps["OnTheSnow"] == "1/1"
    return r


def test_closed_resorts_placeholder_zeros_are_not_published(f, resorts_by_name):
    """The page as recorded (open, 0 cm reported) is used; the same page with the resort
    closed is not, because a closed resort's zeros are placeholders."""
    today = datetime.now(timezone.utc).date().isoformat()
    r = _ots_run(f, resorts_by_name, _tremblant(day=today))
    assert r["ots_report"]["base_cm"] == 0.0 and r["ots_observed"] == today
    r = _ots_run(f, resorts_by_name, _tremblant(flag=2, day=today))
    assert "ots_report" not in r
    assert r["notes"] == ["The resort is closed until Thursday 26 November, and OnTheSnow shows zeros for "
                          "closed resorts, so its report is not used"]
    assert f.choose_depth(dict(r, stations=[]))["value_cm"] is None
