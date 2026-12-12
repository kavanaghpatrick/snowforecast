"""Canada on the dashboard: the range filter, province scoping, small hills and the size cap.

Runs the real render functions and the real app over a recorded fetcher run
(fixtures/canada_sample.json.gz: 2 USA resorts, 7 Canadian resorts with three
forecast points and 9 Canadian small hills with one, in 6 provinces; nothing in
the records is changed). Assertions are about structure, never about a date
word, so they hold whenever the suite runs.
"""

from __future__ import annotations

import gzip
import json
import re
import subprocess
import sys
from datetime import datetime, timezone

import pytest

from conftest import DASH_DIR, FIXTURES, LEAK, D, E, P, R, UNITS, usable_resorts, visible
from test_dv2_app import _env, _tree, refuse_proxy, run_app  # noqa: F401  (refuse_proxy is a fixture)

RAW = gzip.decompress((FIXTURES / "canada_sample.json.gz").read_bytes()).decode("utf-8")
DATA = json.loads(RAW)
RESORTS = usable_resorts(DATA)
BY_ID = {r["id"]: r for r in RESORTS}
CANADA = [r for r in RESORTS if r["country"] == "Canada"]
SMALL = [r for r in RESORTS if r.get("single_point") is True]
BIG = [r for r in RESORTS if r.get("single_point") is not True]
SMALL_IDS = [r["id"] for r in SMALL]
NOW = datetime.now(timezone.utc)


def ctx(r, units="cm", scope="nearby"):
    return R.Ctx(r["id"], scope, "next3", units)


def test_fixture_is_the_mix_the_tests_need():
    assert len(SMALL) == 9 and len(CANADA) == 16 and len(RESORTS) == 18
    assert len({r["region"] for r in CANADA}) == 6
    assert all(r["country"] == "Canada" for r in SMALL)
    assert D._usable(DATA)


# ----------------------------------------------------------------------------
# Country order and the Canada range filter
# ----------------------------------------------------------------------------

def test_canada_follows_usa_in_country_order():
    i = D.COUNTRY_ORDER.index("USA")
    assert D.COUNTRY_ORDER[i + 1] == "Canada"
    rows = D.sort_resorts(RESORTS, "name")
    assert [r["country"] for r in rows] == ["USA"] * 2 + ["Canada"] * 16
    # inside Canada, A-Z goes province by province
    regions = [r["region"] for r in rows if r["country"] == "Canada"]
    assert regions == sorted(regions)


def test_canada_range_sits_beside_us():
    assert E.RANGES[-2:] == (("us", "US"), ("canada", "Canada"))
    assert "canada" in E.RANGE_KEYS


def test_in_range_canada_is_by_country():
    for r in RESORTS:
        assert E.in_range(r, "canada") is (r["country"] == "Canada")
        assert E.in_range(r, "all")
        if r["country"] == "Canada":
            # no other range claims a Canadian resort
            assert not any(E.in_range(r, k) for k in ("japan", "alps", "pyrenees", "us")), r["id"]


def test_real_roster_has_no_canada_rows_under_other_ranges(resorts):
    """The live file's own resorts: the new key takes none of them from their range."""
    for r in resorts:
        assert E.in_range(r, "canada") is (r.get("country") == "Canada")


@pytest.mark.parametrize("units", UNITS)
def test_all_page_canada_filter(units):
    h = E.page(RESORTS, "next3", "desc", units, RESORTS[0]["id"], rng="canada")
    rows = re.findall(r'<td class="first">(.*?)</td>', h)
    assert len(rows) == len(CANADA)
    names = {R.escape(r["name"]) for r in CANADA}
    for cell in rows:
        assert re.search(r">([^<]+)</a>", cell).group(1) in names
        # the province stands where the country word would say "Canada" 16 times
        label = re.search(r'<span class="label">([^<]+)</span>', cell).group(1)
        assert label in {R.escape(r["region"]) for r in CANADA}
    assert re.search(r'range=canada[^"]*" target="_self" class="is-current">Canada</a>', h)
    # every sort and header link keeps the filter
    for href in re.findall(r'<th[^>]*><a href="([^"]+)"', h):
        assert "range=canada" in href
    # the leader is Canadian, or one of the fixed no-leader sentences
    lead = re.search(r'<p class="leaders[^>]*>(.*?)</p>', h)
    if lead and "<a" in lead.group(1):
        assert re.search(r">([^<]+)</a>", lead.group(1)).group(1) in names
    assert not LEAK.search(visible(h))


def test_all_page_other_ranges_keep_the_country_word():
    h = E.page(RESORTS, "name", "asc", "cm", RESORTS[0]["id"], rng="all")
    labels = re.findall(r'<td class="first">.*?<span class="label">([^<]+)</span>', h)
    assert labels.count("Canada") == 16 and labels.count("USA") == 2
    h = E.page(RESORTS, "name", "asc", "cm", RESORTS[0]["id"], rng="us")
    assert len(re.findall(r'<td class="first">', h)) == 2


def test_canada_has_no_likely_range():
    """Canada was never backtested, so it borrows no other country's range."""
    import skill
    for v in (5, 12, 40, 90):
        assert skill.likely_range("Canada", v) is None
        assert skill.likely_range("USA", v) is not None
    for r in CANADA:
        for units in UNITS:
            assert R.hero_range_words(r, 30.0, ctx(r, units)) is None
            assert "Likely" not in R.hero_block(r, ctx(r, units))


# ----------------------------------------------------------------------------
# Province scope
# ----------------------------------------------------------------------------

def test_country_scope_is_the_province_for_canada():
    for r in CANADA:
        rows = D.scope_resorts(RESORTS, r, "country")
        assert r in rows
        assert {x["region"] for x in rows} == {r["region"]} and {x["country"] for x in rows} == {"Canada"}
        assert len(rows) == sum(1 for x in CANADA if x["region"] == r["region"])
        assert D.scope_label(r) == r["region"]


def test_country_scope_is_unchanged_elsewhere(resorts):
    alta = BY_ID["alta"]
    assert [x["id"] for x in D.scope_resorts(RESORTS, alta, "country")] == ["alta", "mt-baker"]
    assert D.scope_label(alta) == "USA"
    for r in resorts:   # the live file: whole country, labelled by country
        if r.get("country") == "Canada":
            continue
        rows = D.scope_resorts(resorts, r, "country")
        assert len(rows) == sum(1 for x in resorts if x.get("country") == r.get("country"))
        assert D.scope_label(r) == (r.get("country") or "Country")


def test_canadian_resort_without_a_region_falls_back_to_country():
    r = dict(BY_ID["whistler-blackcomb"], region=None)
    assert D.scope_label(r) == "Canada"
    assert len(D.scope_resorts(RESORTS, r, "country")) == len(CANADA)


@pytest.mark.parametrize("rid", ["whistler-blackcomb", "edmonton-ski-club", "tremblant", "brookvale"])
@pytest.mark.parametrize("units", UNITS)
def test_compare_section_names_the_province(rid, units):
    r = BY_ID[rid]
    c = ctx(r, units, scope="country")
    rows = D.sort_resorts(D.scope_resorts(RESORTS, r, "country"), "next3", units)
    h = R.compare_section(r, rows, c, len(RESORTS), "?view=all")
    show = re.search(r"Show: (.*?)</p>", h).group(1)
    assert [re.sub(r"<[^>]+>", "", x) for x in show.split(R.DOT)] == ["Nearby", r["region"], "All 18 resorts"]
    assert re.search(r'class="is-current">' + re.escape(R.escape(r["region"])) + "</a>", show)
    assert len(re.findall(r"<tr", h)) - 1 == len(rows)
    # one province, one country: no country word in the rows
    assert '<span class="label">' not in h


def test_nearby_stays_ten_rows_and_crosses_the_border():
    w = BY_ID["whistler-blackcomb"]
    near = D.scope_resorts(RESORTS, w, "nearby")
    assert len(near) == 10 and near[0] is w
    assert near[1]["id"] == "mt-baker"   # 170 km away, in the USA
    h = R.compare_section(w, D.sort_resorts(near, "next3", "cm"), ctx(w), len(RESORTS), "?view=all")
    assert '<span class="label">USA</span>' in h and '<span class="label">Canada</span>' in h


# ----------------------------------------------------------------------------
# Small hills: one forecast for the whole hill
# ----------------------------------------------------------------------------

@pytest.mark.parametrize("rid", SMALL_IDS)
def test_small_hill_bands_are_all_base(rid):
    r = BY_ID[rid]
    assert D.single_point(r)
    assert D.hero_elevation(r) == D.flag_band(r) == D.watch_band(r) == D.powder_band_key(r) == D.top_band(r) == "base"
    # the real mid and summit heights are in the file but hold no forecast
    assert r["mid_elevation_m"] is not None and r["summit_elevation_m"] is not None
    assert r["next_72h"]["mid_cm"] is None and r["next_72h"]["summit_cm"] is None
    assert D.next3(r) == D.next3_band(r, "base") and D.next3(r) is not None
    assert D.week_total(r) is not None and D.extended_total(r) is not None


def test_three_point_resorts_keep_their_bands():
    for r in BIG:
        assert not D.single_point(r)
        assert D.flag_band(r) == D.watch_band(r) == D.powder_band_key(r) == "mid"
        assert D.top_band(r) == "summit"
        assert [b for b, *_ in R.strip_bands(r)][0] == "summit"
        assert R.SMALL_HILL_SENTENCE not in R.first_screen(r, [], ctx(r), NOW)


@pytest.mark.parametrize("rid", SMALL_IDS)
@pytest.mark.parametrize("units", UNITS)
def test_small_hill_first_screen(rid, units):
    r = BY_ID[rid]
    c = ctx(r, units)
    # one band row, base to summit, carrying the hero's own number
    assert [(b, name) for b, name, _lo, _hi in R.strip_bands(r)] == [("base", "Base–summit")]
    [(wide, narrow, v, _word)] = R.band_rows(r, c)
    lo, hi = R.elev_str(r["elevation_m"], units), R.elev_str(r["summit_elevation_m"], units)
    assert wide.startswith(f"Base–summit {lo}–{hi}")
    # phone width shows the narrow label: the whole range, never the base height alone
    # under a summit name ("Base–summit 620 m" for a hill that tops out at 660 m)
    assert narrow == wide.removeprefix("Base–summit ") and narrow.startswith(f"{lo}–{hi}")
    assert f'<span class="ln">{narrow}</span>' in R.bands_block(r, c)
    assert v == R.snow_val(D.next3(r), units)
    bands = R.bands_block(r, c)
    assert bands.count('class="bl"') == 1 and R.DASH not in bands
    assert not re.search(r">(Summit|Mid|Base) \d", bands)
    # the elevation line keeps the real base-to-summit range
    assert f"{lo}–{hi}" in R.where_line(r, c) and "Canada" in R.where_line(r, c)
    # the one sentence, once, on the hero caption line
    page = R.first_screen(r, [], c, NOW)
    assert page.count(R.SMALL_HILL_SENTENCE) == 1
    cap = re.search(r'<p class="caption gap0">([^<]*)</p>', R.hero_block(r, c)).group(1)
    assert cap.startswith("Whole hill: ") and R.SMALL_HILL_SENTENCE in cap
    assert "Mid-mountain" not in cap and "Base:" not in cap and "Summit" not in cap
    t = visible(page)
    assert not LEAK.search(t)
    # the only dash a small hill's first screen may show is a missing snow depth
    assert t.count(R.DASH) == (0 if D.is_num(r["depth"]["value_cm"]) else 1)
    assert R.split_line(r, c) is None and R.low_threat(r, c) is None


def test_small_hill_sentence_is_short_and_plain():
    assert len(R.SMALL_HILL_SENTENCE.split()) <= 8   # ux spec 2.1 rule 2
    assert R.SMALL_HILL_SENTENCE.endswith(".")


def test_small_hill_copy_says_models_not_forecast():
    """docs/copy_audit.md section 5: "Models, not 'forecasts', for model output"."""
    for text in (R.SMALL_HILL_SENTENCE, R.figures_caption(SMALL, "mid"), R.figures_caption(RESORTS, "mid"),
                 R.figures_caption(BIG, "mid")):
        assert "forecast" not in text.lower(), text
        assert len(text.split(". ")[-1].split()) <= 8


@pytest.mark.parametrize("rid", SMALL_IDS)
@pytest.mark.parametrize("units", UNITS)
def test_small_hill_day_table_and_rows(rid, units):
    r = BY_ID[rid]
    c = ctx(r, units)
    sec = R.daily_table(r, c)
    week = sec.partition('<details class="ext')[0]
    # seven day rows and the total, every one a number
    nums = re.findall(r'<span class="n(?: accent)?">([^<]*)</span>', week)
    assert len(nums) == 8 and R.DASH not in nums
    assert not LEAK.search(visible(sec))
    row = R.resort_row(r, units, r["id"], "?", 50, km="", show_ext=True)
    cells = re.findall(r"<td[^>]*>(.*?)</td>", row)
    # bar, 3-day, 7-day, last 3 days, best day, watch, depth, days 8-15: only depth may be the dash
    assert R.DASH not in (cells[3], cells[4], cells[5], cells[9])
    assert cells[6] != ""   # the best-day cell is never blank
    assert isinstance(P.resort_line(r, units), str)


def test_small_hill_rain_words_come_from_its_one_forecast():
    """Rain flags read the base band: with the old mid-band lookup a small
    hill could never show "rain"."""
    said = 0
    for r in SMALL:
        for d in r["days"]:
            if d.get("horizon") != "short":
                continue
            rr = d["derived"]["rain_risk"]
            assert rr["mid"] is None and rr["summit"] is None
            rains = D.is_num(d["base"]["rain_mm"]) and d["base"]["rain_mm"] >= 1
            words = R.watch_day(r, d)
            assert ("rain" in words) is (rr["base"] is True and rains), (r["id"], d["index"])
            said += "rain" in words
    assert said >= 5, "the fixture must hold rainy small-hill days, or this proves nothing"
    # the 3-day threat too: these three have rain inside the headline window
    for rid in ("blue-mountain", "calabogie-peaks", "ski-garceau"):
        t = D.rain_threat_72h(BY_ID[rid])
        assert t is not None and t["kind"] == "threat"
        assert R.watch_resort(BY_ID[rid])[0] in ("rain", "wet snow")
    assert D.rain_threat_72h(BY_ID["asessippi"]) is None
    assert "rain" in R._spoil_reasons(BY_ID["blue-mountain"])
    assert "wind" in R._spoil_reasons(BY_ID["hidden-valley-ab"])


def test_small_hill_powder_score_reads_the_one_forecast():
    scored = 0
    for r in SMALL:
        for d in r["days"]:
            s = D.powder_score(r, d)
            if s is not None:
                scored += 1
                assert s["band"] == "base" and s["snow_cm"] == d["base"]["snowfall_cm"]
        for i in range(4):
            assert P.forecast_verdict(r, i)[0] is None or P.forecast_verdict(r, i)[0]["score"]["band"] == "base"
        for d in r["days"]:
            assert P.snow_down_to(r, d) in (None, "base")
    assert scored >= 5


def test_figures_caption():
    assert R.figures_caption(BIG, "mid") == "All figures are for mid-mountain."
    assert R.figures_caption(SMALL, "mid") == "Each small hill has one figure."
    assert R.figures_caption(RESORTS, "mid") == "Figures are for mid-mountain. Small hills have one figure."
    assert R.figures_caption([], "base") == "All figures are for base."
    # a small hill's own page compares it with bigger resorts: never "for base"
    e = BY_ID["edmonton-ski-club"]
    rows = D.scope_resorts(RESORTS, e, "country")
    h = R.compare_section(e, rows, ctx(e, scope="country"), len(RESORTS), "?view=all")
    assert "Figures are for mid-mountain. Small hills have one figure." in h
    assert "Figures are for mid-mountain. Small hills have one figure." in E.page(RESORTS, "next3", "desc", "cm", "alta")


@pytest.mark.parametrize("units", UNITS)
def test_every_page_renders_for_every_fixture_resort(units):
    """Everything app.main() calls, over the recorded Canadian run."""
    upd = D.updated_utc(DATA)
    D.default_resort(RESORTS)
    P.any_powder(RESORTS)
    pages = [P.page(RESORTS, units, RESORTS[0]["id"])]
    pages += [E.page(RESORTS, col, d, units, RESORTS[0]["id"], rng=rng)
              for col in E.SORT_KEYS for d in E.DIRS for rng in E.RANGE_KEYS]
    for r in RESORTS:
        c = ctx(r, units)
        near = D.scope_resorts(RESORTS, r, "nearby")
        page = (E.nav("resort", r["id"], units, upd, False, r, {"resort": r["id"]}, False)
                + R.screen1_main(r, c, NOW, near) + P.resort_line(r, units) + R.daily_table(r, c)
                + R.stations_section(r, c) + R.footer(DATA, c))
        for scope in ("nearby", "country"):
            for sort in D.SORTS:
                rows = D.sort_resorts(D.scope_resorts(RESORTS, r, scope), sort, units)
                page += R.compare_section(r, rows, R.Ctx(r["id"], scope, sort, units), len(RESORTS), "?view=all")
        assert isinstance(R.option_label(r), str) and r["region"] in R.option_label(r)
        pages.append(page)
    for h in pages:
        assert "\n\n" not in h
        t = visible(h)
        assert not LEAK.search(t), LEAK.search(t).group(0)
        if units == "in":
            assert "°C" not in t and not re.search(r"\d mm\b", t)


# ----------------------------------------------------------------------------
# The size cap on the GitHub read, against a real local server
# ----------------------------------------------------------------------------

def test_size_cap_holds_the_full_roster():
    """About 39 KB a three-point resort, 29 KB a small hill: the 308-resort
    file (147 three-point resorts, 161 small hills) is about 10 MB, over the old 8 MB cap. The cap leaves it room to
    double, and stays a cap."""
    per_big = max(len(json.dumps(r, separators=(",", ":"))) for r in BIG)
    per_small = max(len(json.dumps(r, separators=(",", ":"))) for r in SMALL)
    full = 147 * per_big + 161 * per_small
    assert full > 8 * 1024 * 1024
    assert 2 * full < D.GITHUB_MAX_BYTES <= 64 * 1024 * 1024


_SERVE = r"""
import gzip, http.server, json, sys, threading
sys.path.insert(0, {dash!r})
import data as D
raw = open({path!r}, "rb").read()
doc = json.loads(gzip.decompress(raw))
one = doc["resorts"]
def body(n_bytes):
    out = dict(doc)
    out["resorts"] = (one * (n_bytes // len(json.dumps(one)) + 1))
    return gzip.compress(json.dumps(out).encode(), 1)
BODIES = {{"/full": body(11 * 1024 * 1024), "/over": body(D.GITHUB_MAX_BYTES + 1024 * 1024),
          "/cut": body(11 * 1024 * 1024)[:200000]}}
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        b = BODIES[self.path]
        self.send_response(200); self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def log_message(self, *a): pass
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
base = "http://127.0.0.1:%d" % srv.server_address[1]
res = {{}}
for k in BODIES:
    obj, why = D._fetch_github(base + k)
    res[k] = [None if obj is None else len(obj["resorts"]), why, D._read_github(base + k) is None]
print(json.dumps(res))
"""


def test_github_read_takes_a_full_size_file_and_names_a_refusal():
    """The real read against a real local server: an 11 MB file (bigger than
    the old cap) is read; a file over the cap is refused with its reason, and
    so is a download cut short. Nothing fails without a reason."""
    code = _SERVE.format(dash=str(DASH_DIR), path=str(FIXTURES / "canada_sample.json.gz"))
    env = {k: v for k, v in _env_no_proxy().items()}
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=120)
    assert r.returncode == 0, r.stderr[-1500:]
    res = json.loads(r.stdout.strip().splitlines()[-1])
    n, why, plain_none = res["/full"]
    assert n and n > 300 and why is None and plain_none is False
    assert res["/over"] == [None, f"file is over {D.GITHUB_MAX_BYTES // (1024 * 1024)} MB", True]
    assert res["/cut"][0] is None and res["/cut"][1] and res["/cut"][2] is True


def _env_no_proxy():
    import os
    env = {k: v for k, v in os.environ.items()
           if k.lower() not in ("https_proxy", "http_proxy", "all_proxy", "snow_fixture")}
    env["NO_PROXY"] = env["no_proxy"] = "127.0.0.1"
    return env


# ----------------------------------------------------------------------------
# The real app over the recorded run
# ----------------------------------------------------------------------------

def test_app_renders_canada(tmp_path, refuse_proxy):  # noqa: F811
    app = _tree(tmp_path, raw=RAW)
    cases = [{"params": {"resort": "whistler-blackcomb"}, "text": True},
             {"params": {"resort": "edmonton-ski-club", "scope": "country"}, "text": True},
             {"params": {"resort": "blue-mountain", "units": "in"}, "text": True},
             {"params": {"view": "all", "range": "canada"}, "text": True},
             {"params": {"view": "all", "range": "canada", "sort": "name", "dir": "asc", "units": "in"}},
             {"params": {"view": "powder", "resort": "asessippi"}},
             {"params": {"resort": "alta", "debug": "1"}},
             {"params": {}}]
    res = run_app(app, cases, refuse_proxy)
    for x in res:
        assert x["exceptions"] == [], x["exceptions"]
        assert not x["error_screen"] and x["leak"] is None, (x["params"], x["leak"])
        assert x["md_len"] > 2000
        if "view" not in x["params"]:
            assert x["has_verdict"], x["params"]
    big, small, small_in, canada = (x["text"] for x in res[:4])
    assert "Show: Nearby · British Columbia · All 18 resorts" in big
    assert R.SMALL_HILL_SENTENCE not in big and "Summit" in big and "Mid" in big
    assert "Show: Nearby · Alberta · All 18 resorts" in small
    assert small.count(R.SMALL_HILL_SENTENCE) == 1 and "Whole hill: " in small
    assert "Base–summit 620–660" in small and "620–660" in small.split("Whole hill")[0]
    assert not re.search(r"\b(Summit|Mid) \d", small)
    assert small_in.count(R.SMALL_HILL_SENTENCE) == 1 and "Base–summit 750–1,480" in small_in
    assert "Show: All · Japan · Alps · Pyrenees · US · Canada" in canada
    assert "Alta" not in canada.split("Sort by:")[1].split("Sources")[0]
    assert re.search(r"Whistler Blackcomb\s+British Columbia", canada)
    # the refused GitHub read is named on the debug page, never silent
    assert res[6]["github_read"] and res[6]["github_read"].startswith("github_read: not used, ")
    assert res[0]["github_read"] is None   # and only there
