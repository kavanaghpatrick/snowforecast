"""Canadian snow-depth stations (docs/depth_coverage_plan.md section 8).

Two providers, each run unmodified in a subprocess against the feed as recorded on
11 Dec 2026 at 18:48 UTC, seconds after the real sample run started at 18:48:17 UTC:

  rscq_horaire_24h_subset.csv.gz   Quebec climate network hourly file (RSCQ): the header and the
                                   whole rows of every configured station plus two others, byte
                                   for byte. Snow depth is NESOL in cm; times are Eastern Standard Time.
  bcrfc_sd_subset.csv.gz           BC River Forecast Centre SD.csv: the configured stations' columns
                                   plus two others, rows from 7 Dec 00:00 UTC. Depth in cm; times UTC.
  bcrfc_stations_subset.json       The BC station list (WFS) for the same 13 stations.

The expected depths and times below are the ones the real run published, checked by hand
against the raw feeds. Failure cases change the recorded payload in one place and nothing else.
"""

import copy
import csv
import gzip
import io
import json
from datetime import datetime, timedelta, timezone

import pytest

from conftest import FIXTURES, fixture_bytes

RUN = datetime(2026, 12, 11, 18, 48, 17, tzinfo=timezone.utc)
RSCQ_HOST = r"stqc380donopppdtce01\.blob\.core\.windows\.net"
BC_DATA_HOST = r"www\.env\.gov\.bc\.ca"
BC_LIST_HOST = r"openmaps\.gov\.bc\.ca"


def _gunzip(name):
    return gzip.decompress((FIXTURES / name).read_bytes())


RSCQ_CSV = _gunzip("rscq_horaire_24h_subset.csv.gz")
BC_CSV = _gunzip("bcrfc_sd_subset.csv.gz")
BC_LIST = fixture_bytes("bcrfc_stations_subset.json")


def rscq_rules(body=RSCQ_CSV):
    return [{"host": RSCQ_HOST, "path": r"Horaire_GROUPER_24h\.csv", "mode": "replay", "body": body,
             "ctype": "text/csv"}]


def bc_rules(data=BC_CSV, stations=BC_LIST):
    return [{"host": BC_DATA_HOST, "path": r"/asws/data/SD\.csv", "mode": "replay", "body": data,
             "ctype": "text/csv"},
            {"host": BC_LIST_HOST, "path": r"SSL_SNOW_ASWS_STNS_SP", "mode": "replay", "body": stations}]


def rscq_rows():
    return list(csv.DictReader(io.StringIO(RSCQ_CSV.decode("utf-8-sig"))))


def rscq_edit(fn):
    """The recorded Quebec file with fn(row) applied to every data row; header and BOM kept."""
    text = RSCQ_CSV.decode("utf-8-sig")
    rd = csv.DictReader(io.StringIO(text))
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=rd.fieldnames, quoting=csv.QUOTE_ALL, lineterminator="\r\n")
    w.writeheader()
    for row in rd:
        fn(row)
        w.writerow(row)
    return ("﻿" + out.getvalue()).encode("utf-8")


def bc_edit(fn):
    """The recorded BC file with fn(time_text, {station_id: column}, cells) applied to every data row."""
    rows = list(csv.reader(io.StringIO(BC_CSV.decode("utf-8"))))
    col = {h.split(" ", 1)[0]: i for i, h in enumerate(rows[0]) if i}
    for rec in rows[1:]:
        fn(rec[0], col, rec)
    out = io.StringIO()
    csv.writer(out, lineterminator="\r\n").writerows(rows)
    return out.getvalue().encode("utf-8")


def _station(res, resort, sid):
    return next(s for s in res["by_name"][resort]["stations"] if s["id"] == sid)


def _freshness(f, resorts_by_name, res, resort, run_utc):
    """The fetcher's own staleness step and depth choice on the rows a provider produced."""
    r = copy.deepcopy(resorts_by_name[resort])
    r["notes"] = []
    r["stations"] = copy.deepcopy(res["by_name"][resort]["stations"])
    f.mark_freshness(r, run_utc)
    return r


# ----------------------------------------------------------------------------- registration


def test_providers_registered_everywhere(f, v):
    for p in ("RSCQ", "BCRFC"):
        assert " " not in p                      # the dashboard reads the station name after one word
        assert p in f.STATION_PROVIDERS and p in v.STATION_PROVIDERS
        assert f.STATION_MAX_AGE_H[p] == 6


def test_sources_block_names_the_new_providers(f):
    def resort(country, provider):
        return {"country": country, "depth": {"provider": provider, "report": None},
                "stations": [{"provider": provider, "depth_cm": 10.0}], "recent": {"measured": None}}
    out = f.sources_block([resort("Canada", "RSCQ"), resort("Canada", "BCRFC")])
    assert out["base_depth"]["Canada"] == "Quebec climate network stations (1 of 2), BC snow stations (1 of 2)"
    by_id = {s["id"]: s for s in out["list"]}
    assert set(by_id) == {"open-meteo", "rscq", "bcrfc"}
    assert "CC BY 4.0" in by_id["rscq"]["name"]
    assert "Open Government Licence – British Columbia" in by_id["bcrfc"]["used_for"]
    assert all(s["kind"] == "measured" and s["url"].startswith("https://") for s in (by_id["rscq"], by_id["bcrfc"]))


def test_station_config_is_well_formed(f, resorts_by_name):
    import resorts_canada
    assert len(resorts_canada.CANADA_STATIONS) == 35
    for name, rows in resorts_canada.CANADA_STATIONS.items():
        r = resorts_by_name[name]
        assert r["country"] == "Canada"
        assert 1 <= len(rows) <= 3
        assert r["station_cfg"] == [tuple(x) for x in rows]
        assert len({(p, sid) for p, sid, _, _ in rows}) == len(rows)
        for p, _sid, _label, stype in rows:
            assert p in ("RSCQ", "BCRFC") and stype is None
        assert not any("No snow station" in n for n in r["notes"])


@pytest.mark.parametrize("provider,func,make_rules", [("RSCQ", "rscq_batch", rscq_rules),
                                                      ("BCRFC", "bcrfc_batch", bc_rules)])
def test_every_configured_station_is_in_the_feed_and_passes_the_rules(run_provider, resorts_by_name,
                                                                      provider, func, make_rules):
    """Ids and names in the config are the feed's own, and every station is inside 15 km and the window."""
    names = [n for n, r in resorts_by_name.items() if any(c[0] == provider for c in r["station_cfg"])]
    assert len(names) == {"RSCQ": 24, "BCRFC": 11}[provider]
    res = run_provider(func, names, make_rules(), run_utc=RUN)
    assert res["status"] == {provider: "ok"}
    assert res["warnings"] == []
    for n in names:
        got = res["by_name"][n]
        cfg = [c for c in resorts_by_name[n]["station_cfg"] if c[0] == provider]
        assert [(s["id"], s["name"]) for s in got["stations"]] == [(c[1], c[2]) for c in cfg], n
        assert not any("removed" in x for x in got["notes"]), got["notes"]
        # stations between the base and the top first, then nearest first: a valley station
        # below the base is never ranked over one on the mountain (Le Massif, Fernie)
        order = [(not got["base_m"] <= s["elevation_m"] <= got["summit_m"], s["distance_km"])
                 for s in got["stations"]]
        assert order == sorted(order), n
        assert max(km for _, km in order) <= 15.0
        for s in got["stations"]:
            assert got["base_m"] - 300 <= s["elevation_m"] <= got["summit_m"] + 300
            assert s["depth_cm"] is not None and 0 <= s["depth_cm"] < 600  # all reported on 11 Dec
            age_h = (RUN - datetime.fromisoformat(s["observed_utc"].replace("Z", "+00:00"))).total_seconds() / 3600
            assert 0 <= age_h <= 6


# ----------------------------------------------------------------------------- Quebec (RSCQ)

QC = ["Le Massif", "Mont Sutton", "Val-d'Irène", "Mont Miller"]


def test_rscq_normal_reading(run_provider):
    res = run_provider("rscq_batch", QC, rscq_rules(), run_utc=RUN)
    assert res["status"] == {"RSCQ": "ok"} and res["warnings"] == []
    assert len(res["_proxy_log"]) == 1                    # one request for every station
    assert res["_proxy_log"][0]["ua"].startswith("snowforecast/")
    want = {   # resort, station: (name, elevation, km, depth, 24 h change), as published by the real run
        ("Le Massif", "7046004"): ("Petite-Rivière-Saint-François", 8, 4.4, 0.0, 0.0),
        ("Le Massif", "70469C1"): ("Saint-Cassien-des-Caps (forêt)", 464, 10.3, 6.8, 0.5),
        ("Mont Sutton", "7028292"): ("Sutton", 211, 8.4, 0.0, -0.7),
        ("Val-d'Irène", "7050141"): ("Amqui-2", 181, 10.6, 13.0, -0.2),
        ("Mont Miller", "7055382"): ("Murdochville", 495, 5.5, 19.1, -0.7),
    }
    for (resort, sid), (name, elev, km, depth, ch24) in want.items():
        s = _station(res, resort, sid)
        assert (s["provider"], s["name"], s["elevation_m"], s["distance_km"]) == ("RSCQ", name, elev, km)
        assert (s["depth_cm"], s["change_24h_cm"]) == (depth, ch24), (resort, sid)
        assert s["observed_utc"] == "2026-12-11T18:00:00Z" and s["observed_date"] == "2026-12-11"
        # The file holds 25 hours: longer changes cannot be found, and nothing is labelled new snow.
        assert s["change_48h_cm"] is None and s["change_72h_cm"] is None
        assert s["new_24h_cm"] is None and s["swe_mm"] is None
    assert [s["id"] for s in res["by_name"]["Le Massif"]["stations"]] == ["70469C1", "7046004"]   # config order


def test_rscq_values_match_the_recorded_file(run_provider):
    """Depth is the NESOL cell of the newest row and the time is that row's clock time plus five hours."""
    res = run_provider("rscq_batch", QC, rscq_rules(), run_utc=RUN)
    rows = rscq_rows()
    for resort in QC:
        for s in res["by_name"][resort]["stations"]:
            mine = [x for x in rows if x["NO_STATION"] == s["id"]]
            newest = max(mine, key=lambda x: x["DATE_RECUEILLIE"])
            assert newest["DATE_RECUEILLIE"] == "2026-12-11T13:00:00" and newest["NESOL_CS"] == "1"
            assert s["depth_cm"] == round(float(newest["NESOL"]), 1)
            local = datetime.fromisoformat(newest["DATE_RECUEILLIE"])
            assert s["observed_utc"] == (local + timedelta(hours=5)).strftime("%Y-%m-%dT%H:%M:%SZ")
            day_before = next(x for x in mine if x["DATE_RECUEILLIE"] == "2026-12-10T13:00:00")
            assert s["change_24h_cm"] == round(float(newest["NESOL"]) - float(day_before["NESOL"]), 1)
            assert (s["lat"], s["lon"]) == (round(float(newest["LATITUDE"]), 5), round(float(newest["LONGITUDE"]), 5))


def test_rscq_time_zone_is_eastern_standard_all_year(f):
    assert f.RSCQ_TZ.utcoffset(None) == timedelta(hours=-5)


def test_rscq_reading_from_the_future_is_not_used(run_provider):
    """If the file's clock ran ahead of UTC-5, its newest rows would land after the run: they are dropped."""
    res = run_provider("rscq_batch", ["Mont Sutton"], rscq_rules(), run_utc=RUN - timedelta(hours=3))
    s = _station(res, "Mont Sutton", "7028292")
    assert s["observed_utc"] == "2026-12-11T16:00:00Z"       # 11:00 in the file; 12:00 and 13:00 are after the run
    assert s["depth_cm"] == 0.0
    assert len(res["warnings"]) == 1 and "timed after the run started" in res["warnings"][0]


def test_rscq_stale_reading_stays_in_the_row_but_is_not_used(f, resorts_by_name, run_provider):
    late = RUN + timedelta(hours=6)                           # 00:48 UTC, reading from 18:00 UTC
    res = run_provider("rscq_batch", ["Mont Miller"], rscq_rules(), run_utc=late)
    s = _station(res, "Mont Miller", "7055382")
    assert (s["depth_cm"], s["observed_utc"]) == (19.1, "2026-12-11T18:00:00Z")
    r = _freshness(f, resorts_by_name, res, "Mont Miller", late)
    assert r["stations"][0]["_fresh"] is False
    assert r["notes"] == ["RSCQ Murdochville reading is 7 hours old, not used"]
    assert f.choose_depth(r)["value_cm"] is None and f.recent_measured(r) is None
    fresh = _freshness(f, resorts_by_name, res, "Mont Miller", RUN)
    d = f.choose_depth(fresh)
    assert (d["value_cm"], d["kind"], d["provider"]) == (19.1, "measured", "RSCQ")
    assert d["source_label"] == "RSCQ Murdochville station, 495 m, 5.5 km away"
    assert f.recent_measured(fresh)["kind"] == "depth_change"


@pytest.mark.parametrize("bad", ["-1.0", "600.0", "abc"])
def test_rscq_out_of_range_reading_is_never_used(run_provider, bad):
    """A newest value outside 0 to 600 cm is skipped (never clamped); the hour before stands, with its own time."""
    def newest_bad(row):
        if row["NO_STATION"] == "7055382" and row["DATE_RECUEILLIE"] == "2026-12-11T13:00:00":
            row["NESOL"] = bad
    res = run_provider("rscq_batch", ["Mont Miller"], rscq_rules(rscq_edit(newest_bad)), run_utc=RUN)
    s = _station(res, "Mont Miller", "7055382")
    before = next(x for x in rscq_rows() if x["NO_STATION"] == "7055382"
                  and x["DATE_RECUEILLIE"] == "2026-12-11T12:00:00")
    assert s["observed_utc"] == "2026-12-11T17:00:00Z"
    assert s["depth_cm"] == round(float(before["NESOL"]), 1)

    def all_bad(row):
        if row["NO_STATION"] == "7055382":
            row["NESOL"] = bad
    res = run_provider("rscq_batch", ["Mont Miller"], rscq_rules(rscq_edit(all_bad)), run_utc=RUN)
    s = _station(res, "Mont Miller", "7055382")
    assert s["depth_cm"] is None and s["observed_utc"] is None and s["change_24h_cm"] is None
    assert "RSCQ Murdochville reported no usable snow depth in the last 24 hours" in res["by_name"]["Mont Miller"]["notes"]
    assert res["status"] == {"RSCQ": "ok"}


def test_rscq_reading_without_the_good_quality_code_is_not_used(run_provider):
    def flag(row):
        if row["NO_STATION"] == "7055382" and row["DATE_RECUEILLIE"] == "2026-12-11T13:00:00":
            row["NESOL_CS"] = "5"
    res = run_provider("rscq_batch", ["Mont Miller"], rscq_rules(rscq_edit(flag)), run_utc=RUN)
    assert _station(res, "Mont Miller", "7055382")["observed_utc"] == "2026-12-11T17:00:00Z"


def test_rscq_station_missing_from_the_file_is_removed(run_provider):
    body = b"\r\n".join(ln for ln in RSCQ_CSV.split(b"\r\n") if not ln.startswith(b'"7055382"'))
    res = run_provider("rscq_batch", ["Mont Miller", "Mont Sutton"], rscq_rules(body), run_utc=RUN)
    assert res["by_name"]["Mont Miller"]["stations"] == []
    assert "RSCQ station 7055382 (Murdochville) not in the Quebec file, removed" in res["by_name"]["Mont Miller"]["notes"]
    assert _station(res, "Mont Sutton", "7028292")["depth_cm"] == 0.0
    assert res["status"] == {"RSCQ": "ok"}


def test_rscq_outage_marks_the_provider_failed(run_provider):
    res = run_provider("rscq_batch", ["Le Massif"], [{"host": RSCQ_HOST, "mode": "status", "code": 404}], run_utc=RUN)
    lm = res["by_name"]["Le Massif"]
    assert lm["stations"] == []
    assert res["status"] == {"RSCQ": "failed"}
    assert res["warnings"] == ["Quebec RSCQ request failed; no Quebec station data this run"]
    assert lm["notes"] == ["RSCQ 70469C1 not available this run (request failed)",
                           "RSCQ 7046004 not available this run (request failed)"]
    assert len(res["_proxy_log"]) == 1


@pytest.mark.parametrize("body", [b"", b"<html><body>Service unavailable</body></html>",
                                  RSCQ_CSV.split(b"\r\n")[0].replace(b'"NESOL"', b'"NEIGE_AU_SOL"') + b"\r\n"
                                  + b"\r\n".join(RSCQ_CSV.split(b"\r\n")[1:5])])
def test_rscq_malformed_answer_is_an_outage_not_a_removal(run_provider, body):
    res = run_provider("rscq_batch", ["Mont Sutton"], rscq_rules(body), run_utc=RUN)
    assert res["status"] == {"RSCQ": "failed"}
    notes = res["by_name"]["Mont Sutton"]["notes"]
    assert notes == ["RSCQ 7028292 not available this run (RSCQ answered with empty or malformed data)"]
    assert res["warnings"] == ["Quebec RSCQ answered with empty or malformed data; no Quebec station data this run"]
    assert res["by_name"]["Mont Sutton"]["stations"] == []


# ----------------------------------------------------------------------------- British Columbia (BCRFC)

BC = ["Whistler Blackcomb", "SilverStar", "Cypress Mountain", "Powder King", "Fernie"]


def test_bcrfc_normal_reading(run_provider):
    res = run_provider("bcrfc_batch", BC, bc_rules(), run_utc=RUN)
    assert res["status"] == {"BCRFC": "ok"} and res["warnings"] == []
    assert [e["host"] for e in res["_proxy_log"]] == ["www.env.gov.bc.ca", "openmaps.gov.bc.ca"]   # two requests
    want = {   # resort, station: (name, elevation, km, depth, time, 24/48/72 h change), as the real run published
        ("Whistler Blackcomb", "3A20P"): ("Callaghan Creek", 1017, 10.9, 16.0, "17:00", (0.0, -9.0, -1.0)),
        ("SilverStar", "2F10P"): ("Silver Star Mountain", 1840, 1.3, 68.0, "18:00", (5.0, 5.0, 17.0)),
        ("Cypress Mountain", "3A30P"): ("Mount Strachan", 1215, 1.2, 26.5, "17:00", (-2.0, -19.2, -5.7)),
        ("Cypress Mountain", "3A09P"): ("Palisade Lake", 900, 13.9, 1.7, "17:00", (1.2, -12.0, 0.4)),
        ("Powder King", "4A02P"): ("Pine Pass", 1400, 2.0, 131.0, "17:00", (-5.0, 9.0, 20.0)),
    }
    for (resort, sid), (name, elev, km, depth, hhmm, changes) in want.items():
        s = _station(res, resort, sid)
        assert (s["provider"], s["name"], s["elevation_m"], s["distance_km"]) == ("BCRFC", name, elev, km)
        assert s["depth_cm"] == depth, (resort, sid)
        assert s["observed_utc"] == f"2026-12-11T{hhmm}:00Z" and s["observed_date"] == "2026-12-11"
        assert (s["change_24h_cm"], s["change_48h_cm"], s["change_72h_cm"]) == changes, (resort, sid)
        assert s["new_24h_cm"] is None
    assert [s["id"] for s in res["by_name"]["Fernie"]["stations"]] == ["2C09Q", "2C21P"]
    assert not any("sensor spikes" in n for r in res["resorts"] for n in r["notes"])   # nothing dropped as recorded


def test_bcrfc_values_match_the_recorded_file(run_provider):
    """The file's times are UTC and are published unchanged; an empty newest cell is no reading."""
    res = run_provider("bcrfc_batch", BC, bc_rules(), run_utc=RUN)
    rows = list(csv.reader(io.StringIO(BC_CSV.decode("utf-8"))))
    col = {h.split(" ", 1)[0]: i for i, h in enumerate(rows[0]) if i}
    meta = {x["properties"]["LOCATION_ID"]: x["properties"] for x in json.loads(BC_LIST)["features"]}
    assert rows[-1][0] == "2026-12-11 18:00"
    empties = 0
    for resort in BC:
        for s in res["by_name"][resort]["stations"]:
            i = col[s["id"]]
            cells = {r[0]: r[i] for r in rows[1:]}
            newest = max(t for t, c in cells.items() if c != "")
            empties += cells["2026-12-11 18:00"] == ""
            assert s["observed_utc"] == newest.replace(" ", "T") + ":00Z"
            assert s["depth_cm"] == float(cells[newest])
            t0 = datetime.strptime(newest, "%Y-%m-%d %H:%M")
            for n in (24, 48, 72):
                before = cells[(t0 - timedelta(hours=n)).strftime("%Y-%m-%d %H:%M")]
                assert s[f"change_{n}h_cm"] == round(float(cells[newest]) - float(before), 1)
            m = meta[s["id"]]
            assert (s["name"], s["elevation_m"]) == (m["LOCATION_NAME"], m["ELEVATION"])
            assert (s["lat"], s["lon"]) == (round(m["LATITUDE"], 5), round(m["LONGITUDE"], 5))
    assert empties >= 3     # Callaghan Creek, Mount Strachan, Pine Pass had not posted 18:00 yet


def test_bcrfc_stale_reading_stays_in_the_row_but_is_not_used(f, resorts_by_name, run_provider):
    late = RUN + timedelta(hours=6)                           # 00:48 UTC, reading from 18:00 UTC
    res = run_provider("bcrfc_batch", ["SilverStar"], bc_rules(), run_utc=late)
    s = _station(res, "SilverStar", "2F10P")
    assert (s["depth_cm"], s["observed_utc"]) == (68.0, "2026-12-11T18:00:00Z")
    r = _freshness(f, resorts_by_name, res, "SilverStar", late)
    assert r["stations"][0]["_fresh"] is False
    assert r["notes"] == ["BCRFC Silver Star Mountain reading is 7 hours old, not used"]
    assert f.choose_depth(r)["value_cm"] is None
    fresh = _freshness(f, resorts_by_name, res, "SilverStar", RUN)
    d = f.choose_depth(fresh)
    assert (d["value_cm"], d["provider"]) == (68.0, "BCRFC")
    assert d["source_label"] == "BCRFC Silver Star Mountain station, 1,840 m, 1.3 km away"
    assert d["observed_utc"] == "2026-12-11T18:00:00Z"


def test_bcrfc_reading_older_than_the_window_is_not_used(run_provider):
    """Only the last 80 hours are read; with nothing in them the row has no depth at all."""
    res = run_provider("bcrfc_batch", ["SilverStar"], bc_rules(), run_utc=RUN + timedelta(hours=90))
    s = _station(res, "SilverStar", "2F10P")
    assert s["depth_cm"] is None and s["observed_utc"] is None
    assert "BCRFC Silver Star Mountain reported no usable snow depth in the last 80 hours" in \
        res["by_name"]["SilverStar"]["notes"]


@pytest.mark.parametrize("bad", ["-2.0", "600.0", "NaN"])
def test_bcrfc_out_of_range_reading_is_never_used(run_provider, bad):
    def newest_bad(t, col, rec):
        if t == "2026-12-11 18:00":
            rec[col["2F10P"]] = bad
    res = run_provider("bcrfc_batch", ["SilverStar"], bc_rules(bc_edit(newest_bad)), run_utc=RUN)
    s = _station(res, "SilverStar", "2F10P")
    assert (s["depth_cm"], s["observed_utc"]) == (69.0, "2026-12-11T17:00:00Z")   # the hour before, as recorded

    def all_bad(t, col, rec):
        rec[col["2F10P"]] = bad
    res = run_provider("bcrfc_batch", ["SilverStar"], bc_rules(bc_edit(all_bad)), run_utc=RUN)
    s = _station(res, "SilverStar", "2F10P")
    assert s["depth_cm"] is None and s["change_24h_cm"] is None
    assert res["status"] == {"BCRFC": "ok"}


@pytest.mark.parametrize("bad", ["400.0", "0.0"])
def test_bcrfc_single_spike_is_dropped_not_published(run_provider, bad):
    """The file has no quality flag. Silver Star read 70, 69, 69, 69, 68 cm over the last five
    hours; with only the newest cell changed the fetcher used to publish 400 cm (+337 in 24 h)
    or 0 cm (-63) as a fresh reading. Now the reading is dropped and nothing stands in for it."""
    def newest_bad(t, col, rec):
        if t == "2026-12-11 18:00":
            rec[col["2F10P"]] = bad
    res = run_provider("bcrfc_batch", ["SilverStar", "Powder King"], bc_rules(bc_edit(newest_bad)), run_utc=RUN)
    s = _station(res, "SilverStar", "2F10P")
    assert (s["depth_cm"], s["observed_utc"]) == (69.0, "2026-12-11T17:00:00Z")   # the hour before, as recorded
    assert s["change_24h_cm"] == 6.0                                             # 69 now, 63 a day before
    assert "BCRFC Silver Star Mountain: 1 snow-depth readings dropped as sensor spikes" in \
        res["by_name"]["SilverStar"]["notes"]
    # the other station is untouched
    assert _station(res, "Powder King", "4A02P")["depth_cm"] == 131.0
    assert not any("spikes" in n for n in res["by_name"]["Powder King"]["notes"])


def test_bcrfc_spike_in_the_middle_never_feeds_a_change(run_provider):
    """A bad value 24 hours back used to become the 24-hour change (68 - 300 = -232 cm). It is
    dropped, and the change comes from the real reading an hour either side of it, as for a
    missing hour (63 cm at 17:00 and 19:00 on 10 Dec, as recorded)."""
    def old_bad(t, col, rec):
        if t == "2026-12-10 18:00":
            rec[col["2F10P"]] = "300.0"
    res = run_provider("bcrfc_batch", ["SilverStar"], bc_rules(bc_edit(old_bad)), run_utc=RUN)
    s = _station(res, "SilverStar", "2F10P")
    assert (s["depth_cm"], s["change_24h_cm"], s["change_48h_cm"], s["change_72h_cm"]) == (68.0, 5.0, 5.0, 17.0)
    assert "BCRFC Silver Star Mountain: 1 snow-depth readings dropped as sensor spikes" in \
        res["by_name"]["SilverStar"]["notes"]


def test_bcrfc_real_snowfall_is_not_a_spike(run_provider):
    """A jump that stays is weather, not a spike: the newest three hours 30 cm higher are kept."""
    def storm(t, col, rec):
        if t in ("2026-12-11 16:00", "2026-12-11 17:00", "2026-12-11 18:00"):
            rec[col["2F10P"]] = str(float(rec[col["2F10P"]]) + 30)
    res = run_provider("bcrfc_batch", ["SilverStar"], bc_rules(bc_edit(storm)), run_utc=RUN)
    s = _station(res, "SilverStar", "2F10P")
    assert (s["depth_cm"], s["observed_utc"]) == (98.0, "2026-12-11T18:00:00Z")
    assert not any("spikes" in n for n in res["by_name"]["SilverStar"]["notes"])


def test_station_on_the_mountain_outranks_a_valley_station(f, resorts_by_name, run_provider):
    """Le Massif runs from 36 m to 806 m. The nearest station is on the river shore at 8 m and
    read 0 cm while the one at 464 m read 6.8 cm in the same hour; the mountain one is the depth."""
    res = run_provider("rscq_batch", ["Le Massif"], rscq_rules(), run_utc=RUN)
    assert [(s["id"], s["elevation_m"], s["depth_cm"]) for s in res["by_name"]["Le Massif"]["stations"]] == \
        [("70469C1", 464, 6.8), ("7046004", 8, 0.0)]
    d = f.choose_depth(_freshness(f, resorts_by_name, res, "Le Massif", RUN))
    assert d["value_cm"] == 6.8 and "Saint-Cassien-des-Caps" in d["source_label"] and "464 m" in d["source_label"]
    res = run_provider("bcrfc_batch", ["Fernie"], bc_rules(), run_utc=RUN)
    d = f.choose_depth(_freshness(f, resorts_by_name, res, "Fernie", RUN))
    assert d["source_label"] == "BCRFC Morrissey Ridge station, 1,860 m, 8.3 km away"


def test_bcrfc_change_is_null_when_the_earlier_hour_is_missing(run_provider):
    def blank(t, col, rec):
        if t.startswith("2026-12-10 1"):                 # 10:00 to 19:00 on 10 Dec, around 24 hours before
            rec[col["2F10P"]] = ""
    res = run_provider("bcrfc_batch", ["SilverStar"], bc_rules(bc_edit(blank)), run_utc=RUN)
    s = _station(res, "SilverStar", "2F10P")
    assert s["depth_cm"] == 68.0
    assert s["change_24h_cm"] is None                     # never bridged from a neighbouring hour
    assert (s["change_48h_cm"], s["change_72h_cm"]) == (5.0, 17.0)


def test_bcrfc_station_missing_from_file_or_list_is_removed(run_provider):
    listing = json.loads(BC_LIST)
    listing["features"] = [x for x in listing["features"] if x["properties"]["LOCATION_ID"] != "4A02P"]
    res = run_provider("bcrfc_batch", ["Powder King", "SilverStar"],
                       bc_rules(stations=json.dumps(listing).encode()), run_utc=RUN)
    assert res["by_name"]["Powder King"]["stations"] == []
    assert "BCRFC station 4A02P (Pine Pass) not in the BC station list, removed" in res["by_name"]["Powder King"]["notes"]
    assert _station(res, "SilverStar", "2F10P")["depth_cm"] == 68.0

    rows = list(csv.reader(io.StringIO(BC_CSV.decode("utf-8"))))
    drop = rows[0].index("4A02P Pine Pass")
    out = io.StringIO()
    csv.writer(out, lineterminator="\r\n").writerows([r[:drop] + r[drop + 1:] for r in rows])
    res = run_provider("bcrfc_batch", ["Powder King"], bc_rules(data=out.getvalue().encode()), run_utc=RUN)
    assert "BCRFC station 4A02P (Pine Pass) not in the BC depth file, removed" in res["by_name"]["Powder King"]["notes"]
    assert res["status"] == {"BCRFC": "ok"}


def test_bcrfc_station_outside_the_rules_is_removed(run_provider):
    listing = json.loads(BC_LIST)
    for x in listing["features"]:
        if x["properties"]["LOCATION_ID"] == "2F10P":
            x["properties"]["ELEVATION"] = 2300            # SilverStar tops out at 1,915 m
    res = run_provider("bcrfc_batch", ["SilverStar"], bc_rules(stations=json.dumps(listing).encode()), run_utc=RUN)
    assert res["by_name"]["SilverStar"]["stations"] == []
    assert ("BCRFC 2F10P (Silver Star Mountain) at 2,300 m is 385 m above the 1,915 m summit (limit 300 m), removed"
            in res["by_name"]["SilverStar"]["notes"])


@pytest.mark.parametrize("down", ["data", "list"])
def test_bcrfc_outage_marks_the_provider_failed(run_provider, down):
    rules = bc_rules()
    rules[0 if down == "data" else 1] = {"host": BC_DATA_HOST if down == "data" else BC_LIST_HOST,
                                         "mode": "status", "code": 404}
    res = run_provider("bcrfc_batch", ["Cypress Mountain"], rules, run_utc=RUN)
    cy = res["by_name"]["Cypress Mountain"]
    assert cy["stations"] == []
    assert res["status"] == {"BCRFC": "failed"}
    assert res["warnings"] == ["BC snow station request failed; no BC station data this run"]
    assert cy["notes"] == ["BCRFC 3A30P not available this run (request failed)",
                           "BCRFC 3A09P not available this run (request failed)"]
    assert len(res["_proxy_log"]) == (1 if down == "data" else 2)   # the list is not asked for without the data


@pytest.mark.parametrize("data,stations", [
    (b"", BC_LIST),
    (b"<html><body>Maintenance</body></html>", BC_LIST),
    (BC_CSV.split(b"\r\n")[0] + b"\r\n", BC_LIST),             # header only
    (BC_CSV, b"{}"),
    (BC_CSV, b'{"type":"FeatureCollection","features":[]}'),
    (BC_CSV, b"[]"),
])
def test_bcrfc_malformed_answer_is_an_outage_not_a_removal(run_provider, data, stations):
    res = run_provider("bcrfc_batch", ["SilverStar"], bc_rules(data, stations), run_utc=RUN)
    assert res["status"] == {"BCRFC": "failed"}
    assert res["by_name"]["SilverStar"]["notes"] == [
        "BCRFC 2F10P not available this run (BCRFC answered with empty or malformed data)"]
    assert res["warnings"] == ["BC snow stations answered with empty or malformed data; no BC station data this run"]
    assert res["by_name"]["SilverStar"]["stations"] == []
