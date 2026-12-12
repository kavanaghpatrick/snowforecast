"""The old request shape (what the fetcher asked Open-Meteo until 12 Dec 2026) against the
trimmed one it asks now: fetch both for a resort, and compare them value by value.

Used by test_request_trim.py, live (real requests through the fetcher's own _om_request)
and offline (the same comparisons over the answers a live run recorded). No mocks.

A resort's record:
  {"name", "run_utc", "new_has_current",
   "old":         {label: answer}   old shape, with the current block or without it, as the new requests have it
   "new":         {label: answer}   the fetcher's own requests, stored by om_store
   "old_again":   {label: answer}   the old shape once more, after the new one
   "old_current": {label: answer}   the old hourly request WITH current (only when the new one has none)
   "costs":       [{"kind", "url", "points", "charged", "planned"}]   the new requests}
"""

from __future__ import annotations

import copy
from datetime import date, datetime, timedelta, timezone

OLD_DAILY_VARS = ("snowfall_sum,rain_sum,precipitation_sum,precipitation_hours,precipitation_probability_max,"
                  "temperature_2m_max,temperature_2m_min,wind_speed_10m_max,wind_gusts_10m_max,"
                  "wind_direction_10m_dominant,weather_code,sunrise,sunset,sunshine_duration,uv_index_max")
OLD_HOURLY_VARS = ("snowfall,rain,precipitation,temperature_2m,apparent_temperature,cloud_cover,"
                   "cloud_cover_low,cloud_cover_mid,visibility,"
                   "wind_speed_10m,wind_gusts_10m,freezing_level_height,snowfall_height,precipitation_probability,"
                   "wind_speed_700hPa,weather_code,is_day")
OLD_CURRENT_VARS = ("temperature_2m,apparent_temperature,snowfall,weather_code,wind_speed_10m,wind_gusts_10m,"
                    "freezing_level_height,is_day")
PLEV_VARS = "temperature_850hPa,temperature_700hPa,temperature_600hPa,temperature_500hPa"

# Day-point fields the fetcher writes null since the trim (the design's list), and the two
# it now asks at the top point only.
NULL_DAY_FIELDS = ("precip_hours", "precip_prob_pct", "temp_min_c", "wind_max_kmh", "wind_dir_deg", "uv_max")
TOP_ONLY_DAY_FIELDS = ("weather_code", "sunshine_s")


def new_has_current(f):
    return "current=" in f._om_url("hourly_core", [1.0], [2.0], [300])


def _q(f, r, pts):
    lat, lon = f"{r['lat']:.4f}", f"{r['lon']:.4f}"
    return (f"{f.OM_URL}?latitude={','.join(lat for _ in pts)}&longitude={','.join(lon for _ in pts)}"
            f"&elevation={','.join(str(int(e)) for _, e in pts)}")


def old_urls(f, r, with_current):
    """[(slot prefix, points, url)] of the three requests a resort got before the trim."""
    pts, top = f._om_points(r), f._om_top_point(r)
    cur = f"&current={OLD_CURRENT_VARS}" if with_current else ""
    tail = f"&timezone=auto{f.OM_UNITS}"
    return [("daily", pts, f"{_q(f, r, pts)}&daily={OLD_DAILY_VARS}&forecast_days=16&past_days=3{tail}"),
            ("hourly", pts, f"{_q(f, r, pts)}&hourly={OLD_HOURLY_VARS}{cur}&forecast_days=7&past_days=3{tail}"),
            ("plev", top, f"{_q(f, r, top)}&hourly={PLEV_VARS}&forecast_days=7&past_days=3{tail}")]


def fetch_old(f, r, with_current, only=None):
    labels = {}
    for prefix, pts, url in old_urls(f, r, with_current):
        if only and prefix not in only:
            continue
        body = f._om_request(url, len(pts), attempts=3)
        assert body is not None, f"{r['name']}: old {prefix} request failed"
        for (lab, _), resp in zip(pts, body):
            labels[f"{prefix}_{lab}"] = resp
    return labels


def fetch_new(f, r):
    """The fetcher's own forecast requests for one resort. Returns (labels, costs)."""
    labels, costs = {}, []
    for kind, point_fn in f.OM_FORECAST_CALLS:
        pts = point_fn(r)
        if not pts:
            continue
        url = f._om_url(kind, [r["lat"]] * len(pts), [r["lon"]] * len(pts), [e for _, e in pts])
        body = f._om_request(url, len(pts), attempts=3)
        assert body is not None, f"{r['name']}: {kind} request failed"
        costs.append({"kind": kind, "url": url, "points": len(pts), "charged": f.OM_COUNTER.last_cost,
                      "planned": f.om_url_weight(url)})
        for (lab, _), resp in zip(pts, body):
            f.om_store(labels, kind, lab, resp)
    return labels, costs


def fetch_record(f, r):
    """Old shape, new shape, (the old hourly with current,) old shape again: back to back."""
    cur = new_has_current(f)
    rec = {"name": r["name"], "run_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "new_has_current": cur}
    rec["old"] = fetch_old(f, r, cur)
    rec["new"], rec["costs"] = fetch_new(f, r)
    if not cur:
        rec["old_current"] = fetch_old(f, r, True, only=("hourly",))
    # (without current the daily request is the one already compared with current: not repeated)
    rec["old_again"] = fetch_old(f, r, cur, only=None if cur else ("hourly", "plev"))
    return rec


def _blocks(labels, with_current_block=False):
    keys = ("hourly", "daily") + (("current",) if with_current_block else ())
    return {lab: {k: resp.get(k) for k in keys} for lab, resp in labels.items()}


def model_changed(rec):
    """True when the old shape answered differently before and after the new one: a model
    update (or, with current, a new 15-minute step) fell inside the test, so nothing can
    be concluded from it."""
    again = _blocks(rec["old_again"], rec["new_has_current"])
    return {k: v for k, v in _blocks(rec["old"], rec["new_has_current"]).items() if k in again} != again


def raw_differences(rec):
    """Every value of the new answers against the same variable, point and time in the old
    ones. Returns a list of texts; empty when all are identical."""
    out = []
    old, new = rec["old"], rec["new"]
    for lab, resp in sorted(new.items()):
        if lab == "plev_summit":
            src, names = old.get("plev_summit"), PLEV_VARS.split(",")
            block = "hourly"
        else:
            src, block = old.get(lab), lab.split("_")[0]
            names = [k for k in resp[block] if k != "time"]
            if lab.startswith("hourly_"):
                names = [k for k in names if k not in PLEV_VARS.split(",")]
        if src is None:
            out.append(f"{lab}: no old answer")
            continue
        for meta in ("latitude", "longitude", "elevation", "utc_offset_seconds", "timezone"):
            if resp.get(meta) != src.get(meta):
                out.append(f"{lab}: {meta} {src.get(meta)!r} -> {resp.get(meta)!r}")
        a, b = src[block], resp[block]
        n = len(b["time"])
        if a["time"][:n] != b["time"]:
            out.append(f"{lab}: time axis differs ({a['time'][0]}..{a['time'][-1]} against "
                       f"{b['time'][0]}..{b['time'][-1]})")
            continue
        for k in names:
            if k not in a:
                out.append(f"{lab}: {k} was not in the old answer")
                continue
            bad = [(t, x, y) for t, x, y in zip(b["time"], a[k][:n], b[k]) if x != y]
            if bad:
                t, x, y = bad[0]
                out.append(f"{lab}: {k} differs at {len(bad)} of {n} times, first {t}: {x!r} -> {y!r}")
        if rec["new_has_current"] and lab.startswith("hourly_") and resp.get("current") != src.get("current"):
            out.append(f"{lab}: current block {src.get('current')!r} -> {resp.get('current')!r}")
    return out


def build(f, r, labels, run_utc):
    """The resort block the fetcher writes from these answers (no model comparison)."""
    return f.assemble_resort(copy.deepcopy(r), {r["id"]: labels}, run_utc, False, f.models_for)


def diff_paths(a, b, path="$"):
    """Paths at which two JSON-like values differ, with both values."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append((f"{path}.{k}", a.get(k, "<absent>"), b.get(k, "<absent>")))
            else:
                out += diff_paths(a[k], b[k], f"{path}.{k}")
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out += diff_paths(x, y, f"{path}[{i}]")
        return out
    return [] if a == b and type(a) is type(b) else [(path, a, b)]


def built_differences(f, r, rec, old_key="old"):
    """(unexpected, expected) differences between the block built from the old answers and
    the one built from the new. Expected: weather_code and sunshine_s at the base and mid
    of a resort with a separate top point, which are no longer asked there."""
    run_utc = datetime.fromisoformat(rec["run_utc"].replace("Z", "+00:00"))
    old_labels = dict(rec["old"])
    if old_key == "old_current":
        old_labels.update(rec["old_current"])
    a, b = build(f, r, old_labels, run_utc), build(f, r, rec["new"], run_utc)
    unexpected, expected = [], []
    for p, x, y in diff_paths(a, b):
        (expected if _top_only(r, p, y) else unexpected).append((p, x, y))
    return unexpected, expected, a, b


def _top_only(r, path, new_value):
    parts = path.split(".")
    return (not r.get("single_point") and len(parts) == 4 and parts[1].startswith("days[")
            and parts[2] in ("base", "mid") and parts[3] in TOP_ONLY_DAY_FIELDS and new_value is None)


def _readable(path, block):
    """$.days[3].derived.x -> day 0 (2026-12-11) derived.x, from the block's own day index."""
    parts = path.split(".")
    if len(parts) > 1 and parts[1].startswith("days["):
        d = block["days"][int(parts[1][5:-1])]
        return f"day {d['index']:+d} ({d['date']}) " + ".".join(parts[2:])
    return ".".join(parts[1:])


def current_block_changes(f, r, rec):
    """Every value of the built resort block that changes because the requests no longer
    carry the current block: the block built from the old hourly answers WITH current (what
    the site showed) against the one built from the new answers, both by today's code, so
    the fields the trim nulled are null on both sides and do not appear. Returns
    [(readable path, old value, new value)]."""
    run_utc = datetime.fromisoformat(rec["run_utc"].replace("Z", "+00:00"))
    old = build(f, r, {**rec["old"], **rec["old_current"]}, run_utc)
    new = build(f, r, rec["new"], run_utc)
    return [(_readable(p, new), x, y) for p, x, y in diff_paths(old, new) if not _top_only(r, p, y)]


def hour_sums_with_and_without_current(rec):
    """[(band, date, hours' snowfall with current, without, daily row)] for every date both
    hourly answers cover in full, from the answers themselves."""
    out = []
    for lab in sorted(rec["old_current"]):
        band = lab.split("_")[1]
        a, b = rec["old_current"][lab]["hourly"], rec["new"][lab]["hourly"]
        assert a["time"] == b["time"], lab
        daily = rec["new"][f"daily_{band}"]["daily"]
        row = dict(zip(daily["time"], daily["snowfall_sum"]))
        for ds in sorted({t[:10] for t in a["time"]}):
            with_cur = [v for t, v in zip(a["time"], a["snowfall"]) if t[:10] == ds]
            without = [v for t, v in zip(b["time"], b["snowfall"]) if t[:10] == ds]
            if len(with_cur) == 24 and None not in with_cur and None not in without:
                out.append((band, ds, sum(with_cur), sum(without), row.get(ds)))
    return out


# What a block built by the fetcher as it was before the trim (same requests as ever, 15
# daily and 17 hourly variables, a separate pressure-level request) may differ in from one
# built now: only the fields the trim declared null.
def pretrim_differences(r, old_block, new_block):
    """(unexpected, declared) differences between a block the pre-trim fetcher built from
    the old answers and the block today's fetcher builds from the new ones."""
    unexpected, declared = [], []
    for p, x, y in diff_paths(old_block, new_block):
        parts = p.split(".")
        ok = y is None and (
            (len(parts) == 4 and parts[1].startswith("days[") and parts[2] in ("base", "mid", "summit")
             and parts[3] in NULL_DAY_FIELDS)
            or _top_only(r, p, y)
            or (len(parts) == 4 and parts[1].startswith("days[") and parts[2:] == ["derived", "wind_chill_min_c"])
            or p in ("$.next_72h.precip_prob_max_pct", "$.flags.storm_incoming", "$.flags.storm_reasons"))
        (declared if ok else unexpected).append((p, x, y))
    return unexpected, declared


def nulled_field_problems(block, single):
    """The fields the trim stopped fetching must be null (keys present) in a built block."""
    bad = []
    for d in block["days"]:
        for e in ("base", "mid", "summit"):
            dp = d[e]
            if dp is None:
                continue
            bad += [f"day {d['index']} {e}.{k}={dp[k]!r}" for k in NULL_DAY_FIELDS if dp[k] is not None]
            if not single and e in ("base", "mid"):
                bad += [f"day {d['index']} {e}.{k}={dp[k]!r}" for k in TOP_ONLY_DAY_FIELDS if dp[k] is not None]
        if d["derived"]["wind_chill_min_c"] is not None:
            bad.append(f"day {d['index']} wind_chill_min_c")
    if block["next_72h"]["precip_prob_max_pct"] is not None:
        bad.append("next_72h.precip_prob_max_pct")
    for k in ("storm_incoming", "storm_reasons"):
        if block["flags"][k] is not None:
            bad.append(f"flags.{k}")
    return bad


def rows_against_hours(labels, run_utc):
    """[(band, day index, daily snowfall_sum, sum of that date's hourly snowfall)] for days
    0-6 of every band, from the answers themselves."""
    out = []
    for lab in sorted(k for k in labels if k.startswith("daily_")):
        band = lab.split("_")[1]
        d, h = labels[lab]["daily"], labels[f"hourly_{band}"]["hourly"]
        today = (run_utc + timedelta(seconds=labels[lab]["utc_offset_seconds"])).date()
        for i, ds in enumerate(d["time"]):
            idx = (date.fromisoformat(ds) - today).days
            if not 0 <= idx <= 6:
                continue
            hrs = [v for t, v in zip(h["time"], h["snowfall"]) if t[:10] == ds]
            assert hrs and all(v is not None for v in hrs), (lab, ds, len(hrs))
            out.append((band, idx, d["snowfall_sum"][i], sum(hrs)))
    return out
