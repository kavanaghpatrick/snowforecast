//! sf: fast diagnostics for the snowforecast project.
//!
//!   sf check <resort>...        what the file holds for a resort, against the live forecast source
//!   sf sweep [--since <rev>]    every resort: odd ones out, grouped; new vs old with --since
//!   sf status                   file age here and on GitHub, commits, workflow runs, job queue
//!   sf test [pytest args...]    run tests through `heavy`, then group the failures
//!   sf fails <log>              group the failures of a saved pytest log
//!   sf probe <lat> <lon> [base_m top_m]   look at a new location before adding it
//!   sf roster                   count, forecast points and run cost from the fetcher code as it stands
//!   sf plan <name> <lat> <lon> <base> <top> --country C --region R   every edit and check for adding a resort
//!
//! Read-only: it never writes the data file. Requests carry a generic User-Agent.

use serde_json::Value;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::process::Command;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const DATA: &str = "data/forecasts_v2.json";
const RAW: &str = "https://raw.githubusercontent.com/kavanaghpatrick/snowforecast/main/data/forecasts_v2.json";
const OM: &str = "https://api.open-meteo.com/v1";
const UA: &str = "sf-diagnostics/0.1";
const BANDS: [&str; 3] = ["base", "mid", "summit"];
const SMALL_HILL_VERTICAL_M: f64 = 300.0;

type Res<T> = Result<T, String>;

// ---------------------------------------------------------------- helpers

fn get(url: &str, range: Option<&str>) -> Res<String> {
    let mut rq = ureq::get(url).timeout(Duration::from_secs(25)).set("User-Agent", UA);
    if let Some(r) = range {
        rq = rq.set("Range", r);
    }
    match rq.call() {
        Ok(r) => r.into_string().map_err(|e| e.to_string()),
        Err(ureq::Error::Status(c, r)) => Err(format!("HTTP {c}: {}", r.into_string().unwrap_or_default().chars().take(160).collect::<String>())),
        Err(e) => Err(e.to_string()),
    }
}

fn get_json(url: &str) -> Res<Value> {
    serde_json::from_str(&get(url, None)?).map_err(|e| format!("bad JSON: {e}"))
}

fn run(cmd: &str, args: &[&str]) -> Res<String> {
    let o = Command::new(cmd).args(args).output().map_err(|e| format!("{cmd}: {e}"))?;
    if o.status.success() {
        Ok(String::from_utf8_lossy(&o.stdout).trim().to_string())
    } else {
        Err(String::from_utf8_lossy(&o.stderr).trim().chars().take(200).collect())
    }
}

fn repo_root() -> String {
    run("git", &["rev-parse", "--show-toplevel"]).unwrap_or_else(|_| ".".into())
}

fn load(path: &str) -> Res<Value> {
    let s = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    serde_json::from_str(&s).map_err(|e| format!("{path}: {e}"))
}

fn resorts(d: &Value) -> &[Value] {
    d["resorts"].as_array().map(|v| v.as_slice()).unwrap_or(&[])
}

fn s<'a>(v: &'a Value, k: &str) -> &'a str {
    v[k].as_str().unwrap_or("")
}

fn num(v: &Value) -> Option<f64> {
    v.as_f64()
}

fn cell(x: Option<f64>) -> String {
    x.map(|v| format!("{v:.1}")).unwrap_or_else(|| "-".into())
}

fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    era * 146097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719468
}

/// Epoch seconds of "YYYY-MM-DDTHH:MM:SSZ" (also accepts a bare date).
fn epoch(t: &str) -> Option<i64> {
    let p = |a: usize, b: usize| t.get(a..b)?.parse::<i64>().ok();
    let day = days_from_civil(p(0, 4)?, p(5, 7)?, p(8, 10)?);
    let secs = match (p(11, 13), p(14, 16), p(17, 19)) {
        (Some(h), Some(m), Some(s)) => h * 3600 + m * 60 + s,
        _ => 0,
    };
    Some(day * 86400 + secs)
}

fn now() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0)
}

fn age(t: &str) -> String {
    match epoch(t) {
        Some(e) => {
            let h = (now() - e) as f64 / 3600.0;
            if h < 48.0 { format!("{h:.1} h ago") } else { format!("{:.1} days ago", h / 24.0) }
        }
        None => "age unknown".into(),
    }
}

/// The "updated" stamp of the file on GitHub, from its first bytes only.
fn remote_updated() -> Res<String> {
    let head = get(RAW, Some("bytes=0-399"))?;
    let i = head.find("\"updated\":\"").ok_or("no updated stamp in the first bytes")? + 11;
    Ok(head[i..].chars().take_while(|c| *c != '"').collect())
}

fn is_single(r: &Value) -> bool {
    r["single_point"].as_bool() == Some(true)
}

fn find<'a>(rs: &'a [Value], q: &str) -> Vec<&'a Value> {
    let ql = q.to_lowercase();
    let exact: Vec<&Value> = rs.iter().filter(|r| s(r, "id") == ql || s(r, "name").to_lowercase() == ql).collect();
    if !exact.is_empty() {
        return exact;
    }
    rs.iter().filter(|r| s(r, "name").to_lowercase().contains(&ql) || s(r, "id").contains(&ql)).collect()
}

/// date -> [base, mid, summit] snowfall for every day in the file with index >= 0.
fn file_days(r: &Value) -> Vec<(String, i64, [Option<f64>; 3])> {
    r["days"].as_array().map(|ds| {
        ds.iter().filter_map(|d| {
            let i = d["index"].as_i64()?;
            (i >= 0).then(|| (s(d, "date").to_string(), i, BANDS.map(|b| num(&d[b]["snowfall_cm"]))))
        }).collect()
    }).unwrap_or_default()
}

fn week_total(r: &Value, band: usize) -> Option<f64> {
    let v: Vec<Option<f64>> = file_days(r).into_iter().filter(|d| d.1 <= 6).map(|d| d.2[band]).collect();
    if v.len() < 7 || v.iter().any(|x| x.is_none()) { None } else { Some(v.iter().map(|x| x.unwrap()).sum()) }
}

fn haversine(a: (f64, f64), b: (f64, f64)) -> f64 {
    let (p1, p2) = (a.0.to_radians(), b.0.to_radians());
    let (dp, dl) = (p2 - p1, (b.1 - a.1).to_radians());
    let h = (dp / 2.0).sin().powi(2) + p1.cos() * p2.cos() * (dl / 2.0).sin().powi(2);
    6371.0 * 2.0 * h.sqrt().asin()
}

// ---------------------------------------------------------------- check

struct Live {
    dates: Vec<String>,
    snow: Vec<Vec<Option<f64>>>, // per band
    precip: Vec<Vec<Option<f64>>>,
}

fn heights(r: &Value) -> Vec<(usize, f64)> {
    let keys = ["elevation_m", "mid_elevation_m", "summit_elevation_m"];
    if is_single(r) {
        return num(&r[keys[0]]).map(|e| vec![(0, e)]).unwrap_or_default();
    }
    keys.iter().enumerate().filter_map(|(i, k)| num(&r[*k]).map(|e| (i, e))).collect()
}

fn live_forecast(r: &Value) -> Res<Live> {
    let hs = heights(r);
    let (lat, lon) = (num(&r["lat"]).ok_or("no lat")?, num(&r["lon"]).ok_or("no lon")?);
    let rep = |x: f64| vec![format!("{x:.4}"); hs.len()].join(",");
    let url = format!(
        "{OM}/forecast?latitude={}&longitude={}&elevation={}&daily=snowfall_sum,precipitation_sum&forecast_days=16&timezone=auto&precipitation_unit=mm",
        rep(lat), rep(lon), hs.iter().map(|h| format!("{}", h.1 as i64)).collect::<Vec<_>>().join(","));
    let v = get_json(&url)?;
    let locs: Vec<Value> = match v { Value::Array(a) => a, o => vec![o] };
    let col = |l: &Value, k: &str| -> Vec<Option<f64>> { l["daily"][k].as_array().map(|a| a.iter().map(num).collect()).unwrap_or_default() };
    let dates = locs.first().and_then(|l| l["daily"]["time"].as_array()).ok_or("no daily block in the answer")?
        .iter().map(|d| d.as_str().unwrap_or("").to_string()).collect();
    let mut live = Live { dates, snow: vec![vec![]; 3], precip: vec![vec![]; 3] };
    for (l, (band, _)) in locs.iter().zip(hs.iter()) {
        live.snow[*band] = col(l, "snowfall_sum");
        live.precip[*band] = col(l, "precipitation_sum");
    }
    Ok(live)
}

/// US Weather Service gridded forecast at the point: (snow cm, precipitation mm, valid-from).
fn nws(r: &Value) -> Res<(f64, f64, usize)> {
    let p = get_json(&format!("https://api.weather.gov/points/{:.4},{:.4}", num(&r["lat"]).unwrap_or(0.0), num(&r["lon"]).unwrap_or(0.0)))?;
    let grid = p["properties"]["forecastGridData"].as_str().ok_or("no grid for this point")?;
    let g = get_json(grid)?;
    let sum = |k: &str| -> (f64, usize) {
        let vals = g["properties"][k]["values"].as_array().cloned().unwrap_or_default();
        (vals.iter().filter_map(|x| num(&x["value"])).sum(), vals.len())
    };
    let (snow_mm, n) = sum("snowfallAmount");
    Ok((snow_mm / 10.0, sum("quantitativePrecipitation").0, n))
}

fn check(d: &Value, q: &str, offline: bool) {
    let rs = resorts(d);
    let hits = find(rs, q);
    if hits.is_empty() {
        println!("{q}: NOT IN THE FILE ({} resorts). Not in the roster, or dropped by the fetcher.", rs.len());
        return;
    }
    if hits.len() > 1 {
        println!("{q}: {} matches: {}", hits.len(), hits.iter().take(12).map(|r| s(r, "name")).collect::<Vec<_>>().join(", "));
        return;
    }
    let r = hits[0];
    let (live, us, remote) = if offline {
        (Err("offline".to_string()), None, Err("offline".to_string()))
    } else {
        std::thread::scope(|sc| {
            let a = sc.spawn(|| live_forecast(r));
            let b = sc.spawn(|| (s(r, "country") == "USA").then(|| nws(r)));
            let c = sc.spawn(remote_updated);
            (a.join().unwrap(), b.join().unwrap(), c.join().unwrap())
        })
    };

    let upd = s(d, "updated");
    println!("{}  ({}, {})  id {}", s(r, "name"), s(r, "region"), s(r, "country"), s(r, "id"));
    println!("  heights   base {} m, mid {} m, summit {} m{}", r["elevation_m"], r["mid_elevation_m"], r["summit_elevation_m"],
        if is_single(r) { "   [small hill: one forecast at base height]" } else { "" });
    println!("  file      updated {upd} ({}){}", age(upd), match &remote {
        Ok(t) if t == upd => ", same as GitHub".to_string(),
        Ok(t) => format!("; GitHub has {t} ({})", age(t)),
        Err(e) => format!("; GitHub not checked ({e})"),
    });
    let q = &r["quality"];
    println!("  quality   forecast_ok {}, summit_forecast_ok {}, depth_ok {}", q["forecast_ok"], q["summit_forecast_ok"], q["depth_ok"]);
    println!("  depth     {} cm  {}  (observed {})", cell(num(&r["base_depth_cm"])), s(r, "base_depth_source"), s(&r["depth"], "observed_utc"));

    let fd = file_days(r);
    let lmap: HashMap<&str, usize> = live.as_ref().map(|l| l.dates.iter().enumerate().map(|(i, d)| (d.as_str(), i)).collect()).unwrap_or_default();
    println!("\n  snowfall cm          file: base   mid  summit     live: base   mid  summit");
    let (mut mism, mut compared) = (0, 0);
    for (date, idx, f) in &fd {
        let li = lmap.get(date.as_str());
        let lv: [Option<f64>; 3] = [0, 1, 2].map(|b| li.and_then(|i| live.as_ref().ok().and_then(|l| l.snow[b].get(*i).copied().flatten())));
        let mut flag = "";
        if li.is_some() && *idx <= 6 {
            for b in 0..3 {
                if let (Some(x), Some(y)) = (f[b], lv[b]) {
                    compared += 1;
                    if (x - y).abs() > 2.0_f64.max(0.5 * x.max(y)) { mism += 1; flag = "  <- differs"; }
                }
            }
        }
        println!("  {date} {:>4}       {:>6} {:>5} {:>6}           {:>6} {:>5} {:>6}{flag}{}",
            if *idx == 0 { "d0".to_string() } else { format!("+{idx}") }, cell(f[0]), cell(f[1]), cell(f[2]), cell(lv[0]), cell(lv[1]), cell(lv[2]),
            if *idx == 6 { "\n  ---- days 8 to 15 ----" } else { "" });
    }
    let wk = [0, 1, 2].map(|b| week_total(r, b));
    println!("  7-day total (file)    {:>6} {:>5} {:>6}", cell(wk[0]), cell(wk[1]), cell(wk[2]));

    // Neighbours: the same region, or the country when the region is empty.
    let key = if s(r, "region").is_empty() { "country" } else { "region" };
    let peers: Vec<&Value> = rs.iter().filter(|x| x[key] == r[key] && x["country"] == r["country"]).collect();
    let zero = peers.iter().filter(|x| num(&x["seven_day_total_cm"]) == Some(0.0)).count();
    let top = peers.iter().filter_map(|x| num(&x["seven_day_total_cm"]).map(|v| (v, s(x, "name")))).fold((0.0, ""), |a, b| if b.0 > a.0 { b } else { a });
    println!("\n  neighbours  {} resorts in {}: {zero} with 0 cm this week; most is {:.1} cm ({})", peers.len(), s(r, key), top.0, top.1);
    if let Some(n) = us {
        match n {
            Ok((cm, mm, k)) => println!("  US Weather Service, next 7 days at this point: {cm:.1} cm snow, {mm:.1} mm precipitation ({k} periods)"),
            Err(e) => println!("  US Weather Service: not available ({e})"),
        }
    }

    // Verdict.
    println!();
    if fd.iter().filter(|d| d.1 <= 6).count() < 7 || q["forecast_ok"].as_bool() != Some(true) {
        println!("  VERDICT  The file has NO complete 7-day forecast for this resort. That is a fetch problem.");
        return;
    }
    let dry = wk.iter().flatten().all(|v| *v == 0.0);
    match &live {
        Err(e) => println!("  VERDICT  File has a full forecast{}. Live source not checked ({e}).", if dry { ", all zero" } else { "" }),
        Ok(l) => {
            let live_wk: f64 = l.snow.iter().flat_map(|b| b.iter().take(7)).flatten().sum();
            let next = l.dates.iter().enumerate().find(|(i, _)| l.snow.iter().any(|b| b.get(*i).copied().flatten().unwrap_or(0.0) >= 1.0));
            if mism > 0 {
                println!("  VERDICT  File and live source DIFFER on {mism} of {compared} values. A newer model run if the file is old, otherwise look at the fetch.");
            } else if dry && live_wk == 0.0 {
                println!("  VERDICT  Dry week is real: the file and the live source both say no snow for 7 days.{}",
                    next.map(|(_, d)| format!(" First snow in the live source: {d}.")).unwrap_or_else(|| " No snow in the 16-day live forecast either.".into()));
            } else {
                println!("  VERDICT  File matches the live source ({compared} values compared).");
            }
            let wet = l.precip.iter().flat_map(|b| b.iter().take(7)).flatten().sum::<f64>();
            if dry && wet > 0.0 { println!("           Precipitation is forecast ({wet:.1} mm summed over heights) but as rain, not snow."); }
        }
    }
}

// ---------------------------------------------------------------- sweep

fn shape(r: &Value) -> String {
    let fd = file_days(r);
    let bands: Vec<&str> = (0..3).filter(|b| fd.iter().filter(|d| d.1 <= 6).any(|d| d.2[*b].is_some())).map(|b| BANDS[b]).collect();
    let models: Vec<&str> = r["models"]["compared"].as_array().map(|a| a.iter().filter_map(|m| m.as_str()).collect()).unwrap_or_default();
    format!("heights [{}]  days {}  models [{}]", bands.join("+"), r["days"].as_array().map(|a| a.len()).unwrap_or(0), models.join(","))
}

fn issues(r: &Value) -> Vec<&'static str> {
    let mut out = vec![];
    let q = &r["quality"];
    let fd = file_days(r);
    if r["forecast"].as_array().map(|a| a.len()).unwrap_or(0) < 7 { out.push("forecast[] shorter than 7 days"); }
    if q["forecast_ok"].as_bool() != Some(true) { out.push("forecast_ok is not true"); }
    if !is_single(r) && q["summit_forecast_ok"].as_bool() != Some(true) { out.push("no summit forecast on a full-size resort"); }
    if fd.iter().filter(|d| d.1 <= 6).any(|d| d.2[0].is_none()) || fd.iter().filter(|d| d.1 <= 6).count() < 7 { out.push("a base snowfall value is missing in the 7 days"); }
    if num(&r["seven_day_total_cm"]).is_none() { out.push("7-day total is null"); }
    if let (Some(b), Some(t)) = (num(&r["elevation_m"]), num(&r["summit_elevation_m"])) {
        if t < b { out.push("summit is below base"); }
        if is_single(r) != (t - b < SMALL_HILL_VERTICAL_M) { out.push("small-hill flag does not match its vertical"); }
    } else { out.push("base or summit height missing"); }
    if s(r, "timezone").is_empty() { out.push("no timezone"); }
    out
}

fn sweep(d: &Value, since: Option<&str>) {
    let rs = resorts(d);
    let old: Option<HashSet<String>> = since.and_then(|rev| {
        let txt = run("git", &["show", &format!("{rev}:{DATA}")]).map_err(|e| eprintln!("--since {rev}: {e}")).ok()?;
        let v: Value = serde_json::from_str(&txt).ok()?;
        Some(resorts(&v).iter().map(|r| s(r, "id").to_string()).collect())
    });
    let is_new = |r: &Value| old.as_ref().map(|o| !o.contains(s(r, "id"))).unwrap_or(false);
    println!("{} resorts, file updated {} ({}){}", rs.len(), s(d, "updated"), age(s(d, "updated")),
        if o_empty(&old) { String::new() } else { format!("; {} are new since {}", rs.iter().filter(|r| is_new(r)).count(), since.unwrap_or("")) });

    println!("\nPROBLEMS");
    let mut by_issue: BTreeMap<&str, Vec<&Value>> = BTreeMap::new();
    for r in rs { for i in issues(r) { by_issue.entry(i).or_default().push(r); } }
    if by_issue.is_empty() { println!("  none: every resort has a complete 7-day forecast and consistent heights"); }
    for (i, v) in &by_issue {
        let n_new = v.iter().filter(|r| is_new(r)).count();
        println!("  {:>3}  {i}{}   e.g. {}", v.len(), if old.is_some() { format!(" ({n_new} new)") } else { String::new() },
            v.iter().take(6).map(|r| s(r, "name")).collect::<Vec<_>>().join(", "));
    }

    println!("\nSHAPES (which heights and models each resort carries)");
    let mut by_shape: BTreeMap<String, Vec<&Value>> = BTreeMap::new();
    for r in rs { by_shape.entry(shape(r)).or_default().push(r); }
    let mut shapes: Vec<_> = by_shape.iter().collect();
    shapes.sort_by_key(|(_, v)| std::cmp::Reverse(v.len()));
    for (sh, v) in shapes {
        let n_new = v.iter().filter(|r| is_new(r)).count();
        println!("  {:>3}  {sh}{}{}", v.len(), if old.is_some() { format!("   ({n_new} new, {} old)", v.len() - n_new) } else { String::new() },
            if v.len() <= 8 { format!("   {}", v.iter().map(|r| s(r, "name")).collect::<Vec<_>>().join(", ")) } else { String::new() });
    }

    println!("\nBY REGION                          resorts  zero-week  with snow  with depth   most this week");
    let mut by_reg: BTreeMap<(String, String), Vec<&Value>> = BTreeMap::new();
    for r in rs { by_reg.entry((s(r, "country").into(), s(r, "region").into())).or_default().push(r); }
    for ((c, reg), v) in &by_reg {
        let tot = |r: &&Value| num(&r["seven_day_total_cm"]);
        let zero = v.iter().filter(|r| tot(r) == Some(0.0)).count();
        let top = v.iter().filter_map(|r| tot(r).map(|t| (t, s(r, "name")))).fold((0.0, ""), |a, b| if b.0 > a.0 { b } else { a });
        let flag = if v.len() >= 3 && zero == v.len() { "  <- all zero" } else { "" };
        println!("  {:<32} {:>7} {:>10} {:>10} {:>11}   {:>5.1} cm {}{flag}", format!("{c} / {reg}").chars().take(32).collect::<String>(), v.len(), zero,
            v.iter().filter(|r| tot(r).unwrap_or(0.0) > 0.0).count(), v.iter().filter(|r| num(&r["base_depth_cm"]).is_some()).count(), top.0, top.1);
    }
    let run = &d["run"];
    println!("\nLAST RUN  {} s, Open-Meteo {} requests, {} retries, failed chunks {}, {} of 2000 weighted calls, warnings {}",
        run["duration_s"], run["open_meteo"]["requests"], run["open_meteo"]["retries"], run["open_meteo"]["failed_chunks"],
        run["open_meteo"]["weighted_calls"], run["warnings"].as_array().map(|a| a.len()).unwrap_or(0));
}

fn o_empty(o: &Option<HashSet<String>>) -> bool {
    o.as_ref().map(|x| x.is_empty()).unwrap_or(true)
}

// ---------------------------------------------------------------- status

fn status(d: &Value) {
    let wf = ["refresh_v2.yml", "monitor.yml", "ci.yml"];
    let (remote, origin, runs, queue) = std::thread::scope(|sc| {
        let a = sc.spawn(remote_updated);
        let b = sc.spawn(|| run("git", &["ls-remote", "origin", "refs/heads/main"]));
        let c: Vec<_> = wf.iter().map(|w| sc.spawn(move || run("gh", &["run", "list", "--workflow", w, "-L", "5", "--json", "conclusion,status,createdAt,event,headSha"]))).collect();
        let q = sc.spawn(|| run("heavy", &["who"]));
        (a.join().unwrap(), b.join().unwrap(), c.into_iter().map(|h| h.join().unwrap()).collect::<Vec<_>>(), q.join().unwrap())
    });
    let upd = s(d, "updated");
    println!("DATA    here    {upd}  ({}), {} resorts", age(upd), resorts(d).len());
    match &remote {
        Ok(t) => println!("        GitHub  {t}  ({}){}", age(t), if t == upd { "" } else { "   <- differs from the local file; the site shows the newer one" }),
        Err(e) => println!("        GitHub  not reachable ({e})"),
    }
    let head = run("git", &["rev-parse", "HEAD"]).unwrap_or_default();
    let dirty = run("git", &["status", "--porcelain", "--untracked-files=no"]).map(|s| s.lines().count()).unwrap_or(0);
    let o = origin.as_deref().unwrap_or("").split_whitespace().next().unwrap_or("").to_string();
    println!("CODE    here    {}  ({dirty} tracked files changed)", head.get(..7).unwrap_or("?"));
    println!("        GitHub  {}{}", o.get(..7).unwrap_or("not reachable"), if !o.is_empty() && o != head { "   <- local and GitHub differ" } else { "" });
    println!("RUNS    (newest first)");
    for (w, r) in wf.iter().zip(runs) {
        match r.and_then(|t| serde_json::from_str::<Value>(&t).map_err(|e| e.to_string())) {
            Ok(v) => {
                let line: Vec<String> = v.as_array().map(|a| a.iter().map(|x| {
                    let c = s(x, "conclusion");
                    format!("{} {}", if c.is_empty() { s(x, "status") } else { c }, age(s(x, "createdAt")))
                }).collect()).unwrap_or_default();
                println!("        {w:<15} {}", if line.is_empty() { "no runs".into() } else { line.join(" | ") });
            }
            Err(e) => println!("        {w:<15} not available ({e})"),
        }
    }
    println!("QUEUE   {}", queue.unwrap_or_else(|e| format!("heavy not available ({e})")).lines().map(|l| l.chars().take(96).collect::<String>()).collect::<Vec<_>>().join("\n        "));
}

// ---------------------------------------------------------------- tests

fn fails(log: &str) -> usize {
    // "FAILED path::test[param] - message" lines, and the first "E " line under each test's section header.
    let mut groups: BTreeMap<String, (usize, Vec<String>)> = BTreeMap::new();
    let mut first_e: HashMap<String, String> = HashMap::new();
    let mut section: Option<String> = None;
    for line in log.lines() {
        let t = line.trim();
        if t.starts_with('_') && t.ends_with('_') && t.contains(" test") {
            let name = t.trim_matches('_').trim();
            section = Some(name.split('[').next().unwrap_or(name).to_string());
        } else if let (Some(sec), true) = (&section, line.starts_with("E ")) {
            first_e.entry(sec.clone()).or_insert_with(|| line[1..].trim().chars().take(150).collect());
        }
        for tag in ["FAILED ", "ERROR "] {
            if let Some(rest) = line.strip_prefix(tag) {
                let id = rest.split(" - ").next().unwrap_or(rest).trim();
                let (func, param) = match id.find('[') { Some(i) => (&id[..i], id[i + 1..].trim_end_matches(']')), None => (id, "") };
                let g = groups.entry(func.to_string()).or_default();
                g.0 += 1;
                if !param.is_empty() && g.1.len() < 5 { g.1.push(param.to_string()); }
            }
        }
    }
    let total: usize = groups.values().map(|g| g.0).sum();
    if let Some(sum) = log.lines().rev().find(|l| l.contains(" passed") || l.contains(" failed") || l.contains(" error")) {
        println!("{}", sum.trim().trim_matches('=').trim());
    }
    if total == 0 { return 0; }
    println!("{total} failures in {} distinct tests:", groups.len());
    let mut v: Vec<_> = groups.into_iter().collect();
    v.sort_by_key(|g| std::cmp::Reverse(g.1 .0));
    for (func, (n, params)) in v {
        let short = func.rsplit("::").next().unwrap_or(&func);
        println!("  {n:>4}  {func}{}", if params.is_empty() { String::new() } else { format!("   e.g. [{}]", params.join(", ")) });
        if let Some(e) = first_e.get(short) { println!("        {e}"); }
    }
    total
}

fn test(args: &[String]) -> i32 {
    // The two suites carry same-named conftest modules and cannot share one pytest run.
    let targets: Vec<Vec<String>> = if args.is_empty() {
        vec![vec!["tests/dashboard_v2".into()], vec!["tests/fetcher_v2".into()]]
    } else { vec![args.to_vec()] };
    let mut bad = 0;
    for t in targets {
        println!("== pytest {}", t.join(" "));
        let mut c = Command::new("heavy");
        c.args(["--", "python3", "-m", "pytest", "-q", "-p", "no:cacheprovider"]).args(&t);
        match c.output() {
            Ok(o) => {
                let out = String::from_utf8_lossy(&o.stdout).to_string() + &String::from_utf8_lossy(&o.stderr);
                let n = fails(&out);
                if n == 0 && !o.status.success() { println!("{}", out.lines().rev().take(15).collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>().join("\n")); }
                if !o.status.success() { bad += 1; }
            }
            Err(e) => { println!("could not start heavy: {e}"); bad += 1; }
        }
    }
    bad
}

// ---------------------------------------------------------------- probe

fn probe(d: &Value, lat: f64, lon: f64, hs: Option<(f64, f64)>) {
    let models = ["best_match", "ecmwf_ifs025", "gfs_seamless", "icon_seamless", "gem_seamless"];
    let levels: Vec<f64> = hs.map(|(b, t)| if t - b < SMALL_HILL_VERTICAL_M { vec![b] } else { vec![b, ((b + t) / 2.0).round(), t] }).unwrap_or_default();
    let n = levels.len().max(1);
    let rep = |x: f64| vec![format!("{x:.4}"); n].join(",");
    let elev = if levels.is_empty() { String::new() } else { format!("&elevation={}", levels.iter().map(|e| format!("{}", *e as i64)).collect::<Vec<_>>().join(",")) };
    let url = format!("{OM}/forecast?latitude={}&longitude={}{elev}&daily=snowfall_sum&models={}&forecast_days=7&timezone=auto", rep(lat), rep(lon), models.join(","));
    let (fc, dem) = std::thread::scope(|sc| {
        let a = sc.spawn(|| get_json(&url));
        let b = sc.spawn(|| get_json(&format!("{OM}/elevation?latitude={lat:.4}&longitude={lon:.4}")));
        (a.join().unwrap(), b.join().unwrap())
    });
    println!("POINT   {lat:.4}, {lon:.4}");
    match &dem { Ok(v) => println!("TERRAIN {} m at this point (90 m elevation model)", v["elevation"][0]), Err(e) => println!("TERRAIN not available ({e})") }
    if let Some((b, t)) = hs {
        println!("HEIGHTS base {b:.0} m, top {t:.0} m, vertical {:.0} m: {}", t - b,
            if t - b < SMALL_HILL_VERTICAL_M { "small hill, one forecast point (about 3 fewer weighted calls)" } else { "three forecast points" });
        if let Ok(v) = &dem { if let Some(e) = num(&v["elevation"][0]) { if e < b - 150.0 || e > t + 150.0 { println!("        NOTE the terrain here is outside the base-to-top range: check the coordinate"); } } }
    }
    match fc {
        Err(e) => println!("FORECAST not available ({e})"),
        Ok(v) => {
            let locs: Vec<Value> = match v { Value::Array(a) => a, o => vec![o] };
            if let Some(l) = locs.first() {
                println!("ZONE    {} (UTC offset {} s); model grid cell at {:.3}, {:.3}, {} m", s(l, "timezone"), l["utc_offset_seconds"], num(&l["latitude"]).unwrap_or(0.0), num(&l["longitude"]).unwrap_or(0.0), l["elevation"]);
                println!("\n7-DAY SNOWFALL, cm, {} to {}", l["daily"]["time"][0].as_str().unwrap_or("?"), l["daily"]["time"][6].as_str().unwrap_or("?"));
            }
            println!("  {:<16}{}", "model", if levels.is_empty() { "  at model height".to_string() } else { levels.iter().map(|e| format!("{:>9}", format!("{e:.0} m"))).collect::<String>() });
            for m in models {
                let row: Vec<String> = locs.iter().map(|l| {
                    let a = l["daily"][format!("snowfall_sum_{m}")].as_array();
                    match a { Some(a) if a.iter().any(|x| !x.is_null()) => format!("{:>9.1}", a.iter().filter_map(num).sum::<f64>()), _ => format!("{:>9}", "no cover") }
                }).collect();
                println!("  {m:<16}{}", row.concat());
            }
        }
    }
    let mut near: Vec<(f64, &Value)> = resorts(d).iter().filter_map(|r| Some((haversine((lat, lon), (num(&r["lat"])?, num(&r["lon"])?)), r))).collect();
    near.sort_by(|a, b| a.0.total_cmp(&b.0));
    println!("\nNEAREST IN THE ROSTER");
    for (km, r) in near.iter().take(4) { println!("  {km:>7.0} km  {} ({}){}", s(r, "name"), s(r, "country"), if *km < 5.0 { "   <- possible duplicate" } else { "" }); }
    let cost = d["run"]["open_meteo"]["weighted_calls"].as_f64().unwrap_or(0.0);
    println!("\nBUDGET  last run used {cost:.0} of 2000 weighted calls for {} resorts (about {:.1} each)", resorts(d).len(), cost / resorts(d).len().max(1) as f64);
}


// ---------------------------------------------------------------- roster and plan

const ROSTER_PY: &str = "import sys,json,collections;sys.path.insert(0,'scripts');import fetch_data_v2 as f;R=f.build_resorts();print(json.dumps({'resorts':len(R),'points':sum(len(f._om_points(r)) for r in R),'tops':sum(len(f._om_top_point(r)) for r in R),'three_point':sum(not r['single_point'] for r in R),'cost':round(f.planned_run_cost(R),1),'countries':collections.Counter(r['country'] for r in R),'names':[r['name'] for r in R]}))";

/// The roster as the fetcher code builds it right now (not the data file).
fn roster_code() -> Res<Value> {
    serde_json::from_str(&run("python3", &["-c", ROSTER_PY])?).map_err(|e| e.to_string())
}

fn roster(d: &Value) {
    match roster_code() {
        Err(e) => println!("could not build the roster from the code: {e}"),
        Ok(v) => {
            println!("CODE    {} resorts, {} forecast points, {} top points, {} three-point resorts, {} weighted calls a run (limit 2000)",
                v["resorts"], v["points"], v["tops"], v["three_point"], v["cost"]);
            println!("        test tuple (len, points, tops, three) == ({}, {}, {}, {}); planned cost {}", v["resorts"], v["points"], v["tops"], v["three_point"], v["cost"]);
            println!("        by country: {}", v["countries"].as_object().map(|o| o.iter().map(|(k, n)| format!("{k} {n}")).collect::<Vec<_>>().join(", ")).unwrap_or_default());
            let in_file: HashSet<&str> = resorts(d).iter().map(|r| s(r, "name")).collect();
            let in_code: HashSet<&str> = v["names"].as_array().map(|a| a.iter().filter_map(|n| n.as_str()).collect()).unwrap_or_default();
            let (only_code, only_file): (Vec<_>, Vec<_>) = (in_code.difference(&in_file).collect(), in_file.difference(&in_code).collect());
            println!("FILE    {} resorts{}", in_file.len(), if only_code.is_empty() && only_file.is_empty() { ", same names as the code".to_string() } else {
                format!("; in the code but not yet in the file: {:?}; in the file but gone from the code: {:?}", only_code, only_file) });
        }
    }
}

/// Every line in the listed files that contains `needle` as a whole token.
fn grep(files: &[&str], needle: &str) -> Vec<String> {
    let mut out = vec![];
    for f in files {
        let paths: Vec<String> = if std::path::Path::new(f).is_dir() {
            std::fs::read_dir(f).map(|it| it.filter_map(|e| e.ok()).map(|e| e.path().to_string_lossy().to_string())
                .filter(|p| p.ends_with(".py") || p.ends_with(".md") || p.ends_with(".yml")).collect()).unwrap_or_default()
        } else { vec![f.to_string()] };
        for p in paths {
            if let Ok(txt) = std::fs::read_to_string(&p) {
                for (i, line) in txt.lines().enumerate() {
                    let hit = line.match_indices(needle).any(|(at, _)| {
                        let b = line.as_bytes();
                        let ok = |c: Option<&u8>| c.map(|c| !c.is_ascii_alphanumeric()).unwrap_or(true);
                        ok(at.checked_sub(1).and_then(|j| b.get(j))) && ok(b.get(at + needle.len()))
                    });
                    if hit { out.push(format!("{p}:{}: {}", i + 1, line.trim().chars().take(110).collect::<String>())); }
                }
            }
        }
    }
    out.sort();
    out
}

fn plan(d: &Value, name: &str, lat: f64, lon: f64, base: f64, top: f64, country: &str, region: &str) {
    println!("PLAN: add \"{name}\" ({region}, {country})\n");
    probe(d, lat, lon, Some((base, top)));
    let code = roster_code();
    let small = top - base < SMALL_HILL_VERTICAL_M;
    if let Ok(v) = &code {
        if v["names"].as_array().map(|a| a.iter().any(|n| n.as_str().map(|x| x.eq_ignore_ascii_case(name)).unwrap_or(false))).unwrap_or(false) {
            println!("\nSTOP    \"{name}\" is already in the roster code.");
            return;
        }
    }
    let known = code.as_ref().ok().map(|v| v["countries"].get(country).is_some()).unwrap_or(false);
    let list = format!("{}_SKI_AREAS", country.to_uppercase().replace(' ', "_"));
    println!("\nEDITS");
    println!("  1. scripts/fetch_data_v2.py, roster list{}:", if known { String::new() } else { format!(" (new list {list}, and a loop for it in build_resorts beside Japan/France/Spain)") });
    println!("       (\"{name}\", {lat}, {lon}, \"{region}\", {base:.0}),");
    println!("  2. scripts/fetch_data_v2.py, RESORT_ELEVATIONS (the source must be a real page; no estimates):");
    println!("       \"{name}\": ({base:.0}, {top:.0}, \"<source> (base {base:.0} m, top {top:.0} m)\"),");
    println!("  3. Depth: add an ONTHESNOW_URLS entry or station ids only if a real feed exists; otherwise a DEPTH_COVERAGE_NOTES line saying none was found.");
    if !known {
        println!("  4. New country \"{country}\": add it on each of these lines:");
        for l in grep(&["scripts/fetch_data_v2.py", "scripts/validate_forecasts_v2.py", "dashboard_v2/data.py", "tests/fetcher_v2", "tests/dashboard_v2"], "\"Spain\"") { println!("       {l}"); }
        println!("     model_group() in the fetcher decides its third comparison model (default: none); the range filters in dashboard_v2/everywhere.py show it under All only.");
    }
    if let Ok(v) = &code {
        let (n, pts, tops, three, cost) = (v["resorts"].as_i64().unwrap_or(0), v["points"].as_i64().unwrap_or(0), v["tops"].as_i64().unwrap_or(0), v["three_point"].as_i64().unwrap_or(0), v["cost"].as_f64().unwrap_or(0.0));
        println!("  5. Pinned numbers. Now ({n}, {pts}, {tops}, {three}), cost {cost}. After: ({}, {}, {}, {}); run `sf roster` after the edit for the exact new cost.",
            n + 1, pts + if small { 1 } else { 3 }, tops + 1, three + if small { 0 } else { 1 });
        println!("     Lines that carry the count {n}:");
        for l in grep(&["tests/fetcher_v2", "tests/dashboard_v2", "scripts/fetch_data_v2.py", "dashboard_v2/data.py", "README.md", "CLAUDE.md"], &n.to_string()) { println!("       {l}"); }
        println!("     Lines that carry the cost {cost}:");
        for l in grep(&["tests/fetcher_v2", "scripts/fetch_data_v2.py", ".github/workflows"], &format!("{cost}")).into_iter()
            .chain(grep(&["tests/fetcher_v2", "scripts/fetch_data_v2.py", ".github/workflows", "CLAUDE.md"], &format!("{},{:05.1}", (cost as i64) / 1000, cost % 1000.0))) { println!("       {l}"); }
    }
    println!("\nVERIFY");
    println!("  sf roster                                         # new count and cost from the code");
    println!("  python3 scripts/fetch_data_v2.py --only \"{name}\" --out /tmp/one.json   # real fetch, never the live file");
    println!("  sf --file /tmp/one.json check \"{name}\"            # full forecast present and equal to the live source");
    println!("  python3 scripts/validate_forecasts_v2.py /tmp/one.json");
    println!("  sf test tests/fetcher_v2/test_canada.py tests/fetcher_v2/test_free_tier.py   # then the full `sf test` before pushing");
}

// ---------------------------------------------------------------- main

fn usage() -> ! {
    eprintln!("sf check <resort>... [--offline]\nsf sweep [--since <git rev>]\nsf status\nsf test [pytest args...]\nsf fails <pytest log>\nsf probe <lat> <lon> [base_m top_m]\nsf roster\nsf plan <name> <lat> <lon> <base_m> <top_m> --country <c> --region <r>\n\nOption for all: --file <path> (default {DATA} in this repo)");
    std::process::exit(2)
}

extern "C" {
    fn signal(sig: i32, handler: usize) -> usize;
}

fn main() {
    // Die quietly when the reader closes the pipe (sf ... | head).
    unsafe { signal(13, 0); }
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut take = |flag: &str, has_value: bool| -> Option<String> {
        let i = args.iter().position(|a| a == flag)?;
        args.remove(i);
        Some(if has_value && i < args.len() { args.remove(i) } else { String::new() })
    };
    let file = take("--file", true).unwrap_or_else(|| format!("{}/{DATA}", repo_root()));
    let offline = take("--offline", false).is_some();
    let since = take("--since", true);
    let country = take("--country", true);
    let region = take("--region", true);
    if args.is_empty() { usage(); }
    let cmd = args.remove(0);
    if cmd == "fails" {
        let log = std::fs::read_to_string(args.first().unwrap_or_else(|| usage())).unwrap_or_else(|e| { eprintln!("{e}"); std::process::exit(1) });
        std::process::exit(if fails(&log) > 0 { 1 } else { 0 });
    }
    if cmd == "test" {
        let _ = std::env::set_current_dir(repo_root());
        std::process::exit(test(&args));
    }
    let d = load(&file).unwrap_or_else(|e| { eprintln!("{e}"); std::process::exit(1) });
    match cmd.as_str() {
        "check" => {
            if args.is_empty() { usage(); }
            for (i, q) in args.iter().enumerate() { if i > 0 { println!("\n{}\n", "-".repeat(78)); } check(&d, q, offline); }
        }
        "roster" => { let _ = std::env::set_current_dir(repo_root()); roster(&d) }
        "plan" => {
            let _ = std::env::set_current_dir(repo_root());
            let f: Vec<f64> = args.iter().skip(1).filter_map(|a| a.parse().ok()).collect();
            match (args.first(), f.as_slice(), country.as_deref()) {
                (Some(name), [la, lo, b, t], Some(c)) => plan(&d, name, *la, *lo, *b, *t, c, region.as_deref().unwrap_or("")),
                _ => usage(),
            }
        }
        "sweep" => { let _ = std::env::set_current_dir(repo_root()); sweep(&d, since.as_deref()) }
        "status" => status(&d),
        "probe" => {
            let f: Vec<f64> = args.iter().filter_map(|a| a.parse().ok()).collect();
            match f.as_slice() { [la, lo] => probe(&d, *la, *lo, None), [la, lo, b, t] => probe(&d, *la, *lo, Some((*b, *t))), _ => usage() }
        }
        _ => usage(),
    }
}
