---
name: resorts
description: Fast playbooks for the snowforecast site. Load this FIRST for any of - a resort looks wrong, empty or missing; "is it all of them"; adding or checking a resort or a new country; the site looks stale; tests are failing. Uses the `sf` tool so each question is answered in about a second instead of by agents.
---

# Resorts harness

`tools/sf/sf` is the entry point. It builds itself on first use; after editing its source run `tools/sf/sf --rebuild`. It only reads. Run it from the
repo root. Answer from its output; do not re-derive what it already prints.

## Rules of the road

- Answer inline first. One `sf` command, then reply. No agents, no workflows, no verification pass
  for something `sf` observed directly.
- Use an agent only for what is still unexplained after `sf`, and brief it with the `sf` output.
- Never write `data/forecasts_v2.json` by hand. Sample fetches go to a scratch file.
- No estimated values. A height or coordinate needs a real source in its note.
- Tests run here, by name, through `sf test` (which uses the job queue). GitHub only lints.

## 1. "Resort X shows nothing / looks wrong"

```bash
tools/sf/sf check <name or id>      # 0.7 s
```
Read the VERDICT line. "Dry week is real" means the site is right. "NOT IN THE FILE" means the
roster or the fetch. "DIFFER" with an old file usually means a newer model run: look at
`sf status` to see whether GitHub already has a newer file.

## 2. "Is it all of them / all the new ones?"

```bash
tools/sf/sf sweep --since <commit before the change>^     # 0.2 s
```
PROBLEMS lists real defects with counts. SHAPES shows which resorts carry which heights and
models, split new versus old. BY REGION flags regions where every resort is zero.

## 3. "Is the site stale / did the refresh run?"

```bash
tools/sf/sf status      # 1.2 s: file age here and on GitHub, commits, workflow runs, job queue
```
The live site shows whichever file is newer, local or GitHub. Deploy quirks are in the memory
note on Streamlit Cloud.

## 4. Add a resort (or a new country)

```bash
tools/sf/sf probe <lat> <lon> <base_m> <top_m>      # is the spot sane: terrain, timezone, models
tools/sf/sf plan "<Name>" <lat> <lon> <base_m> <top_m> --country <C> --region <R>
```
`plan` prints the exact lines to add, every line that must change for a new country, every line
that pins the resort count and the run cost, and the checks to run. Then:

1. Make the edits `plan` lists. Batch several resorts into one pass.
2. `tools/sf/sf roster` gives the new count, point totals and cost. Put those numbers into the
   pinned lines. The cost must stay under 2,000.
   `plan` does not list numbers derived from the cost. These also move with every addition, all in
   `tests/fetcher_v2`: four runs a day (4 x cost), the start-check message (cost x 1.05), the
   pacing time and worst minute in `test_worst_minute_of_a_full_run_stays_under_600`, the
   `ADDED_SINCE` list in `test_canada.py`, and the `98 + Canada` count in `test_validator.py` and
   `test_canada.py`. Run the tests in step 4 and take the new values from the failures.
3. Real fetch to scratch, then check it:
   `python3 scripts/fetch_data_v2.py --only "<Name>" --out <scratch>/one.json`
   `tools/sf/sf --file <scratch>/one.json check "<Name>"`
   `python3 scripts/validate_forecasts_v2.py <scratch>/one.json`
4. `tools/sf/sf test tests/fetcher_v2/test_canada.py tests/fetcher_v2/test_free_tier.py`, then
   the tests of any dashboard file touched. Full `tools/sf/sf test` once before pushing.
5. Grok review of the fetcher (see CLAUDE.md) before committing.

Small hills (under 300 m of vertical) get one forecast at base height by design: mid and summit
fields are empty for them and the page reads the base.

## 5. Tests failing

```bash
tools/sf/sf test <files or test ids>      # runs through the queue, groups failures
tools/sf/sf fails <saved pytest log>      # 0.02 s
```
Failures come grouped by test with the first error line. One test failing for 100 resorts is one
problem. Dashboard tests run against the live data file, so check whether the data changed before
assuming the code broke.

## Known traps

- Heavenly, Kirkwood, Palisades and Mammoth are old resorts, not part of the December additions.
- Empty current temperature and "now" fields are intentional (dropped to fit the free allowance).
- The forecast source gives the same snowfall at every height where its grid is coarse (seen at
  Ridder): it adjusts temperature for height, not precipitation.
- The job queue is shared with other projects. A queued test run is waiting, not hung.
