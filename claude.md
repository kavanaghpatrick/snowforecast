# CLAUDE.md - Snowforecast Project

> **This file extends `~/.claude/CLAUDE.md`**. All global rules apply here.

## What this project is

A snow-forecast site for 309 ski areas (USA, Canada, Alps, Pyrenees, Japan, Kazakhstan), live at
snowforecast.streamlit.app.

- `scripts/fetch_data_v2.py`: the fetcher. One file, standard library only. Writes `data/forecasts_v2.json`.
- `scripts/resorts_canada.py`: the Canadian roster and its stations.
- `scripts/validate_forecasts_v2.py`: checks the file before it is published.
- `dashboard_v2/` and `streamlit_app.py`: the Streamlit app.
- `.github/workflows/refresh_v2.yml`: refreshes the data up to four times a day inside Open-Meteo's
  free allowance. `monitor.yml` watches its age. `ci.yml` lints only; the tests run locally, not on GitHub.
- `docs/`: specs and decisions for the live system.

The original machine-learning model and its pipelines were removed from `main` on 12 Dec 2026.
The tag `v1-ml-archive` is the last commit that has them.

## Commands

```bash
python3 -m pytest tests/fetcher_v2 tests/dashboard_v2 -q
ruff check dashboard_v2 scripts/fetch_data_v2.py scripts/validate_forecasts_v2.py tests/dashboard_v2 tests/fetcher_v2
python3 scripts/fetch_data_v2.py --only "Alta" --out /tmp/sample.json   # never write the live file by hand
streamlit run streamlit_app.py
```

## Fast path: load the `resorts` skill

For anything about a resort looking wrong, checking many resorts, adding a resort, a stale site or
failing tests, load the `resorts` skill first (`.claude/skills/resorts/SKILL.md`). It drives
`tools/sf/sf`, a Rust tool that answers each of those in about a second and builds itself on first
use: `sf check <resort>`, `sf sweep`, `sf status`, `sf test`, `sf fails`, `sf probe`,
`sf roster`, `sf plan`. Answer from its output before starting any agent.

## Rules

### Data integrity
- **NEVER** estimate, simulate, or extrapolate missing data values
- **NEVER** fill gaps with assumed or calculated values
- If data is missing, state clearly - do not substitute estimates

### Simplicity
- The fetcher stays one file with no third-party packages
- No abstract base classes until 3+ implementations
- No config files where a constant will do

### Tests
- Real tests only: recorded real responses replayed, never mocks
- Adding resorts changes the Open-Meteo cost of a run; a test fails when one run passes 2,000 weighted calls

### Review before committing fetcher or dashboard changes
Grok review for critical issues (crashes, data corruption, security):

```bash
python3 << 'PY'
import json
code = open('scripts/fetch_data_v2.py').read()
req = {"messages": [{"role": "user", "content": f"Review this for CRITICAL issues (crashes, data corruption, security):\n\n{code}"}], "model": "grok-4", "temperature": 0}
json.dump(req, open('/tmp/req.json', 'w'))
PY
curl -X POST https://api.x.ai/v1/chat/completions \
  -H "Authorization: Bearer $GROK_API_KEY" \
  -H "Content-Type: application/json" \
  -d @/tmp/req.json --max-time 300
```

## Stuck protocol

If stuck for more than 5 minutes: get a second opinion (Grok or another model), compare, apply the
most conservative fix, and if still stuck ask the owner.
