# Snowforecast

Snow forecasts and snow depths for 309 ski areas in the USA, Canada, the Alps, the Pyrenees, Japan and Kazakhstan.

[![CI](https://github.com/kavanaghpatrick/snowforecast/actions/workflows/ci.yml/badge.svg)](https://github.com/kavanaghpatrick/snowforecast/actions/workflows/ci.yml)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://snowforecast.streamlit.app)

## How it works

1. `scripts/fetch_data_v2.py` (standard library only) asks Open-Meteo for the forecasts and reads
   measured snow depth from public station networks and resort reports. It writes
   `data/forecasts_v2.json`. The Canadian roster lives in `scripts/resorts_canada.py`.
2. `scripts/validate_forecasts_v2.py` checks that file before it is published.
3. The `Refresh Dashboard V2 Data` workflow runs the fetcher up to four times a day and commits the file.
   Everything fits Open-Meteo's free allowance.
4. The Streamlit app (`streamlit_app.py`, code in `dashboard_v2/`) reads the file and shows it.

Every number shown is a real value from a real response. Missing data is shown as missing.

## Run it

```bash
pip3 install -r requirements.txt
streamlit run streamlit_app.py

# Fetch a few resorts into a scratch file (never overwrite the live file by hand)
python3 scripts/fetch_data_v2.py --only "Alta,Whistler Blackcomb" --out /tmp/sample.json
python3 scripts/validate_forecasts_v2.py /tmp/sample.json --health
```

## Tests

```bash
python3 -m pytest tests/fetcher_v2 tests/dashboard_v2 -q
ruff check dashboard_v2 scripts/fetch_data_v2.py scripts/validate_forecasts_v2.py tests/dashboard_v2 tests/fetcher_v2
```

Tests replay recorded real responses; there are no mocks.

## History

The project began as a machine-learning snowfall model. That code was removed from `main`;
the tag `v1-ml-archive` is the last commit that contains it.

## License

MIT
