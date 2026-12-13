# Elephant Risk Assessment — Kaziranga HEC

Explainable, **cell-level relative human–elephant conflict (HEC) risk / priority**
assessment for the Kaziranga-influenced landscapes (Nagaon, Sonitpur and adjoining
districts, Assam). Reported conflict points are turned into an annual hexagon-based
risk map served through a fully local web dashboard (no hosting, no Docker).

> **Framing:** the prediction unit is a **map cell**, never an individual elephant.
> Outputs are *relative risk scores / priorities for field verification* — **not**
> calibrated attack probabilities, not real-time alarms, not elephant locations.
> The data is presence-only (reported incidents; no verified conflict-free cells),
> so all metrics describe *relative ranking quality* only.

## Data audit summary

Full, code-generated report: **[`AUDIT_REPORT.md`](AUDIT_REPORT.md)** (regenerate with
`python ml/src/audit.py` — every number is computed from the raw CSV, then checked
against the expected values in `Agent.md` §4).

| Fact | Value |
|---|---|
| Raw rows | 5,116 (`Elephant Human Conflict EDA/HEC_2018_2024_combined.csv`) |
| Cleaned rows | **5,096** (20 excluded: 9× (0,0) coords with blank year, 11× out-of-range/malformed) |
| Exact repeats beyond first copy | 2,663 (52.3%) — see duplicate adjudication in the audit report |
| Observed years | **12: 2004–2010 and 2019–2023** |
| Year gap | **No rows for 2011–2018 or 2024** despite the filename — gaps in the export, *not* zero-conflict years; never interpolated |
| Source cohorts | `HEC_2004_2010` = 3,129 rows; `HEC_2018_2024` = 1,967 rows (actually 2019–2023) — two collection regimes, a potential confounder |
| Cleaned extent | lat 26.281226–26.998490, lon 92.427600–93.371272 |
| Study boundary | **Acquired 2026-12-12** — Nagaon + Sonitpur + Biswanath district union (OpenStreetMap, ODbL), covers **5,096/5,096 = 100%** of cleaned points; provenance in `data/external/boundary/acquisition.json` |

## Setup (Windows, Python 3.14, Node)

```powershell
# 1. Python dependencies (ml + backend)
pip install -r ml/requirements.txt
pip install -r backend/requirements.txt

# 2. Frontend dependencies
cd frontend_hec; npm install; cd ..

# 3. Local config (gitignored — never committed)
Copy-Item .env.example .env
```

## Useful commands

```powershell
python ml/src/config.py              # verify config loads from .env
python ml/src/audit.py               # regenerate AUDIT_REPORT.md (Phase 0 gate)
python ml/src/gen_risk_colors.py --check   # thresholds mirror not drifted

# data acquisition (idempotent, cached; data/ is gitignored)
python ml/src/fetch_boundary.py      # study boundary (already fetched)
python ml/src/fetch_osm.py           # 5 OSM layers
python ml/src/fetch_dem.py           # 4 Copernicus DEM tiles
python ml/src/fetch_worldcover.py    # 4 ESA WorldCover tiles

.\run_backend.ps1                    # FastAPI (arrives in Phase 4)
.\run_frontend.ps1                   # Next.js dev server (arrives in Phase 5)
```

## Repository layout

```
Agent.md                  # source of truth: stack, data contracts, phased plan
AUDIT_REPORT.md           # code-generated Phase 0 audit (§4 facts)
DOWNLOAD_AND_SETUP_TRACKER.txt
Elephant Human Conflict EDA/   # raw CSV + existing EDA pipeline (descriptive baseline)
ml/                       # Python pipeline: config, fetch scripts, audit (src/), models, mlruns/
backend/                  # FastAPI app (Phase 4) — never imports ml/
frontend_hec/             # Next.js 16 + MapLibre dashboard (Phase 5)
data/                     # raw/external/processed/predictions + elephant.db (gitignored)
```

`ml/` and `backend/` never import each other — they communicate only through model
files (`ml/models/`), GeoJSON (`data/predictions/`) and the SQLite DB
(`data/elephant.db`).

## Status

Phases per `Agent.md` §6: **Phase 0 (audit & governance) complete** pending this
README · Phase 1 (grid & features) next · Phases 2–7 not started.

## Limitations (read before interpreting any map)

- **Presence-only data** — background/pseudo-absence sampling is mandatory; metrics
  are relative rankings, never true-negative detection.
- **Year gap 2011–2018** — export gaps, not zero-conflict years.
- **Source shift** — 2004–2010 vs 2019–2023 cohorts differ in collection/reporting;
  cross-cohort results are source-shift diagnostics, not pure future skill.
- **2026 covariate snapshot** — roads, forest and elevation are today's landscape;
  maps for historical years are hindcasts under current conditions.
- **H3 hex ≠ 1 km² square** — resolution 8 ≈ 0.74 km², the closest H3 level to the
  audit's 1 km² target.

## License & attribution

Conflict data as supplied by the project owner. Boundary: © OpenStreetMap
contributors (ODbL). Elevation: Copernicus GLO-30. Land cover: ESA WorldCover 2021
(CC BY 4.0).
