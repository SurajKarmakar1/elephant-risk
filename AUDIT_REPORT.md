# Phase 0 Audit Report — Elephant Risk Assessment (Kaziranga HEC)

Generated: 2026-12-14 by `ml/src/audit.py` — **every number below is computed from the raw CSV at run time**, then compared against the expected values quoted in `Agent.md` §4.

- Raw input: `Elephant Human Conflict EDA\HEC_2018_2024_combined.csv` (5,116 rows, 4 columns: `latitudeDD, LongitudeD, HEC_Source, Year`)
- Adjudicated: 5,096 rows (raw rows are never deleted in place; every exclusion is categorised below — §3 rule 5)

## 1. Audit facts — expected (Agent.md §4) vs computed by code

| Fact | Expected | Computed | Status |
|---|---:|---:|:---:|
| raw_rows | 5116 | 5116 | PASS |
| cleaned_rows | 5096 | 5096 | PASS |
| excluded_zero_coords | 9 | 9 | PASS |
| excluded_malformed | 11 | 11 | PASS |
| dup_beyond_first | 2663 | 2663 | PASS |
| distinct_rows | 2433 | 2433 | PASS |
| unique_coord_pairs | 2058 | 2058 | PASS |
| max_repeat_count | 78 | 78 | PASS |
| observed_year_count | 12 | 12 | PASS |
| rows_2021 | 672 | 672 | PASS |
| rows_2023 | 119 | 119 | PASS |
| cohort_2004_2010 | 3129 | 3129 | PASS |
| cohort_2018_2024 | 1967 | 1967 | PASS |
| lat_min | 26.281226 | 26.281226 | PASS |
| lat_max | 26.99849 | 26.99849 | PASS |
| lon_min | 92.4276 | 92.4276 | PASS |
| lon_max | 93.371272 | 93.371272 | PASS |
| lat_mean | 26.8114 | 26.8114 | PASS |
| lon_mean | 92.7201 | 92.7201 | PASS |
| occupied_bins | 462 | 462 | PASS |
| mean_rows_per_bin | 11.03 | 11.03 | PASS |
| max_rows_per_bin | 132 | 132 | PASS |

## 2. Row adjudication (raw → cleaned)

| Category | Rows | Rule applied |
|---|---:|---|
| raw rows | 5,116 | as supplied |
| excluded: (0,0) coordinates | 9 | `lat==0 & lon==0` (all had blank `Year`) |
| excluded: out-of-range / malformed | 11 | outside lat 26.0–27.5 or lon 92.0–94.0 (includes lon `92975400` and apparent lat/lon swaps) |
| excluded: missing year | 0 | `Year` is NaN (none beyond the (0,0) group) |
| **cleaned rows** | **5,096** | retained for analysis |

## 3. Duplicate adjudication (§3 rule 5)

- Record rows: **5,096** cleaned
- Distinct 4-field rows: **2,433**
- Exact repeats beyond first copy: **2,663** (52.3% of cleaned rows)
- Unique coordinate pairs: **2,058** (max 78 repeats at `26.847492, 92.746609`)

**Decision (recorded, not silently applied):** repeated identical rows may be real repeat events, duplicate reporting, or merge artifacts — the data cannot prove which, so raw rows are never deleted in place. **Default dedup mode = `deduped`** for density/KDE inputs: labels are binary cell-years, so exact repeats can never change a label, only inflate counts. **`repeats_as_intensity` is the sensitivity run** — both are reported, the default is declared in `ml/src/config.py`, and the mode is recorded in MLflow and `model_versions.dedup_mode`. Counts above are reported as *record rows*.

## 4. Year & source coverage

| Year | Record rows |
|---:|---:|
| 2004 | 410 |
| 2005 | 562 |
| 2006 | 649 |
| 2007 | 552 |
| 2008 | 399 |
| 2009 | 299 |
| 2010 | 258 |
| 2019 | 399 |
| 2020 | 427 |
| 2021 | 672 |
| 2022 | 350 |
| 2023 | 119 |

- Observed years: **12** — 2004–2010 and 2019–2023 (two disjoint windows)
- **No rows for 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018** despite the raw filename saying 2018_2024. These are **gaps in the export, not zero-conflict years** — never interpolate across them (§8).
- Smallest year count: 119 (2023); largest: 672 (2021) — completeness of any given year is unknown.

| Source cohort | Rows | Actual year window | Note |
|---|---:|---|---|
| `HEC_2004_2010` | 3,129 | 2004–2010 | first cohort |
| `HEC_2018_2024` | 1,967 | 2019–2023 | label says 2018_2024 but data is 2019–2023 |

**Confounder (§3 rule 6):** the two cohorts cover disjoint windows with different collection/reporting regimes. A cross-cohort test must be presented as a *source-shift diagnostic*, never as pure future skill.

## 5. EDA output validation (descriptive baseline being ported)

| Check | Status | Detail |
|---|:---:|---|
| cleaned_data.csv rows | PASS | 5096 vs 5096 |
| cleaned_data.csv content identical | PASS | same rows, same order-independent values |
| statistical_summary latitudeDD count | PASS | eda=5096.0 ours=5096.0 |
| statistical_summary latitudeDD mean | PASS | eda=26.811375 ours=26.81137469132653 |
| statistical_summary LongitudeD min | PASS | eda=92.4276 ours=92.4276 |
| statistical_summary LongitudeD max | PASS | eda=93.371272 ours=93.371272 |
| year_summary per-year counts | PASS | 12 years match=True |
| grid_analysis bin counts (multiset) | PASS | eda=462 bins ours=462 bins |

Source: `Elephant Human Conflict EDA/hec_eda_results/` (cleaned_data, statistical_summary, year_summary, grid_analysis) — our independent recomputation matches the EDA pipeline's outputs, so the EDA results are accepted as the descriptive baseline (§6 Phase 0).

## 6. Study boundary status

- Source: `nagaon_sonitpur_biswanath_union` — OpenStreetMap via Nominatim search API (acquired 2026-12-12, ODbL — © OpenStreetMap contributors)
- Coverage gate: 5096/5096 cleaned points inside (100.0%)
- File: `data/external/boundary/study_boundary.geojson` (provenance: `data/external/boundary/acquisition.json`)
- The §4 "MISSING INPUT" note is superseded: the boundary was acquired 2026-12-12 (district union, not a park polygon — the data centroid 26.8114, 92.7201 lies west of Kaziranga NP).

## 7. Verdict

**PASS — all checks green** (22/22 audit facts, 8/8 EDA checks).

Scope note: scores produced later in this project are *relative risk rankings for field priority*, not calibrated attack probabilities; data is presence-only (reported incidents, no verified conflict-free cells).

## 8. Frontend phase audit — 2026-12-14

This implementation check is separate from the Phase 0 dataset facts above.

- **Phase status:** Phase 5 frontend complete. One `/` route combines overview metrics, a MapLibre risk map, a ranked hotspot table, and SHAP insights.
- **Lint:** `npm.cmd run lint` — PASS.
- **Production build:** `next build` — PASS; TypeScript completed and `/` was statically prerendered.
- **Current UI:** component-level Tailwind styling, shared shadcn select/table, responsive map/details panel, differentiated typography, and green/yellow/orange/red low-to-critical badges.
- **Copy:** repeated disclaimer and non-analytical card/chart prose removed; full data and interpretation limits remain in the project README.
- **Audit boundary:** lint and production compilation were verified; no live-backend browser smoke test was repeated in this pass.
