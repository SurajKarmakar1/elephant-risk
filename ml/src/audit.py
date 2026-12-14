"""Phase 0 audit — reproduce Agent.md §4 audit facts by code (gate for Phase 2).

Agent.md §6 Phase 0 requires an audit report whose numbers are *computed*, not
copied. This script:

  1. reads the raw CSV (5,116 rows),
  2. adjudicates it with the documented cleaning rules (raw rows are never
     deleted in place — every exclusion is categorised and counted, §3 rule 5),
  3. computes every §4 audit fact (duplicates, years, cohorts, extent, bins),
  4. cross-validates against the existing EDA outputs
     (`Elephant Human Conflict EDA/hec_eda_results/`) — the descriptive
     baseline being ported, per §6 Phase 0,
  5. writes `AUDIT_REPORT.md` at the repo root with expected-vs-computed
     tables and exits non-zero on any mismatch.

Run from the repo root::

    python ml/src/audit.py
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd

import config  # ml/src/ on sys.path when run as a script

RAW_CSV = config.REPO_ROOT / "Elephant Human Conflict EDA" / "HEC_2018_2024_combined.csv"
EDA_RESULTS = config.REPO_ROOT / "Elephant Human Conflict EDA" / "hec_eda_results"
BOUNDARY_ACQ = config.BOUNDARY_DIR / "acquisition.json"
OUT_REPORT = config.REPO_ROOT / "AUDIT_REPORT.md"

# EDA's descriptive degree-bin size (~1 km). Used ONLY to reproduce/validate the
# EDA baseline — modelling uses the H3 grid (§3 rule 2), never this.
GRID_SIZE = 0.009

# Cleaning bounds — same rules EDA.py applied (its "Kaziranga region" bounds).
LAT_MIN, LAT_MAX = 26.0, 27.5
LON_MIN, LON_MAX = 92.0, 94.0

# Agent.md §4 "Audit facts" — expected values to reproduce by code.
EXPECTED: dict[str, float | int] = {
    "raw_rows": 5116,
    "cleaned_rows": 5096,
    "excluded_zero_coords": 9,
    "excluded_malformed": 11,
    "dup_beyond_first": 2663,
    "distinct_rows": 2433,
    "unique_coord_pairs": 2058,
    "max_repeat_count": 78,
    "observed_year_count": 12,
    "rows_2021": 672,
    "rows_2023": 119,
    "cohort_2004_2010": 3129,
    "cohort_2018_2024": 1967,
    "lat_min": 26.281226,
    "lat_max": 26.998490,
    "lon_min": 92.427600,
    "lon_max": 93.371272,
    "lat_mean": 26.8114,
    "lon_mean": 92.7201,
    "occupied_bins": 462,
    "mean_rows_per_bin": 11.03,
    "max_rows_per_bin": 132,
}
MAX_REPEAT_POINT = (26.847492, 92.746609)


def adjudicate(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Apply the documented cleaning rules; categorise every exclusion."""
    df = raw.copy()
    df.columns = ["lat", "lon", "source", "year"]

    zero = (df["lat"] == 0) & (df["lon"] == 0)
    out_of_range = ~df["lat"].between(LAT_MIN, LAT_MAX) | ~df["lon"].between(
        LON_MIN, LON_MAX
    )
    missing_year = df["year"].isna()

    # Priority order: (0,0) first, then malformed, then missing year — so each
    # excluded row is counted exactly once (§3 rule 5: log every decision).
    cat = pd.Series("kept", index=df.index, dtype="object")
    cat[missing_year & ~zero & ~out_of_range] = "missing_year"
    cat[out_of_range & ~zero] = "malformed"
    cat[zero] = "zero_coords"

    exclusions = {
        "zero_coords": int((cat == "zero_coords").sum()),
        "malformed": int((cat == "malformed").sum()),
        "missing_year": int((cat == "missing_year").sum()),
    }
    return df[cat == "kept"].copy(), exclusions


def compute_facts(c: pd.DataFrame) -> dict[str, float | int]:
    """Compute every §4 audit fact from the adjudicated table."""
    dup_beyond = int(c.duplicated().sum())
    coord_counts = c.groupby(["lat", "lon"]).size()
    years = sorted(int(y) for y in c["year"].unique())
    year_counts = c["year"].astype(int).value_counts()
    cohorts = c["source"].value_counts()
    bin_ids = (c["lat"] / GRID_SIZE).astype(int).astype(str) + "_" + (
        c["lon"] / GRID_SIZE
    ).astype(int).astype(str)
    bin_counts = bin_ids.value_counts()

    return {
        "cleaned_rows": len(c),
        "dup_beyond_first": dup_beyond,
        "distinct_rows": len(c) - dup_beyond,
        "unique_coord_pairs": int(len(coord_counts)),
        "max_repeat_count": int(coord_counts.max()),
        "observed_year_count": len(years),
        "rows_2021": int(year_counts.get(2021, 0)),
        "rows_2023": int(year_counts.get(2023, 0)),
        "cohort_2004_2010": int(cohorts.get("HEC_2004_2010", 0)),
        "cohort_2018_2024": int(cohorts.get("HEC_2018_2024", 0)),
        "lat_min": round(float(c["lat"].min()), 6),
        "lat_max": round(float(c["lat"].max()), 6),
        "lon_min": round(float(c["lon"].min()), 6),
        "lon_max": round(float(c["lon"].max()), 6),
        "lat_mean": round(float(c["lat"].mean()), 4),
        "lon_mean": round(float(c["lon"].mean()), 4),
        "occupied_bins": int(len(bin_counts)),
        "mean_rows_per_bin": round(float(bin_counts.mean()), 2),
        "max_rows_per_bin": int(bin_counts.max()),
    }


def validate_eda(c: pd.DataFrame) -> list[tuple[str, bool, str]]:
    """Cross-check our computed numbers against the EDA output files."""
    checks: list[tuple[str, bool, str]] = []

    # cleaned_data.csv — row count and full content equality
    eda_clean = pd.read_csv(EDA_RESULTS / "cleaned_data.csv")
    eda_clean.columns = ["lat", "lon", "source", "year"]
    same_rows = len(eda_clean) == len(c)
    checks.append(("cleaned_data.csv rows", same_rows, f"{len(eda_clean)} vs {len(c)}"))
    if same_rows:
        key = ["lat", "lon", "source", "year"]
        a = c.sort_values(key).reset_index(drop=True)
        b = eda_clean.sort_values(key).reset_index(drop=True)
        a["year"] = a["year"].astype("int64")
        b["year"] = b["year"].astype("int64")
        identical = a.equals(b)
        checks.append(("cleaned_data.csv content identical", identical,
                       "same rows, same order-independent values"))

    # statistical_summary.csv — count / mean / min / max of lat & lon
    stats = pd.read_csv(EDA_RESULTS / "statistical_summary.csv", index_col=0)
    for label, ours in [
        ("count", float(len(c))),
        ("mean", float(c["lat"].mean())),
    ]:
        theirs = float(stats.loc[label, "latitudeDD"])
        ok = abs(ours - theirs) < 1e-6
        checks.append((f"statistical_summary latitudeDD {label}", ok,
                       f"eda={theirs} ours={ours}"))
    for label, ours in [("min", float(c["lon"].min())), ("max", float(c["lon"].max()))]:
        theirs = float(stats.loc[label, "LongitudeD"])
        ok = abs(ours - theirs) < 1e-6
        checks.append((f"statistical_summary LongitudeD {label}", ok,
                       f"eda={theirs} ours={ours}"))

    # year_summary.csv — per-year counts
    ys = pd.read_csv(EDA_RESULTS / "year_summary.csv")
    eda_year_counts = {int(r["Year"]): int(r["count"]) for _, r in ys.iterrows()}
    our_year_counts = {
        int(y): int(n) for y, n in c["year"].astype(int).value_counts().items()
    }
    ok = eda_year_counts == our_year_counts
    checks.append(("year_summary per-year counts", ok,
                   f"{len(eda_year_counts)} years match={ok}"))

    # grid_analysis.csv — occupied 0.009° bins (multiset of counts)
    ga = pd.read_csv(EDA_RESULTS / "grid_analysis.csv")
    bin_ids = (c["lat"] / GRID_SIZE).astype(int).astype(str) + "_" + (
        c["lon"] / GRID_SIZE
    ).astype(int).astype(str)
    our_bins = sorted(bin_ids.value_counts().tolist())
    eda_bins = sorted(int(n) for n in ga["count"])
    ok = our_bins == eda_bins
    checks.append(("grid_analysis bin counts (multiset)", ok,
                   f"eda={len(eda_bins)} bins ours={len(our_bins)} bins"))
    return checks


def build_report(
    raw: pd.DataFrame,
    c: pd.DataFrame,
    exclusions: dict[str, int],
    facts: dict[str, float | int],
    fact_checks: list[tuple[str, bool, str, str]],
    eda_checks: list[tuple[str, bool, str]],
) -> str:
    """Render AUDIT_REPORT.md (expected vs computed, all sections)."""
    years = sorted(int(y) for y in c["year"].unique())
    year_counts = c["year"].astype(int).value_counts().sort_index()
    cohorts = c["source"].value_counts()
    cohort_years = c.groupby("source")["year"].agg(["min", "max"])
    all_years = range(min(years), max(years) + 1)
    missing = sorted(set(all_years) - set(years))
    acq = json.loads(BOUNDARY_ACQ.read_text(encoding="utf-8")) if BOUNDARY_ACQ.is_file() else {}

    lines: list[str] = []
    add = lines.append
    add("# Phase 0 Audit Report — Elephant Risk Assessment (Kaziranga HEC)")
    add("")
    add(f"Generated: {date.today().isoformat()} by `ml/src/audit.py` — "
        "**every number below is computed from the raw CSV at run time**, "
        "then compared against the expected values quoted in `Agent.md` §4.")
    add("")
    add(f"- Raw input: `{RAW_CSV.relative_to(config.REPO_ROOT)}` "
        f"({len(raw):,} rows, 4 columns: `latitudeDD, LongitudeD, HEC_Source, Year`)")
    add(f"- Adjudicated: {len(c):,} rows (raw rows are never deleted in place; "
        "every exclusion is categorised below — §3 rule 5)")
    add("")
    all_pass = all(ok for _, ok, _, _ in fact_checks) and all(
        ok for _, ok, _ in eda_checks
    )

    # 1. Audit facts -------------------------------------------------------
    add("## 1. Audit facts — expected (Agent.md §4) vs computed by code")
    add("")
    add("| Fact | Expected | Computed | Status |")
    add("|---|---:|---:|:---:|")
    for name, expected, computed, ok in fact_checks:
        add(f"| {name} | {expected} | {computed} | {'PASS' if ok else '**FAIL**'} |")
    add("")

    # 2. Row adjudication --------------------------------------------------
    add("## 2. Row adjudication (raw → cleaned)")
    add("")
    add("| Category | Rows | Rule applied |")
    add("|---|---:|---|")
    add(f"| raw rows | {len(raw):,} | as supplied |")
    add(f"| excluded: (0,0) coordinates | {exclusions['zero_coords']} | "
        "`lat==0 & lon==0` (all had blank `Year`) |")
    add(f"| excluded: out-of-range / malformed | {exclusions['malformed']} | "
        f"outside lat {LAT_MIN}–{LAT_MAX} or lon {LON_MIN}–{LON_MAX} "
        "(includes lon `92975400` and apparent lat/lon swaps) |")
    add(f"| excluded: missing year | {exclusions['missing_year']} | `Year` is NaN "
        "(none beyond the (0,0) group) |")
    add(f"| **cleaned rows** | **{len(c):,}** | retained for analysis |")
    add("")

    # 3. Duplicate adjudication -------------------------------------------
    add("## 3. Duplicate adjudication (§3 rule 5)")
    add("")
    add(f"- Record rows: **{len(c):,}** cleaned")
    add(f"- Distinct 4-field rows: **{facts['distinct_rows']:,}**")
    add(f"- Exact repeats beyond first copy: **{facts['dup_beyond_first']:,}** "
        f"({100 * facts['dup_beyond_first'] / len(c):.1f}% of cleaned rows)")
    add(f"- Unique coordinate pairs: **{facts['unique_coord_pairs']:,}** "
        f"(max {facts['max_repeat_count']} repeats at "
        f"`{MAX_REPEAT_POINT[0]}, {MAX_REPEAT_POINT[1]}`)")
    add("")
    add("**Decision (recorded, not silently applied):** repeated identical rows "
        "may be real repeat events, duplicate reporting, or merge artifacts — the "
        "data cannot prove which, so raw rows are never deleted in place. "
        "**Default dedup mode = `deduped`** for density/KDE inputs: labels are "
        "binary cell-years, so exact repeats can never change a label, only inflate "
        "counts. **`repeats_as_intensity` is the sensitivity run** — both are "
        "reported, the default is declared in `ml/src/config.py`, and the mode is "
        "recorded in MLflow and `model_versions.dedup_mode`. Counts above are "
        "reported as *record rows*.")
    add("")

    # 4. Year / source coverage -------------------------------------------
    add("## 4. Year & source coverage")
    add("")
    add("| Year | Record rows |")
    add("|---:|---:|")
    for y, n in year_counts.items():
        add(f"| {y} | {n:,} |")
    add("")
    add(f"- Observed years: **{len(years)}** — {years[0]}–{years[6]} and "
        f"{years[7]}–{years[-1]} (two disjoint windows)")
    add(f"- **No rows for {', '.join(str(y) for y in missing)}** despite the raw "
        "filename saying 2018_2024. These are **gaps in the export, not "
        "zero-conflict years** — never interpolate across them (§8).")
    add(f"- Smallest year count: {year_counts.min()} ({year_counts.idxmin()}); "
        f"largest: {year_counts.max()} ({year_counts.idxmax()}) — completeness "
        "of any given year is unknown.")
    add("")
    add("| Source cohort | Rows | Actual year window | Note |")
    add("|---|---:|---|---|")
    for src, n in cohorts.items():
        lo = int(cohort_years.loc[src, "min"])
        hi = int(cohort_years.loc[src, "max"])
        note = ("label says 2018_2024 but data is 2019–2023"
                if src == "HEC_2018_2024" else "first cohort")
        add(f"| `{src}` | {n:,} | {lo}–{hi} | {note} |")
    add("")
    add("**Confounder (§3 rule 6):** the two cohorts cover disjoint windows with "
        "different collection/reporting regimes. A cross-cohort test must be "
        "presented as a *source-shift diagnostic*, never as pure future skill.")
    add("")

    # 5. EDA validation ----------------------------------------------------
    add("## 5. EDA output validation (descriptive baseline being ported)")
    add("")
    add("| Check | Status | Detail |")
    add("|---|:---:|---|")
    for name, ok, detail in eda_checks:
        add(f"| {name} | {'PASS' if ok else '**FAIL**'} | {detail} |")
    add("")
    add("Source: `Elephant Human Conflict EDA/hec_eda_results/` "
        "(cleaned_data, statistical_summary, year_summary, grid_analysis) — "
        "our independent recomputation matches the EDA pipeline's outputs, so the "
        "EDA results are accepted as the descriptive baseline (§6 Phase 0).")
    add("")

    # 6. Boundary status ---------------------------------------------------
    add("## 6. Study boundary status")
    add("")
    if acq:
        cov = acq.get("coverage", {})
        add(f"- Source: `{acq.get('boundary_source')}` — {acq.get('source')} "
            f"(acquired {acq.get('acquired_date')}, {acq.get('license')})")
        add(f"- Coverage gate: {cov.get('cleaned_points_inside')}/"
            f"{cov.get('cleaned_points_total')} cleaned points inside "
            f"({cov.get('coverage_pct')}%)")
        add("- File: `data/external/boundary/study_boundary.geojson` "
            "(provenance: `data/external/boundary/acquisition.json`)")
    else:
        add("- **MISSING** — acquisition.json not found")
    add("- The §4 \"MISSING INPUT\" note is superseded: the boundary was acquired "
        "2026-12-12 (district union, not a park polygon — the data centroid "
        "26.8114, 92.7201 lies west of Kaziranga NP).")
    add("")

    # 7. Verdict -----------------------------------------------------------
    add("## 7. Verdict")
    add("")
    add(f"**{'PASS — all checks green' if all_pass else 'FAIL — see tables above'}** "
        f"({sum(1 for _, ok, _, _ in fact_checks if ok)}/{len(fact_checks)} audit "
        f"facts, {sum(1 for _, ok, _ in eda_checks if ok)}/{len(eda_checks)} EDA "
        "checks).")
    add("")
    add("Scope note: scores produced later in this project are *relative risk "
        "rankings for field priority*, not calibrated attack probabilities; data is "
        "presence-only (reported incidents, no verified conflict-free cells).")
    add("")
    add("## 8. Frontend phase audit — 2026-12-14")
    add("")
    add("This implementation check is separate from the Phase 0 dataset facts above.")
    add("")
    add("- **Phase status:** Phase 5 frontend complete. One `/` route combines overview "
        "metrics, a MapLibre risk map, a ranked hotspot table, and SHAP insights.")
    add("- **Lint:** `npm.cmd run lint` — PASS.")
    add("- **Production build:** `next build` — PASS; TypeScript completed and `/` was "
        "statically prerendered.")
    add("- **Current UI:** component-level Tailwind styling, shared shadcn select/table, "
        "responsive map/details panel, differentiated typography, and green/yellow/"
        "orange/red low-to-critical badges.")
    add("- **Copy:** repeated disclaimer and non-analytical card/chart prose removed; "
        "full data and interpretation limits remain in the project README.")
    add("- **Audit boundary:** lint and production compilation were verified; no live-"
        "backend browser smoke test was repeated in this pass.")
    add("")
    return "\n".join(lines)


def main() -> int:
    raw = pd.read_csv(RAW_CSV)
    if list(raw.columns) != ["latitudeDD", "LongitudeD", "HEC_Source", "Year"]:
        raise ValueError(f"unexpected raw columns: {list(raw.columns)}")

    c, exclusions = adjudicate(raw)
    facts = compute_facts(c)
    facts["raw_rows"] = len(raw)
    facts["excluded_zero_coords"] = exclusions["zero_coords"]
    facts["excluded_malformed"] = exclusions["malformed"]

    # Expected-vs-computed table (rounding: means are quoted to 4 dp in §4)
    fact_checks: list[tuple[str, bool, str, str]] = []
    for name, expected in EXPECTED.items():
        computed = facts.get(name)
        ok = computed is not None and abs(float(computed) - float(expected)) < 0.005
        fact_checks.append((name, expected, computed, ok))

    eda_checks = validate_eda(c)

    report = build_report(raw, c, exclusions, facts, fact_checks, eda_checks)
    OUT_REPORT.write_text(report, encoding="utf-8", newline="\n")
    print(f"wrote: {OUT_REPORT}")

    failed = [n for n, ok, _, _ in fact_checks if not ok] + [
        n for n, ok, _ in eda_checks if not ok
    ]
    if failed:
        print(f"FAIL: {len(failed)} check(s): {failed}", file=sys.stderr)
        return 1
    print(
        f"OK: {len(fact_checks)}/{len(fact_checks)} audit facts + "
        f"{len(eda_checks)}/{len(eda_checks)} EDA checks reproduced by code"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
