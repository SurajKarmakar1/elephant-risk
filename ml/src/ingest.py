"""Phase 1 task 1 — ingest: canonical rename + adjudication log (Agent.md §4).

Reads the raw conflict CSV and applies the documented cleaning rules (the same
ones `audit.py` reproduces against §4). Raw rows are NEVER modified in place —
every exclusion is categorised and counted (§3 rule 5).

Outputs:
  data/raw/conflict_points_raw.parquet     raw-preserving copy (all 5,116 rows,
                                            original column names)
  data/processed/conflict_points.parquet   adjudicated table: canonical names
                                            (lat, lon, source, year) + UTM 46N
                                            (utm_x, utm_y) + in_bbox flag
  data/processed/ingest_log.json            machine-readable adjudication log
  data/elephant.db conflict_events          same adjudicated rows (§4: utm_x/
                                            utm_y computed at ingest so backend
                                            consumers never project)

Dedup: NOT applied here — all adjudicated record rows are kept; the density
stage (`features.py`) applies `config.DEDUP_MODE` (§3 rule 5).

Run from the repo root::

    python ml/src/ingest.py
"""
from __future__ import annotations

import json
import sqlite3
import sys
from datetime import date
from pathlib import Path

import geopandas as gpd
import pandas as pd

import config  # ml/src/ on sys.path when run as a script

RAW_CSV = (
    config.REPO_ROOT
    / "Elephant Human Conflict EDA"
    / "HEC_2018_2024_combined.csv"
)
RAW_OUT = config.RAW_DIR / "conflict_points_raw.parquet"
ADJ_OUT = config.PROCESSED_DIR / "conflict_points.parquet"
LOG_OUT = config.PROCESSED_DIR / "ingest_log.json"

# Canonical internal names (Agent.md §4 raw CSV contract)
RENAME = {
    "latitudeDD": "lat",
    "LongitudeD": "lon",
    "HEC_Source": "source",
    "Year": "year",
}
# Same bounds EDA.py used and audit.py validates against (Phase 0).
LAT_MIN, LAT_MAX = 26.0, 27.5
LON_MIN, LON_MAX = 92.0, 94.0


def adjudicate(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Categorise every exclusion, return (adjudicated, exclusion counts).

    Priority order ensures each excluded row is counted exactly once:
    (0,0) coords -> out-of-range/malformed -> missing year.
    """
    df = raw.rename(columns=RENAME).copy()
    zero = (df["lat"] == 0) & (df["lon"] == 0)
    out_of_range = ~df["lat"].between(LAT_MIN, LAT_MAX) | ~df["lon"].between(
        LON_MIN, LON_MAX
    )
    missing_year = df["year"].isna()

    cat = pd.Series("kept", index=df.index, dtype="object")
    cat[missing_year & ~zero & ~out_of_range] = "missing_year"
    cat[out_of_range & ~zero] = "malformed"
    cat[zero] = "zero_coords"

    counts = {
        "zero_coords": int((cat == "zero_coords").sum()),
        "malformed": int((cat == "malformed").sum()),
        "missing_year": int((cat == "missing_year").sum()),
    }
    return df[cat == "kept"].copy(), counts


def add_utm(df: pd.DataFrame) -> pd.DataFrame:
    """Add EPSG:32646 coordinates (§3 rule 1 — computed at ingest, §4)."""
    pts = gpd.GeoSeries(
        gpd.points_from_xy(df["lon"], df["lat"]), crs="EPSG:4326"
    ).to_crs(epsg=config.UTM_EPSG)
    out = df.copy()
    out["utm_x"] = pts.x.to_numpy()
    out["utm_y"] = pts.y.to_numpy()
    return out


def flag_bbox(df: pd.DataFrame) -> pd.DataFrame:
    """Flag rows outside the configured study bbox (§4 ingest contract)."""
    b = config.STUDY_BBOX
    out = df.copy()
    out["in_bbox"] = (
        df["lat"].between(b.lat_min, b.lat_max)
        & df["lon"].between(b.lon_min, b.lon_max)
    )
    return out


def write_db(df: pd.DataFrame) -> int:
    """Write adjudicated rows to conflict_events (idempotent full refresh)."""
    config.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(config.DB_PATH)
    try:
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS conflict_events (
                id INTEGER PRIMARY KEY,
                lat REAL NOT NULL,
                lon REAL NOT NULL,
                year INTEGER NOT NULL,
                source TEXT,
                attrs_json TEXT,
                utm_x REAL,
                utm_y REAL
            )
            """
        )
        con.execute("DELETE FROM conflict_events")
        rows = [
            (float(r.lat), float(r.lon), int(r.year), str(r.source),
             "{}", float(r.utm_x), float(r.utm_y))
            for r in df.itertuples(index=False)
        ]
        con.executemany(
            "INSERT INTO conflict_events "
            "(lat, lon, year, source, attrs_json, utm_x, utm_y) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        con.commit()
        return len(rows)
    finally:
        con.close()


def main() -> int:
    raw = pd.read_csv(RAW_CSV)
    if list(raw.columns) != list(RENAME):
        print(f"FAIL: unexpected columns {list(raw.columns)}", file=sys.stderr)
        return 1

    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Raw-preserving copy — all rows, original names (§3 rule 5)
    raw.to_parquet(RAW_OUT, index=False)

    # 2. Adjudication
    adj, exclusions = adjudicate(raw)
    adj = flag_bbox(add_utm(adj))
    adj = adj.reset_index(drop=True)
    adj.to_parquet(ADJ_OUT, index=False)

    # 3. DB (§4 — utm computed at ingest)
    n_db = write_db(adj)

    # 4. Adjudication log (§3 rule 5 — every exclusion logged)
    log = {
        "date": date.today().isoformat(),
        "source_csv": str(RAW_CSV.relative_to(config.REPO_ROOT)),
        "rows_raw": len(raw),
        "rows_adjudicated": len(adj),
        "exclusions": exclusions,
        "excluded_total": sum(exclusions.values()),
        "outside_study_bbox": int((~adj["in_bbox"]).sum()),
        "dedup_mode_applied": None,  # dedup happens at the density stage
        "dedup_mode_configured": config.DEDUP_MODE,
        "outputs": {
            "raw_parquet": str(RAW_OUT.relative_to(config.REPO_ROOT)),
            "adjudicated_parquet": str(ADJ_OUT.relative_to(config.REPO_ROOT)),
            "db_table": "conflict_events (data/elephant.db)",
        },
        "conflict_events_rows": n_db,
    }
    LOG_OUT.write_text(json.dumps(log, indent=2), encoding="utf-8", newline="\n")

    # 5. Console log
    print("ingest adjudication log")
    print(f"  raw rows           : {len(raw):,}")
    for k, v in exclusions.items():
        print(f"  excluded {k:<12}: {v}")
    print(f"  excluded total     : {sum(exclusions.values())}")
    print(f"  adjudicated rows   : {len(adj):,}")
    print(f"  outside bbox       : {int((~adj['in_bbox']).sum())} (flag only)")
    print(f"  conflict_events    : {n_db:,} rows -> {config.DB_PATH.name}")
    print(f"  wrote: {RAW_OUT}")
    print(f"  wrote: {ADJ_OUT}")
    print(f"  wrote: {LOG_OUT}")
    if int((~adj["in_bbox"]).sum()):
        print("  NOTE: rows outside bbox flagged, not dropped", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
