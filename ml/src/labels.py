"""Phase 1 task 4 — labels: presence–background labelling (Agent.md §4).

Adds the ``label`` column to ``data/processed/features.parquet``:

  - **label = 1** — presence: the cell-year contains >= 1 adjudicated
    conflict record. Dedup mode does not change presence (a cell with
    repeated records still has >= 1 record); ``config.DEDUP_MODE`` is
    recorded alongside anyway, per §4.
  - **label = 0** — background / pseudo-absence: sampled cell-years.
  - **label = pd.NA** — everything else. Unlabeled rows are simply not
    used for training — they are NOT negatives.

Background rule (§4): for each target year Y, candidates are grid cells
that (a) have no presence in Y and (b) lie OUTSIDE a 5 km buffer
(centroid distance, UTM 46N) of every adjudicated event with
``year < Y`` — strictly before Y, never Y itself or later. The count is
matched to that year's positives and sampled with ``config.RANDOM_SEED``
in ascending year order (deterministic).

Why this satisfies the per-split rule of §4 ("never from validation/test-
year events"): training years (2004–2010, 2019–2021) are the earliest
years, so their buffers contain training-year events only; validate (2022)
buffers contain train events only; test (2023) buffers contain events
strictly before 2023 — never 2023 itself. No split's background ever uses
events from its own year or later. For production scoring this is exactly
the §4 rule: "the buffer uses events strictly before the scored year".

Background cells are **never "verified negatives"** — the data is
presence-only and background cells are sampled pseudo-absences from the
accessible bbox. Do not rename them in code, docs or UI.

Idempotent: re-running replaces the ``label`` column.

Run from the repo root::

    python ml/src/labels.py
"""
from __future__ import annotations

import json
from datetime import date

import geopandas as gpd
import h3
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import config  # ml/src/ on sys.path when run as a script

FEATURES_PQ = config.PROCESSED_DIR / "features.parquet"
GRID_PQ = config.PROCESSED_DIR / "grid.parquet"
EVENTS_PQ = config.PROCESSED_DIR / "conflict_points.parquet"
LOG_JSON = config.PROCESSED_DIR / "labels_log.json"

BACKGROUND_BUFFER_KM = 5.0  # §4: background outside a 5 km buffer of past presences


def main() -> int:
    feats = pd.read_parquet(FEATURES_PQ)
    if "label" in feats.columns:
        feats = feats.drop(columns=["label"])  # idempotent re-run
    grid = pd.read_parquet(GRID_PQ)
    events = pd.read_parquet(EVENTS_PQ)

    cell_ids = grid["cell_id"].tolist()
    cell_idx = {c: i for i, c in enumerate(cell_ids)}
    n_cells = len(cell_ids)

    # Hex centroids in UTM 46N — same frame as events.utm_x/utm_y (§3 rule 1)
    pts = gpd.GeoSeries(
        gpd.points_from_xy(grid["centroid_lon"], grid["centroid_lat"]),
        crs="EPSG:4326",
    ).to_crs(epsg=config.UTM_EPSG)
    xy = np.column_stack([pts.x.to_numpy(), pts.y.to_numpy()])

    # Events -> cells -> presence pairs (cell, year). features.py already
    # asserts every event falls inside the grid.
    ev = events.copy()
    ev["cell_id"] = [
        h3.latlng_to_cell(lat, lon, config.H3_RESOLUTION)
        for lat, lon in zip(ev["lat"], ev["lon"])
    ]
    unknown = set(ev["cell_id"]) - set(cell_ids)
    if unknown:
        raise SystemExit(f"FAIL: {len(unknown)} event cell(s) not in grid")
    presence = ev[["cell_id", "year"]].drop_duplicates()
    pos_by_year = {
        int(y): set(g["cell_id"]) for y, g in presence.groupby("year")
    }

    years = sorted(int(y) for y in feats["year"].unique())
    if sorted(pos_by_year) != years:
        raise SystemExit(
            f"FAIL: presence years {sorted(pos_by_year)} != feature years {years}"
        )

    # Sample background per year (ascending, fixed seed -> deterministic)
    rng = np.random.default_rng(config.RANDOM_SEED)
    bg_by_year: dict[int, set[str]] = {}
    year_info: dict[str, dict[str, int]] = {}
    for y in years:
        pos = pos_by_year[y]
        past = ev[ev["year"] < y]  # STRICTLY before Y — the leakage guard (§3 rule 3)
        if len(past):
            dist, _ = cKDTree(
                past[["utm_x", "utm_y"]].to_numpy(dtype=float)
            ).query(xy, k=1)
            in_buffer = dist <= BACKGROUND_BUFFER_KM * 1000.0
        else:
            in_buffer = np.zeros(n_cells, dtype=bool)  # 2004: no past events
        pos_flags = np.zeros(n_cells, dtype=bool)
        for c in pos:
            pos_flags[cell_idx[c]] = True
        eligible = np.flatnonzero(~in_buffer & ~pos_flags)
        if len(eligible) < len(pos):
            raise SystemExit(
                f"FAIL: {y}: only {len(eligible)} eligible background cells "
                f"for {len(pos)} positives (5 km buffer too large?)"
            )
        pick = rng.choice(eligible, size=len(pos), replace=False)
        bg_by_year[y] = {cell_ids[i] for i in pick}
        year_info[str(y)] = {
            "positives": len(pos),
            "background": len(pick),
            "eligible_cells": int(len(eligible)),
            "buffer_events": int(len(past)),
        }

    # Assign labels: 1 / 0 / pd.NA (unlabeled — never called negatives)
    pos_pairs = {(c, y) for y, cs in pos_by_year.items() for c in cs}
    bg_pairs = {(c, y) for y, cs in bg_by_year.items() for c in cs}
    if pos_pairs & bg_pairs:  # impossible by construction — guard anyway
        raise SystemExit("FAIL: a cell-year is both presence and background")
    mi = pd.MultiIndex.from_frame(feats[["cell_id", "year"]])
    label = pd.Series(pd.NA, index=feats.index, dtype="Int8")
    label[mi.isin(list(pos_pairs))] = 1
    label[mi.isin(list(bg_pairs))] = 0
    feats["label"] = label

    # Sanity (§4): labeled rows == 2 x presence pairs, per-year counts match
    n_pos = len(pos_pairs)
    n_bg = len(bg_pairs)
    n_labeled = int(feats["label"].notna().sum())
    if n_pos != n_bg or n_labeled != 2 * n_pos:
        raise SystemExit(
            f"FAIL: pos={n_pos} bg={n_bg} labeled={n_labeled} "
            f"(expected labeled == 2 x pos)"
        )
    feats.to_parquet(FEATURES_PQ, index=False)

    log = {
        "date": date.today().isoformat(),
        "seed": config.RANDOM_SEED,
        "dedup_mode": config.DEDUP_MODE,
        "background_buffer_km": BACKGROUND_BUFFER_KM,
        "background_rule": (
            "centroid > 5 km from every event with year < target year; "
            "count matched to positives per year; ascending years, fixed seed"
        ),
        "never_verified_negatives": True,
        "unlabeled_rows_are_not_negatives": True,
        "years": year_info,
        "presence_pairs": n_pos,
        "background_pairs": n_bg,
        "labeled_rows": n_labeled,
        "unlabeled_rows": int(len(feats) - n_labeled),
        "total_rows": int(len(feats)),
        "output": str(FEATURES_PQ.relative_to(config.REPO_ROOT)),
    }
    LOG_JSON.write_text(json.dumps(log, indent=2), encoding="utf-8", newline="\n")

    print("labels (presence-background)")
    print(f"  {'year':>6} {'positives':>9} {'background':>10} "
          f"{'eligible':>9} {'buffer events':>13}")
    for y in years:
        i = year_info[str(y)]
        print(f"  {y:>6} {i['positives']:>9} {i['background']:>10} "
              f"{i['eligible_cells']:>9} {i['buffer_events']:>13}")
    print(f"  presence pairs      : {n_pos:,}")
    print(f"  background pairs    : {n_bg:,} (never 'verified negatives')")
    print(f"  labeled rows        : {n_labeled:,} "
          f"(unlabeled: {len(feats) - n_labeled:,} of {len(feats):,})")
    print(f"  wrote: {FEATURES_PQ}")
    print(f"  wrote: {LOG_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
