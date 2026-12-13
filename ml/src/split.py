"""Phase 1 task 5 — split: spatial blocks + temporal split (Agent.md §4).

Writes ``data/processed/splits.parquet`` — one row per (cell_id, year) with:

  - ``spatial_block``: the cell's H3 res-4 parent (~5,700 km² blocks at res 8
    -> coarse blocks for spatial-block CV, §3 rule 6 / Phase 2). Block id is
    derived from ``cell_id`` only, so it is stable across runs.
  - ``split``: the TEMPORAL split (§4 / Phase 1 plan):
        train     = 2004–2010 and 2019–2021
        validate  = 2022   (early stopping in Phase 2)
        test      = 2023   (FINAL test — untouched until model decisions
                            are frozen; Phase 2 never reads it for choices)

The 2011–2018 gap years simply do not appear (gaps are export gaps, never
interpolated — §8). Rows exist for every bbox cell x observed year, so the
table joins 1:1 onto ``features.parquet``; labels are read only for reporting.

Run from the repo root::

    python ml/src/split.py
"""
from __future__ import annotations

import json
from datetime import date

import h3
import pandas as pd

import config  # ml/src/ on sys.path when run as a script

FEATURES_PQ = config.PROCESSED_DIR / "features.parquet"
OUT_PQ = config.PROCESSED_DIR / "splits.parquet"
LOG_JSON = config.PROCESSED_DIR / "splits_log.json"

# Temporal split (frozen — changing these changes every downstream metric)
TRAIN_YEARS = (2004, 2005, 2006, 2007, 2008, 2009, 2010, 2019, 2020, 2021)
VALIDATE_YEARS = (2022,)
TEST_YEARS = (2023,)
SPATIAL_BLOCK_RES = 4  # H3 parent of the res-8 modelling cells


def split_of(year: int) -> str:
    if year in TRAIN_YEARS:
        return "train"
    if year in VALIDATE_YEARS:
        return "validate"
    if year in TEST_YEARS:
        return "test"
    raise ValueError(f"year {year} is not covered by the temporal split")


def main() -> int:
    feats = pd.read_parquet(FEATURES_PQ, columns=["cell_id", "year", "label"])

    blocks = [
        h3.cell_to_parent(c, SPATIAL_BLOCK_RES) for c in feats["cell_id"]
    ]
    splits = pd.DataFrame(
        {
            "cell_id": feats["cell_id"].to_numpy(),
            "year": feats["year"].to_numpy(),
            "spatial_block": blocks,
            "split": [split_of(int(y)) for y in feats["year"]],
        }
    )

    # Sanity: no year outside the three buckets, 1:1 with features.parquet
    if len(splits) != len(feats):
        raise SystemExit("FAIL: split row count != features row count")
    if set(splits["split"]) != {"train", "validate", "test"}:
        raise SystemExit(f"FAIL: unexpected split set {set(splits['split'])}")

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    splits.to_parquet(OUT_PQ, index=False)

    n_blocks = splits["spatial_block"].nunique()
    print("split (temporal + spatial block)")
    print(f"  {'split':>9} {'rows':>8} {'labeled':>8} {'years':>20} {'blocks':>7}")
    for name in ("train", "validate", "test"):
        g = splits[splits["split"] == name]
        years = sorted(int(y) for y in g["year"].unique())
        labeled = int(feats.loc[g.index, "label"].notna().sum())
        yr_str = ("2004-2010,2019-2021" if name == "train"
                  else str(years[0]))
        print(f"  {name:>9} {len(g):>8,} {labeled:>8,} {yr_str:>20} "
              f"{g['spatial_block'].nunique():>7}")
    print(f"  total blocks: {n_blocks:,} (H3 res-{SPATIAL_BLOCK_RES})")
    print(f"  train years : {list(TRAIN_YEARS)}")
    print(f"  validate    : {list(VALIDATE_YEARS)}  (early stopping)")
    print(f"  test        : {list(TEST_YEARS)}  "
          "(FINAL — untouched until decisions frozen)")
    print(f"  wrote: {OUT_PQ}")

    log = {
        "date": date.today().isoformat(),
        "temporal": {
            "train": list(TRAIN_YEARS),
            "validate": list(VALIDATE_YEARS),
            "test": list(TEST_YEARS),
        },
        "spatial_block_res": SPATIAL_BLOCK_RES,
        "n_spatial_blocks": int(n_blocks),
        "rows": int(len(splits)),
        "labeled_rows": int(feats["label"].notna().sum()),
        "output": str(OUT_PQ.relative_to(config.REPO_ROOT)),
    }
    LOG_JSON.write_text(json.dumps(log, indent=2), encoding="utf-8", newline="\n")
    print(f"  wrote: {LOG_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
