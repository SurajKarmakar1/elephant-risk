"""Phase 3 verification — the §6 "Done when" gate, checked by code.

Checks (all must PASS or the script exits non-zero):

  1. GeoJSON: one ``risk_{year}.geojson`` per observed year (12), each a
     FeatureCollection of all 12,115 grid cells.
  2. Every feature carries the §4 properties (cell_id, year, risk_score,
     risk_level, boundary, top_factors); ``boundary`` equals
     config.BOUNDARY_SOURCE on ALL features; risk_level matches the config
     thresholds; coordinates are a closed Polygon with (lng, lat) order
     (a lat/lng swap lands outside the padded bbox and fails); GeoJSON
     score/level/top_factors equal the DB row (full file↔DB parity).
  3. DB: risk_cells = 145,380 rows (12,115 cells x 12 years);
     model_versions.feature_order_json == train_summary feature_order;
     dedup_mode == config.DEDUP_MODE; artifact_path exists.
  4. SHAP: every row's shap_json is the full 9-entry canonical list;
     top_factors_json == top-3 by |contribution| recomputed from the
     stored list; additivity sigmoid(base + sum) == risk_score within
     rounding tolerance; stored ``value`` matches features.parquet on a
     deterministic 1,000-row sample.
  5. Spot-check of 3 known conflict locations (max-repeat 26.847492,
     92.746609 + first row + northernmost, same spots as Phase 1): the
     cell's 2023 score sits in the TOP QUARTILE of all 2023 scores and
     its risk_level is high/critical.

Run from the repo root::

    python ml/src/verify_phase3.py
"""
from __future__ import annotations

import json
import sqlite3

import h3
import lightgbm as lgb
import numpy as np
import pandas as pd

import config  # ml/src/ on sys.path when run as a script
from explain import compute_shap
from verify_phase1 import spot_points

REQUIRED_PROPS = ("cell_id", "year", "risk_score", "risk_level",
                  "boundary", "top_factors")
SPOT_MIN_PERCENTILE = 75.0     # top quartile of all 2023 scores
SPOT_MIN_LEVEL = ("high", "critical")
ADDITIVITY_TOL = 1e-4          # rounding: 9 x 5dp contributions + 6dp score
BBOX_PAD_DEG = 0.05            # lat/lng-swap catcher (hex radius ~0.005 deg)
VALUE_SAMPLE = 1_000

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}"
          + (f" — {detail}" if detail else ""))
    if not ok:
        FAILURES.append(name)


def main() -> int:
    print("Phase 3 verification")
    summary = json.loads(
        (config.ML_MODELS_DIR / "train_summary.json").read_text(encoding="utf-8")
    )
    feature_order: list[str] = summary["feature_order"]
    years = sorted(int(y) for y in pd.read_parquet(
        config.PROCESSED_DIR / "features.parquet", columns=["year"]
    )["year"].unique())

    con = sqlite3.connect(config.DB_PATH)

    # --- 3a. DB row counts + model_versions contract -----------------------
    n_rows, n_cells, n_years = con.execute(
        "SELECT COUNT(*), COUNT(DISTINCT cell_id), COUNT(DISTINCT year) "
        "FROM risk_cells"
    ).fetchone()
    expect = 12115 * len(years)
    check("risk_cells rows == cells x years",
          n_rows == expect, f"{n_rows:,} == 12,115 x {len(years)}")
    check("risk_cells distinct cells/years", n_cells == 12115
          and n_years == len(years), f"{n_cells:,} cells, {n_years} years")

    mv = con.execute(
        "SELECT name, dedup_mode, feature_order_json, artifact_path "
        "FROM model_versions ORDER BY id DESC LIMIT 1"
    ).fetchone()
    check("model_versions.feature_order_json == train_summary",
          mv is not None and json.loads(mv[2]) == feature_order)
    check("model_versions.dedup_mode == config", mv is not None
          and mv[1] == config.DEDUP_MODE, f"{mv[1] if mv else None}")
    check("model_versions.artifact_path exists",
          mv is not None and (config.REPO_ROOT / mv[3]).is_file(),
          mv[3] if mv else "")

    # --- DB lookup for full file parity (shap_json read separately) --------
    db = {
        (c, y): (rs, rl, json.loads(tf))
        for c, y, rs, rl, tf in con.execute(
            "SELECT cell_id, year, risk_score, risk_level, top_factors_json "
            "FROM risk_cells"
        )
    }
    check("DB key count == expected", len(db) == expect, f"{len(db):,}")

    # --- 1/2. GeoJSON files + every feature -------------------------------
    grid_cells = set(pd.read_parquet(
        config.PROCESSED_DIR / "grid.parquet", columns=["cell_id"]
    )["cell_id"])
    lon_pad = (config.STUDY_BBOX.lon_min - BBOX_PAD_DEG,
               config.STUDY_BBOX.lon_max + BBOX_PAD_DEG)
    lat_pad = (config.STUDY_BBOX.lat_min - BBOX_PAD_DEG,
               config.STUDY_BBOX.lat_max + BBOX_PAD_DEG)

    missing_files = [y for y in years
                     if not (config.PREDICTIONS_DIR / f"risk_{y}.geojson").is_file()]
    check(f"GeoJSON exists for all {len(years)} observed years",
          not missing_files, f"missing={missing_files}")

    n_feat_total = 0
    bad_props = bad_boundary = bad_level = bad_ring = bad_parity = 0
    seen_keys: set[tuple[str, int]] = set()
    for year in years:
        path = config.PREDICTIONS_DIR / f"risk_{year}.geojson"
        if not path.is_file():
            continue
        fc = json.loads(path.read_text(encoding="utf-8"))
        feats = fc.get("features", [])
        if fc.get("type") != "FeatureCollection" or len(feats) != 12115:
            check(f"{path.name} is FeatureCollection of 12,115", False,
                  f"type={fc.get('type')} n={len(feats)}")
            continue
        for f in feats:
            p = f.get("properties", {})
            n_feat_total += 1
            if any(k not in p for k in REQUIRED_PROPS):
                bad_props += 1
                continue
            if p["boundary"] != config.BOUNDARY_SOURCE:
                bad_boundary += 1
            if p["year"] != year or config.risk_level(p["risk_score"]) != p["risk_level"]:
                bad_level += 1
            ring = f["geometry"]["coordinates"][0]
            ok_ring = (f["geometry"]["type"] == "Polygon"
                       and len(ring) >= 4 and ring[0] == ring[-1]
                       and all(lon_pad[0] <= x <= lon_pad[1]
                               and lat_pad[0] <= y <= lat_pad[1]
                               for x, y in ring))
            if not ok_ring:
                bad_ring += 1
            key = (p["cell_id"], year)
            seen_keys.add(key)
            row = db.get(key)
            if (row is None or row[0] != p["risk_score"]
                    or row[1] != p["risk_level"] or row[2] != p["top_factors"]):
                bad_parity += 1

    check("all features carry required properties", bad_props == 0,
          f"{n_feat_total:,} features scanned, bad={bad_props}")
    check("boundary property == config.BOUNDARY_SOURCE on EVERY feature",
          bad_boundary == 0, f"bad={bad_boundary}")
    check("risk_level matches config thresholds + year matches file",
          bad_level == 0, f"bad={bad_level}")
    check("closed Polygon, (lng,lat) order inside padded bbox",
          bad_ring == 0, f"bad={bad_ring} (pad {BBOX_PAD_DEG} deg)")
    check("GeoJSON == DB (score/level/top_factors, full parity)",
          bad_parity == 0, f"bad={bad_parity}")
    check("GeoJSON covers every DB key",
          seen_keys == set(db), f"missing={len(set(db) - seen_keys)}, "
          f"extra={len(seen_keys - set(db))}")

    # --- 4. SHAP integrity (every row) -------------------------------------
    feats_df = pd.read_parquet(config.PROCESSED_DIR / "features.parquet")
    feats_idx = feats_df.set_index(["cell_id", "year"])
    booster = lgb.Booster(
        model_file=str(config.ML_MODELS_DIR / "lgbm_latest.txt")
    )
    first_key = next(iter(db))
    one = feats_idx.loc[[first_key]][feature_order]
    _, _, base = compute_shap(booster, one, feature_order)

    bad_entries = bad_top = bad_add = bad_value = 0
    max_add_err = 0.0
    rng = np.random.default_rng(config.RANDOM_SEED)
    keys_list = list(db.keys())
    sample_idx = rng.choice(len(keys_list),
                            size=min(VALUE_SAMPLE, len(keys_list)),
                            replace=False)
    sample_keys = {keys_list[i] for i in sample_idx}
    cur = con.execute(
        "SELECT cell_id, year, risk_score, shap_json, top_factors_json "
        "FROM risk_cells"
    )
    for cell_id, year, score, shap_s, top_s in cur:
        entries = json.loads(shap_s)
        if (len(entries) != len(feature_order)
                or [e["feature"] for e in entries] != feature_order):
            bad_entries += 1
            continue
        top = json.loads(top_s)
        want = [e["feature"] for e in sorted(
            entries, key=lambda e: (-abs(e["contribution"]),
                                    feature_order.index(e["feature"]))
        )[:3]]
        if top != want:
            bad_top += 1
        err = abs(1.0 / (1.0 + np.exp(-(base + sum(
            e["contribution"] for e in entries)))) - score)
        max_add_err = max(max_add_err, err)
        if err > ADDITIVITY_TOL:
            bad_add += 1
        if (cell_id, year) in sample_keys:
            row = feats_idx.loc[[(cell_id, year)]]
            stored = [e["value"] for e in entries]
            expect_v = [round(float(row[f].iloc[0]), 4) for f in feature_order]
            if stored != expect_v:
                bad_value += 1
    con.close()

    n = len(db)
    check("shap_json = full 9-entry canonical list (every row)",
          bad_entries == 0, f"bad={bad_entries:,}/{n:,}")
    check("top_factors_json == top-3 by |contribution| (every row)",
          bad_top == 0, f"bad={bad_top:,}/{n:,}")
    check("SHAP additivity sigmoid(base+sum) == risk_score",
          bad_add == 0, f"max_err={max_add_err:.2e} <= {ADDITIVITY_TOL}")
    check(f"shap value == features.parquet ({VALUE_SAMPLE}-row sample)",
          bad_value == 0, f"bad={bad_value}")

    # --- 5. Spot-check 3 known conflict locations --------------------------
    events = pd.read_parquet(config.PROCESSED_DIR / "conflict_points.parquet")
    scores_2023 = np.array([v[0] for k, v in db.items() if k[1] == 2023])
    for name, lat, lon in spot_points(events):
        cell = h3.latlng_to_cell(lat, lon, config.H3_RESOLUTION)
        row = db.get((cell, 2023))
        if row is None:
            check(f"spot '{name}' in risk_cells 2023", False, cell)
            continue
        pct = float((scores_2023 < row[0]).mean() * 100)
        check(f"spot '{name}' elevated in 2023",
              pct >= SPOT_MIN_PERCENTILE and row[1] in SPOT_MIN_LEVEL,
              f"score={row[0]:.3f} pctile={pct:.1f}% level={row[1]} "
              f"(need >= {SPOT_MIN_PERCENTILE:.0f}% & {'/'.join(SPOT_MIN_LEVEL)})")

    print()
    if FAILURES:
        print(f"FAIL: {len(FAILURES)} check(s) failed: {FAILURES}")
        return 1
    print("OK: Phase 3 Done-when checks all PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
