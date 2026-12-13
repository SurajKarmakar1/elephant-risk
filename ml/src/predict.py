"""Phase 3 task 1 — predict: score the full grid for every observed year.

ONE command produces everything Phase 4+ consumes::

    python ml/src/predict.py

Steps:

  1. Create ``risk_cells`` / ``model_versions`` (+ index) if missing (§4).
  2. Register (upsert, keyed by name) the model version — carries the CANONICAL
     ``feature_order_json`` from ``train_summary.json``; the backend /predict
     fallback must read feature order from HERE, never re-declare it (§5).
  3. Score all 12,115 cells x 12 observed years (145,380 rows) with the frozen
     booster (``num_iteration = best_iteration``) → ``risk_score`` and
     ``risk_level`` via ``config.risk_level`` (thresholds defined ONCE).
  4. SHAP attributions via ``explain.compute_shap`` → full
     ``shap_json`` + top-3 ``top_factors_json`` per row.
  5. Write ``data/predictions/risk_{year}.geojson`` — hex polygons from
     ``h3.cell_to_boundary`` (lat,lng swapped to GeoJSON lng,lat, ring
     closed), properties: cell_id, year, risk_score, risk_level,
     boundary (= config.BOUNDARY_SOURCE), top_factors.
  6. Upsert ``risk_cells`` (INSERT … ON CONFLICT DO UPDATE ⇒ idempotent).

Scores are RELATIVE ranking values (§4) — never calibrated attack
probabilities; every GeoJSON feature carries the ``boundary`` property so the
provisional/authoritative boundary status stays visible on the map.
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

SUMMARY_PATH = config.ML_MODELS_DIR / "train_summary.json"
MODEL_PATH = config.ML_MODELS_DIR / "lgbm_latest.txt"
MODEL_NAME = "lgbm_latest"
INSERT_CHUNK = 10_000

DDL = """
CREATE TABLE IF NOT EXISTS model_versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    trained_at TEXT,
    dedup_mode TEXT,
    metrics_json TEXT,
    artifact_path TEXT,
    feature_order_json TEXT
);
CREATE TABLE IF NOT EXISTS risk_cells (
    cell_id TEXT NOT NULL,
    year INTEGER NOT NULL,
    model_version INTEGER NOT NULL,
    geom_geojson TEXT NOT NULL,
    risk_score REAL NOT NULL,
    risk_level TEXT NOT NULL,
    top_factors_json TEXT,
    shap_json TEXT,
    PRIMARY KEY (cell_id, year, model_version)
);
CREATE INDEX IF NOT EXISTS ix_risk_cells_year_level
    ON risk_cells (year, risk_level);
"""


def hex_ring(cell_id: str, ndigits: int = 6) -> list[list[float]]:
    """H3 cell boundary as a CLOSED GeoJSON ring [[lng, lat], ...].

    h3 v4 ``cell_to_boundary`` returns (lat, lng) pairs — swap them.
    """
    ring = [
        [round(lng, ndigits), round(lat, ndigits)]
        for lat, lng in h3.cell_to_boundary(cell_id)
    ]
    ring.append(ring[0])  # LinearRing must be closed
    return ring


def register_model_version(con: sqlite3.Connection, summary: dict) -> int:
    """Upsert the model_versions row; return its id (risk_cells FK)."""
    metrics = {
        "best_iteration": summary["best_iteration"],
        "metrics": summary["metrics"],
        "rows": summary["rows"],
        "spatial_block_cv": {
            k: v for k, v in summary["spatial_block_cv"].items()
            if k != "folds" and k != "skipped"
        },
    }
    con.execute(
        """INSERT INTO model_versions
           (name, trained_at, dedup_mode, metrics_json, artifact_path,
            feature_order_json)
           VALUES (?, ?, ?, ?, ?, ?)
           ON CONFLICT(name) DO UPDATE SET
             trained_at=excluded.trained_at,
             dedup_mode=excluded.dedup_mode,
             metrics_json=excluded.metrics_json,
             artifact_path=excluded.artifact_path,
             feature_order_json=excluded.feature_order_json""",
        (
            MODEL_NAME,
            summary["date"],
            summary["dedup_mode"],
            json.dumps(metrics, default=float),
            str(MODEL_PATH.relative_to(config.REPO_ROOT)).replace("\\", "/"),
            json.dumps(summary["feature_order"]),
        ),
    )
    con.commit()
    (vid,) = con.execute(
        "SELECT id FROM model_versions WHERE name=?", (MODEL_NAME,)
    ).fetchone()
    return int(vid)


def main() -> int:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    feature_order: list[str] = summary["feature_order"]
    best_iter: int = int(summary["best_iteration"])
    booster = lgb.Booster(model_file=str(MODEL_PATH))

    # --- 1/2. tables + model version --------------------------------------
    config.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(config.DB_PATH)
    con.executescript(DDL)
    vid = register_model_version(con, summary)

    # --- 3. score full grid x observed years ------------------------------
    feats = pd.read_parquet(config.PROCESSED_DIR / "features.parquet")
    df = feats[["cell_id", "year", *feature_order]].copy()
    raw = booster.predict(df[feature_order], num_iteration=best_iter)
    df["risk_score"] = np.round(np.asarray(raw, dtype=float), 6)
    df["risk_level"] = [config.risk_level(s) for s in df["risk_score"]]

    # --- 4. SHAP (full list + top-3 per row) ------------------------------
    shap_json, top_factors, base = compute_shap(
        booster, df[feature_order], feature_order
    )
    df["shap_json"] = shap_json
    df["top_factors_json"] = [json.dumps(t) for t in top_factors]

    # --- 5. GeoJSON per year ----------------------------------------------
    rings = {c: hex_ring(c) for c in sorted(df["cell_id"].unique())}
    config.PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    years = sorted(int(y) for y in df["year"].unique())
    for year in years:
        g = df[df["year"] == year].sort_values("cell_id")
        features = [
            {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [rings[r.cell_id]]},
                "properties": {
                    "cell_id": r.cell_id,
                    "year": year,
                    "risk_score": float(r.risk_score),
                    "risk_level": r.risk_level,
                    "boundary": config.BOUNDARY_SOURCE,
                    "top_factors": json.loads(r.top_factors_json),
                },
            }
            for r in g.itertuples(index=False)
        ]
        fc = {"type": "FeatureCollection", "features": features}
        out = config.PREDICTIONS_DIR / f"risk_{year}.geojson"
        out.write_text(json.dumps(fc, separators=(",", ":")),
                       encoding="utf-8", newline="\n")
        print(f"  wrote: {out.name} ({len(features):,} features)")

    # --- 6. upsert risk_cells ---------------------------------------------
    try:
        rows = [
            (r.cell_id, int(r.year), vid, json.dumps(
                {"type": "Polygon", "coordinates": [rings[r.cell_id]]},
                separators=(",", ":"),
            ), float(r.risk_score), r.risk_level, r.top_factors_json,
                r.shap_json)
            for r in df.itertuples(index=False)
        ]
        sql = """INSERT INTO risk_cells
                   (cell_id, year, model_version, geom_geojson, risk_score,
                    risk_level, top_factors_json, shap_json)
                 VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                 ON CONFLICT(cell_id, year, model_version) DO UPDATE SET
                   geom_geojson=excluded.geom_geojson,
                   risk_score=excluded.risk_score,
                   risk_level=excluded.risk_level,
                   top_factors_json=excluded.top_factors_json,
                   shap_json=excluded.shap_json"""
        for i in range(0, len(rows), INSERT_CHUNK):
            con.executemany(sql, rows[i:i + INSERT_CHUNK])
        con.commit()
        n_cells, n_rows = con.execute(
            "SELECT COUNT(DISTINCT cell_id), COUNT(*) FROM risk_cells "
            "WHERE model_version=?", (vid,)
        ).fetchone()
        n_mv = con.execute("SELECT COUNT(*) FROM model_versions").fetchone()[0]
    finally:
        con.close()

    # --- summary ------------------------------------------------------------
    counts = df["risk_level"].value_counts().to_dict()
    print(f"predict: {len(rows):,} rows -> risk_cells "
          f"({n_cells:,} cells x {len(years)} years, model_version={vid}, "
          f"model_versions rows={n_mv})")
    print(f"  risk levels: " + ", ".join(
        f"{k}={counts.get(k, 0):,}" for k in config.RISK_LEVELS))
    print(f"  shap base_value (log-odds) = {base:.4f} — "
          "sigmoid(base + sum(contributions)) == risk_score (verify_phase3)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
