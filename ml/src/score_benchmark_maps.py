"""Score every stored cell-year with Logistic Regression and Random Forest.

Run after ``train_benchmarks.py``. Saves per-cell maps as GeoJSON and
upserts the corresponding scores into the shared ``risk_cells`` table.
"""
from __future__ import annotations

import json
import sqlite3

import joblib
import numpy as np
import pandas as pd

import config
from predict import DDL, hex_ring

MODELS_PATH = config.ML_MODELS_DIR / "benchmark_models.joblib"
SUMMARY_PATH = config.ML_MODELS_DIR / "train_summary.json"
FEATURE_SUMMARY_PATH = config.ML_MODELS_DIR / "model_feature_summary.json"
MODEL_EXPORTS = {
    "logistic_regression": "logistic_regression_latest",
    "random_forest": "random_forest_latest",
}
INSERT_CHUNK = 10_000


def main() -> int:
    training = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    benchmark = joblib.load(MODELS_PATH)
    features = training["feature_order"]
    frame = pd.read_parquet(config.PROCESSED_DIR / "features.parquet")
    frame = frame[["cell_id", "year", *features]].copy()
    if frame[features].isna().any().any():
        raise SystemExit("FAIL: missing feature values in full cell-year grid")

    config.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(config.DB_PATH)
    con.executescript(DDL)
    rings = {cell: hex_ring(cell) for cell in sorted(frame["cell_id"].unique())}
    years = sorted(int(year) for year in frame["year"].unique())
    feature_summaries = {}

    try:
        for model_key, version_name in MODEL_EXPORTS.items():
            estimator = benchmark["models"][model_key]
            scores = estimator.predict_proba(frame[features])[:, 1]
            scored = frame[["cell_id", "year"]].copy()
            scored["risk_score"] = np.round(np.asarray(scores, dtype=float), 6)
            scored["risk_level"] = [config.risk_level(float(x)) for x in scored["risk_score"]]
            if model_key == "logistic_regression":
                scaler = estimator.named_steps["standardscaler"]
                classifier = estimator.named_steps["logisticregression"]
                standardized = scaler.transform(frame[features])
                contributions = standardized * classifier.coef_[0]
                feature_values = np.abs(contributions).mean(axis=0)
                per_cell_top = np.argsort(-np.abs(contributions), axis=1)[:, :3]
                logistic_top_factors = []
                logistic_top_explanations = []
                raw_values = frame[features].to_numpy()
                for i, indices in enumerate(per_cell_top):
                    logistic_top_factors.append(json.dumps([features[j] for j in indices]))
                    logistic_top_explanations.append(json.dumps([
                        {"feature": features[j], "value": round(float(raw_values[i, j]), 4),
                         "contribution": round(float(contributions[i, j]), 5)}
                        for j in indices
                    ], separators=(",", ":")))
                scored["top_factors_json"] = logistic_top_factors
                scored["shap_json"] = logistic_top_explanations
                method = "mean absolute standardized logistic contribution (log-odds)"
                factor_scope = "cell_contribution"
            else:
                classifier = estimator
                feature_values = classifier.feature_importances_
                top_names = [features[j] for j in np.argsort(-feature_values)[:3]]
                scored["top_factors_json"] = json.dumps(top_names)
                scored["shap_json"] = None
                method = "Random Forest impurity-based feature importance"
                factor_scope = "global_feature_importance"
            feature_summaries[model_key] = {
                "method": method,
                "n_cell_years": int(len(scored)),
                "values": {name: float(value) for name, value in zip(features, feature_values)},
            }

            metadata = {
                "model": model_key,
                "training_summary": benchmark["metadata"]["models"][model_key],
                "training_years": benchmark["metadata"]["training_years"],
                "validation_years": benchmark["metadata"]["validation_years"],
                "test_years": benchmark["metadata"]["test_years"],
                "scored_cell_years": int(len(scored)),
                "factor_scope": factor_scope,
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
                (version_name, benchmark["metadata"]["date"], training["dedup_mode"],
                 json.dumps(metadata),
                 str(MODELS_PATH.relative_to(config.REPO_ROOT)).replace("\\", "/"),
                 json.dumps(features)),
            )
            con.commit()
            version_id = int(con.execute(
                "SELECT id FROM model_versions WHERE name=?", (version_name,)
            ).fetchone()[0])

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
            rows = []
            for record in scored.itertuples(index=False):
                cell = str(record.cell_id)
                geometry = json.dumps(
                    {"type": "Polygon", "coordinates": [rings[cell]]},
                    separators=(",", ":"),
                )
                rows.append((cell, int(record.year), version_id, geometry,
                             float(record.risk_score), str(record.risk_level),
                             str(record.top_factors_json), record.shap_json))
            for offset in range(0, len(rows), INSERT_CHUNK):
                con.executemany(sql, rows[offset:offset + INSERT_CHUNK])
            con.commit()

            for year in years:
                year_rows = scored[scored["year"] == year].sort_values("cell_id")
                features_geo = [{
                    "type": "Feature",
                    "geometry": {"type": "Polygon", "coordinates": [rings[str(row.cell_id)]]},
                    "properties": {
                        "cell_id": str(row.cell_id),
                        "year": year,
                        "risk_score": float(row.risk_score),
                        "risk_level": str(row.risk_level),
                        "boundary": config.BOUNDARY_SOURCE,
                        "top_factors": json.loads(row.top_factors_json),
                    },
                } for row in year_rows.itertuples(index=False)]
                output = config.PREDICTIONS_DIR / f"risk_{model_key}_{year}.geojson"
                output.write_text(json.dumps({"type": "FeatureCollection", "features": features_geo},
                                             separators=(",", ":")),
                                  encoding="utf-8", newline="\n")
                print(f"  {output.name}: {len(features_geo):,} cells")

            print(f"{model_key}: stored {len(rows):,} rows across {len(years)} years (model_version={version_id})")
        FEATURE_SUMMARY_PATH.write_text(
            json.dumps(feature_summaries, indent=2), encoding="utf-8", newline="\n"
        )
        print(f"wrote: {FEATURE_SUMMARY_PATH}")
    finally:
        con.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
