"""Phase 3 task 2 — explain: per-cell SHAP attributions (§4 risk_cells contract).

``shap.TreeExplainer`` on the saved LightGBM booster, computed on the RAW
log-odds margin (additivity: ``sigmoid(base_value + sum(contributions)) ==
risk_score`` — verified by verify_phase3.py).

Persisted per (cell_id, year, model_version) row of ``risk_cells``:

  - ``shap_json``       — the FULL list ``[{feature, value, contribution}]``
    for every model feature (rounding + compact separators keep the column
    ~100 MB for 145k rows instead of ~150 MB; 4 dp on values, 5 dp on
    contributions is far below score precision)
  - ``top_factors_json`` — top-3 feature NAMES by |contribution|
    (stable sort, ties keep canonical feature order)

Used as a module by ``predict.py`` (one-command pipeline) AND runnable
standalone to refill the DB/GeoJSON after a rebuild::

    python ml/src/explain.py
"""
from __future__ import annotations

import json
import sqlite3

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap

import config  # ml/src/ on sys.path when run as a script

N_TOP = 3
VALUE_DP = 4   # feature values (km, m, fraction) — 0.1 m / 1e-4 precision
CONTRIB_DP = 5  # log-odds contributions — well below score precision
REFILL_CHUNK = 20_000  # TreeExplainer batches — never per-row (145k calls)


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


def compute_shap(booster: lgb.Booster, X: pd.DataFrame,
                 feature_order: list[str]) -> tuple[list[str], list[list[str]], float]:
    """SHAP for every row of X (columns already in ``feature_order``).

    Returns ``(shap_json_strings, top_factors_lists, base_value)`` where
    each shap_json string is the compact JSON list
    ``[{feature, value, contribution}, ...]`` in canonical feature order.
    """
    if list(X.columns) != list(feature_order):
        raise SystemExit(
            f"FAIL: column order {list(X.columns)} != feature_order "
            f"{list(feature_order)}"
        )
    explainer = shap.TreeExplainer(booster)
    exp = explainer(X)
    values = np.asarray(exp.values, dtype=float)          # (n, n_features)
    base = float(np.asarray(exp.base_values).reshape(-1)[0])
    vals = X.to_numpy(dtype=float)

    shap_json: list[str] = []
    top_factors: list[list[str]] = []
    for i in range(len(X)):
        entries = [
            {
                "feature": f,
                "value": round(float(vals[i, j]), VALUE_DP),
                "contribution": round(float(values[i, j]), CONTRIB_DP),
            }
            for j, f in enumerate(feature_order)
        ]
        shap_json.append(json.dumps(entries, separators=(",", ":")))
        # top-3 from the ROUNDED contributions we persist, so a verifier
        # recomputing from stored shap_json matches exactly (no tie drift)
        order = sorted(range(len(feature_order)),
                       key=lambda j: (-abs(entries[j]["contribution"]), j))
        top_factors.append([feature_order[j] for j in order[:N_TOP]])
    return shap_json, top_factors, base


def risk_of_row(base: float, shap_json_str: str) -> float:
    """Reconstruct the score from stored SHAP (additivity check helper)."""
    entries = json.loads(shap_json_str)
    margin = base + sum(e["contribution"] for e in entries)
    return _sigmoid(margin)


# --------------------------------------------------------------------------- #
# Standalone refill (DB rebuild recovery)                                     #
# --------------------------------------------------------------------------- #
def refill() -> int:
    """Recompute shap_json/top_factors_json for every risk_cells row and
    patch the top_factors property in the per-year GeoJSON files."""
    summary = json.loads(
        (config.ML_MODELS_DIR / "train_summary.json").read_text(encoding="utf-8")
    )
    feature_order: list[str] = summary["feature_order"]
    booster = lgb.Booster(
        model_file=str(config.ML_MODELS_DIR / "lgbm_latest.txt")
    )
    feats = pd.read_parquet(config.PROCESSED_DIR / "features.parquet")

    con = sqlite3.connect(config.DB_PATH)
    try:
        keys = pd.DataFrame(
            con.execute("SELECT cell_id, year FROM risk_cells").fetchall(),
            columns=["cell_id", "year"],
        )
        # reindex (NOT inner-merge): keeps row order aligned with `keys` and
        # turns a missing feature row into NaN -> hard failure below instead
        # of silently dropping a row and writing SHAP onto the wrong cell
        indexed = feats.set_index(["cell_id", "year"])
        X = indexed.reindex(
            pd.MultiIndex.from_frame(keys)
        )[feature_order].reset_index(drop=True)
        if X.isna().any().any():
            bad = keys[X.isna().any(axis=1).to_numpy()].head(5)
            raise SystemExit(
                f"FAIL: risk_cells keys missing from features.parquet: "
                f"{bad.to_dict('records')}"
            )

        updates = []
        for i in range(0, len(X), REFILL_CHUNK):
            shap_json, top_factors, _ = compute_shap(
                booster, X.iloc[i:i + REFILL_CHUNK], feature_order
            )
            chunk_keys = keys.iloc[i:i + REFILL_CHUNK]
            updates.extend(
                (json.dumps(tf), sj, ck.cell_id, int(ck.year))
                for sj, tf, ck in zip(shap_json, top_factors,
                                      chunk_keys.itertuples(index=False))
            )
        con.executemany(
            "UPDATE risk_cells SET top_factors_json=?, shap_json=? "
            "WHERE cell_id=? AND year=?",
            updates,
        )
        con.commit()
        print(f"explain refill: {len(updates)} risk_cells rows updated")
    finally:
        con.close()

    # patch GeoJSON top_factors (files keyed by year)
    tf_by_key = {(u[2], u[3]): json.loads(u[0]) for u in updates}
    for path in sorted(config.PREDICTIONS_DIR.glob("risk_*.geojson")):
        year = int(path.stem.split("_")[1])
        fc = json.loads(path.read_text(encoding="utf-8"))
        for feat in fc["features"]:
            tf = tf_by_key.get((feat["properties"]["cell_id"], year))
            if tf is not None:
                feat["properties"]["top_factors"] = tf
        path.write_text(json.dumps(fc, separators=(",", ":")),
                        encoding="utf-8", newline="\n")
        print(f"  patched: {path.name}")
    return 0


def main() -> int:
    if not (config.DB_PATH.is_file()):
        raise SystemExit("FAIL: no DB — run python ml/src/predict.py first")
    return refill()


if __name__ == "__main__":
    raise SystemExit(main())
