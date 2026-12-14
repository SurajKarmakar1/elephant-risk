"""Train fixed sklearn comparison models on the canonical training split.

Run after ``train_lgbm.py`` with ``python ml/src/train_benchmarks.py``.
2022 is validation-only and 2023 is held out for evaluation only.
"""
from __future__ import annotations

import json
from datetime import date

import joblib
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config
from evaluate import run_evaluation, score_metrics

MODEL_PATH = config.ML_MODELS_DIR / "benchmark_models.joblib"
SUMMARY_PATH = config.ML_MODELS_DIR / "benchmark_summary.json"


def main() -> int:
    summary = json.loads((config.ML_MODELS_DIR / "train_summary.json").read_text(encoding="utf-8"))
    features = summary["feature_order"]
    feats = pd.read_parquet(config.PROCESSED_DIR / "features.parquet")
    splits = pd.read_parquet(config.PROCESSED_DIR / "splits.parquet")
    labeled = feats.merge(splits, on=["cell_id", "year"], validate="one_to_one")
    labeled = labeled[labeled["label"].notna()].copy()
    labeled["label"] = labeled["label"].astype(int)
    train = labeled[labeled["split"] == "train"]
    valid = labeled[labeled["split"] == "validate"]

    models = {
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(alpha=1.0, max_iter=2000, random_state=config.RANDOM_SEED),
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=500, max_features="sqrt", min_samples_leaf=2,
            class_weight="balanced", random_state=config.RANDOM_SEED,
            n_jobs=1,
        ),
    }
    for estimator in models.values():
        estimator.fit(train[features], train["label"])

    metadata = {
        "date": date.today().isoformat(),
        "scikit_learn_version": sklearn.__version__,
        "seed": int(config.RANDOM_SEED),
        "features": features,
        "training_years": summary["split_definition"]["train"],
        "validation_years": summary["split_definition"]["validate"],
        "test_years": summary["split_definition"]["test"],
        "training_rows": int(len(train)),
        "models": {
            "logistic_regression": {
                "type": "StandardScaler + LogisticRegression",
                "C": 1.0, "max_iter": 2000,
                "train_metrics_in_sample": score_metrics(
                    train["label"], models["logistic_regression"].predict_proba(train[features])[:, 1]
                ),
                "validation_metrics_2022": score_metrics(
                    valid["label"], models["logistic_regression"].predict_proba(valid[features])[:, 1]
                ),
            },
            "random_forest": {
                "type": "RandomForestClassifier",
                "n_estimators": 500, "max_features": "sqrt", "min_samples_leaf": 2,
                "class_weight": "balanced",
                "train_metrics_in_sample": score_metrics(
                    train["label"], models["random_forest"].predict_proba(train[features])[:, 1]
                ),
                "validation_metrics_2022": score_metrics(
                    valid["label"], models["random_forest"].predict_proba(valid[features])[:, 1]
                ),
            },
        },
    }
    config.ML_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"models": models, "metadata": metadata}, MODEL_PATH)
    SUMMARY_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8", newline="\n")
    print(f"trained on {len(train):,} train rows; validation rows={len(valid):,}; test untouched")
    for name, entry in metadata["models"].items():
        score = entry["validation_metrics_2022"]
        print(f"{name}: 2022 PR-AUC={score['pr_auc']:.4f}, ROC-AUC={score['roc_auc']:.4f}, recall@10%={score['recall_at_top10pct']:.4f}")
    print(f"wrote: {MODEL_PATH}")
    print(f"wrote: {SUMMARY_PATH}")
    run_evaluation()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
