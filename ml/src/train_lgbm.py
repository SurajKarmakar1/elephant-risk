"""Phase 2 task 1 — train_lgbm: LightGBM + naive hotspot baseline (§6 Phase 2).

ONE command trains, evaluates and saves::

    python ml/src/train_lgbm.py

Design (frozen decisions — changing any of these changes every metric):

  - **Features (9):** the 5 dist_* km, elev_m, slope_deg, forest_frac (static)
    + past_conflict_density (temporal). Canonical order is written to
    ``train_summary.json`` as ``feature_order`` — Phase 3 reads it into
    ``model_versions.feature_order_json``; evaluate.py never re-declares it.
  - **Rows:** labeled cell-years only (presence + sampled background, 1:1).
    train split = 2004–2010 + 2019–2021; validate = 2022; test = 2023.
  - **Early stopping uses ONLY the 2022 temporal validation set** (§6). Test
    2023 rows are never passed to the trainer; evaluate.py reads them after
    fitting, never for tuning.
  - **Hyperparameters fixed a priori** (below), seed from config,
    ``deterministic`` + ``num_threads=1`` for byte-identical re-runs.
  - **res-4 spatial-block leave-one-block-out CV** over the training years is
    a robustness DIAGNOSTIC only (§6: the bbox holds few blocks, it cannot
    carry the headline evaluation). Fixed ``best_iteration`` per fold, folds
    lacking both classes are skipped + logged.
  - **MLflow** (file store: ``ml/mlruns``) logs dedup mode, split definition,
    feature order, params, train/valid/CV metrics, the model artifact and —
    after fitting — evaluate.py's held-out metrics + metrics JSON.

Saves ``ml/models/lgbm_latest.txt`` + ``ml/models/train_summary.json``,
then runs ``evaluate.run_evaluation()`` inside the same MLflow run.
"""
from __future__ import annotations

import json
import os
from datetime import date

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import lightgbm as lgb  # noqa: E402
import mlflow  # noqa: E402
import mlflow.lightgbm as mll  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config  # ml/src/ on sys.path when run as a script
from evaluate import run_evaluation, score_metrics

MODEL_PATH = config.ML_MODELS_DIR / "lgbm_latest.txt"
SUMMARY_PATH = config.ML_MODELS_DIR / "train_summary.json"

# Canonical feature order (Phase 3 reads this from train_summary.json)
FEATURES = [
    "dist_forest_km", "dist_road_km", "dist_rail_km",
    "dist_water_km", "dist_settlement_km",
    "elev_m", "slope_deg", "forest_frac", "past_conflict_density",
]

# Hyperparameters — FIXED A PRIORI (documented, never tuned on test):
PARAMS: dict = {
    "objective": "binary",
    "metric": "auc",               # early-stopping metric (ranking task)
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 20,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "reg_lambda": 1.0,
    "seed": int(config.RANDOM_SEED),
    "bagging_seed": int(config.RANDOM_SEED),
    "feature_fraction_seed": int(config.RANDOM_SEED),
    "deterministic": True,         # §3 rule 7 — reproducible
    "force_row_wise": True,
    "num_threads": 1,              # deterministic across machines
    "verbosity": -1,
}
NUM_BOOST_ROUND = 5000
EARLY_STOPPING_ROUNDS = 50        # monitored on valid_2022 only
SPATIAL_BLOCK_RES = 4             # diagnostic CV block size (matches split.py)


def block_cv(train_df: pd.DataFrame, num_boost_round: int) -> dict:
    """Leave-one-spatial-block-out CV on training years — robustness
    diagnostic ONLY (§6). Same fixed iterations as the final model's
    best_iteration; no per-fold early stopping (no valid set per fold)."""
    folds, skipped = [], []
    for b in sorted(train_df["spatial_block"].unique()):
        tr = train_df[train_df["spatial_block"] != b]
        va = train_df[train_df["spatial_block"] == b]
        if tr["label"].nunique() < 2 or va["label"].nunique() < 2:
            skipped.append({
                "block": int(b) if str(b).isdigit() else str(b),
                "reason": "single class in train-fold or held-out-fold",
                "n_train": int(len(tr)), "n_test": int(len(va)),
                "n_pos_test": int((va["label"] == 1).sum()),
            })
            continue
        dtr = lgb.Dataset(tr[FEATURES], label=tr["label"])
        boost = lgb.train(PARAMS, dtr, num_boost_round=num_boost_round)
        m = score_metrics(va["label"], boost.predict(va[FEATURES]))
        folds.append({
            "block": int(b) if str(b).isdigit() else str(b),
            "n_train": int(len(tr)), "n_test": int(len(va)),
            "n_pos_test": int((va["label"] == 1).sum()),
            "pr_auc": m["pr_auc"], "roc_auc": m["roc_auc"],
        })
    out: dict = {"folds": folds, "skipped": skipped,
                 "n_blocks_total": int(train_df["spatial_block"].nunique())}
    if folds:
        for k in ("pr_auc", "roc_auc"):
            vals = np.array([f[k] for f in folds], dtype=float)
            out[f"{k}_mean"] = float(vals.mean())
            out[f"{k}_std"] = float(vals.std(ddof=0))
    else:
        out["pr_auc_mean"] = out["pr_auc_std"] = None
        out["roc_auc_mean"] = out["roc_auc_std"] = None
    return out


def setup_mlflow() -> None:
    """SQLite tracking backend (MLflow 3.x deprecated the file store) with
    artifacts kept under ml/mlruns/artifacts — everything stays local."""
    config.MLRUNS_DIR.mkdir(parents=True, exist_ok=True)
    db = config.MLRUNS_DIR / "mlflow.db"
    mlflow.set_tracking_uri(f"sqlite:///{db.as_posix()}")
    name = "elephant_risk"
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(
            name,
            artifact_location=(config.MLRUNS_DIR / "artifacts").as_uri(),
        )
    mlflow.set_experiment(name)


def main() -> int:
    feats = pd.read_parquet(config.PROCESSED_DIR / "features.parquet")
    splits = pd.read_parquet(config.PROCESSED_DIR / "splits.parquet")
    df = feats.merge(splits, on=["cell_id", "year"], validate="one_to_one")
    lab = df[df["label"].notna()].copy()
    lab["label"] = lab["label"].astype(int)

    train = lab[lab["split"] == "train"]
    valid = lab[lab["split"] == "validate"]
    test = lab[lab["split"] == "test"]  # counted only — NEVER trained/validated on
    for name, g in (("train", train), ("validate", valid)):
        if g["label"].nunique() < 2:
            raise SystemExit(f"FAIL: {name} split has a single class")

    dtrain = lgb.Dataset(train[FEATURES], label=train["label"])
    dvalid = lgb.Dataset(valid[FEATURES], label=valid["label"], reference=dtrain)
    booster = lgb.train(
        PARAMS, dtrain, num_boost_round=NUM_BOOST_ROUND,
        valid_sets=[dvalid], valid_names=["valid_2022"],
        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
    )
    best_iter = int(booster.best_iteration)
    if best_iter <= 0:
        raise SystemExit("FAIL: early stopping produced no best_iteration")

    # In-sample + validation metrics (test metrics come from evaluate.py)
    tr_m = score_metrics(
        train["label"], booster.predict(train[FEATURES], num_iteration=best_iter)
    )
    va_m = score_metrics(
        valid["label"], booster.predict(valid[FEATURES], num_iteration=best_iter)
    )
    cv = block_cv(train, best_iter)

    # --- save model + training summary (evaluate.py consumes these) -------
    config.ML_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(MODEL_PATH))  # txt; predict with num_iteration
    split_def = {
        "train": [2004, 2005, 2006, 2007, 2008, 2009, 2010, 2019, 2020, 2021],
        "validate": [2022],
        "test": [2023],
        "early_stopping_on": "validate (2022) only",
        "test_policy": "read by evaluate.py after fitting; never for tuning",
        "spatial_block_res": SPATIAL_BLOCK_RES,
    }
    summary = {
        "date": date.today().isoformat(),
        "model_file": str(MODEL_PATH.relative_to(config.REPO_ROOT)),
        "lightgbm_version": lgb.__version__,
        "seed": int(config.RANDOM_SEED),
        "dedup_mode": config.DEDUP_MODE,
        "feature_order": FEATURES,
        "params": PARAMS,
        "num_boost_round": NUM_BOOST_ROUND,
        "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
        "best_iteration": best_iter,
        "split_definition": split_def,
        "rows": {
            "train": {"n": int(len(train)),
                      "n_pos": int((train["label"] == 1).sum()),
                      "n_bg": int((train["label"] == 0).sum())},
            "validate": {"n": int(len(valid)),
                         "n_pos": int((valid["label"] == 1).sum()),
                         "n_bg": int((valid["label"] == 0).sum())},
            "test_untouched": {"n": int(len(test)),
                               "n_pos": int((test["label"] == 1).sum()),
                               "n_bg": int((test["label"] == 0).sum())},
        },
        "metrics": {"train_in_sample": tr_m, "valid_2022": va_m},
        "spatial_block_cv": cv,
    }
    SUMMARY_PATH.write_text(
        json.dumps(summary, indent=2, default=float), encoding="utf-8",
        newline="\n",
    )

    # --- MLflow: one run for train + evaluate -----------------------------
    setup_mlflow()
    with mlflow.start_run(run_name="lgbm_phase2") as run:
        mlflow.log_params({
            **{k: v for k, v in PARAMS.items()},
            "num_boost_round": NUM_BOOST_ROUND,
            "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
            "best_iteration": best_iter,
            "dedup_mode": config.DEDUP_MODE,
            "seed": int(config.RANDOM_SEED),
            "feature_order": ",".join(FEATURES),
            "split_definition": json.dumps(split_def),
        })
        m = {
            **{f"train_in_sample/{k}": v for k, v in tr_m.items() if v is not None},
            **{f"valid_2022/{k}": v for k, v in va_m.items() if v is not None},
        }
        if cv.get("pr_auc_mean") is not None:
            m["spatial_block_cv/pr_auc_mean"] = cv["pr_auc_mean"]
            m["spatial_block_cv/pr_auc_std"] = cv["pr_auc_std"]
        mlflow.log_metrics(m)
        mll.log_model(booster, name="model")
        mlflow.log_artifact(str(SUMMARY_PATH))

        print(f"train_lgbm: best_iteration={best_iter} "
              f"(early stopping on valid 2022, patience "
              f"{EARLY_STOPPING_ROUNDS})")
        print(f"  train in-sample : pr_auc={tr_m['pr_auc']:.3f} "
              f"roc_auc={tr_m['roc_auc']:.3f} (n={summary['rows']['train']['n']})")
        print(f"  valid 2022      : pr_auc={va_m['pr_auc']:.3f} "
              f"roc_auc={va_m['roc_auc']:.3f} (n={summary['rows']['validate']['n']})")
        print(f"  test 2023 rows  : {summary['rows']['test_untouched']['n']} "
              "(untouched — evaluated next)")
        print(f"  block CV        : "
              + (f"{len(cv['folds'])} folds, pr_auc "
                 f"{cv['pr_auc_mean']:.3f} +/- {cv['pr_auc_std']:.3f}"
                 if cv.get("folds") else "no valid folds")
              + (f", skipped {len(cv['skipped'])}" if cv["skipped"] else ""))
        print(f"  wrote: {MODEL_PATH}")
        print(f"  wrote: {SUMMARY_PATH}")
        print(f"  mlflow run: {run.info.run_id}")

        # test 2023 is read NOW — fitting is done, decisions are frozen
        run_evaluation()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
