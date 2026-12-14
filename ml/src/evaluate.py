"""Phase 2 task 2 — evaluate: presence–background ranking metrics (§6 Phase 2).

Loads the saved booster (``ml/models/lgbm_latest.txt``) + the canonical
``feature_order`` from ``train_summary.json`` (written by ``train_lgbm.py`` —
never re-declared here) and computes, per held-out year (2022 validate,
2023 test) and per source cohort:

  - **PR-AUC** (average precision) against the sampled background
  - **ROC-AUC**
  - **recall@top-10% cells** — threshold-based: cells with score >= the 90th
    percentile; the effective share of cells is reported alongside because the
    naive baseline has heavy ties (integer counts) and a strict top-k would
    need an arbitrary tie-break
  - **bootstrap 95% CIs for held-out metrics** (B=1000, seed from config;
    MANDATORY for 2023 per §6 — 119 rows is too small for point estimates;
    the same resample indices are used for both models = paired bootstrap)
  - **calibration deciles** where labels allow — presence–background caveat:
    presence_rate is design-dependent (1:1 sampled background), a ranking-shape
    diagnostic, NOT a calibrated conflict probability

**Naive baseline (Chainey et al. 2008 tradition):** cell ranking by
``past_conflict_density`` — past-conflict cell frequency within 10 km from
events strictly before the scored year. Same information set as the model's
own feature, so the comparison is fair; it is the "past conflict predicts
future conflict" hotspot map.

**Cohort regimes are tagged:** cohort ``HEC_2004_2010`` has NO held-out years
(export gap 2011–2018) so its numbers are in-sample only; ``HEC_2018_2024``
is split in-sample (2019–2021) vs held-out (2022–2023). In-sample LightGBM
metrics are optimistic — never quote them as generalisation.

Test 2023 is read HERE, after fitting is finished and hyperparameters are
frozen (a priori + early stopping on 2022 only) — never for tuning.

Outputs ``ml/models/metrics_latest.json`` (training summary + evaluation)
and, when inside an active MLflow run, scalar metrics + this file as artifact.

Run from the repo root (after train_lgbm.py)::

    python ml/src/evaluate.py
"""
from __future__ import annotations

import json
import os
import sqlite3
from datetime import date

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import lightgbm as lgb  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import joblib  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

import config  # ml/src/ on sys.path when run as a script

MODEL_PATH = config.ML_MODELS_DIR / "lgbm_latest.txt"
SUMMARY_PATH = config.ML_MODELS_DIR / "train_summary.json"
METRICS_PATH = config.ML_MODELS_DIR / "metrics_latest.json"
BENCHMARK_MODELS_PATH = config.ML_MODELS_DIR / "benchmark_models.joblib"

HELD_OUT_SPLITS = ("validate", "test")
TOP_FRAC = 0.10
BOOTSTRAP_B = 1000
N_CALIB_BINS = 10
CALIBRATION_CAVEAT = (
    "presence-background labels: presence_rate is design-dependent "
    "(1:1 sampled background), NOT a calibrated conflict probability — "
    "ranking-shape diagnostic only"
)


# --------------------------------------------------------------------------- #
# Metric helpers (imported by train_lgbm.py — keep this module dependency-free
# of train_lgbm to avoid an import cycle)                                     #
# --------------------------------------------------------------------------- #
def score_metrics(y_true, score, top_frac: float = TOP_FRAC) -> dict:
    """PR-AUC, ROC-AUC, recall@top-10% (threshold-based, share reported)."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(score, dtype=float)
    empty = {
        "pr_auc": None, "roc_auc": None,
        "recall_at_top10pct": None, "top10_effective_share": None,
    }
    if len(np.unique(y)) < 2:
        return empty
    cutoff = float(np.quantile(s, 1.0 - top_frac))
    pred = s >= cutoff
    n_pos = int((y == 1).sum())
    return {
        "pr_auc": float(average_precision_score(y, s)),
        "roc_auc": float(roc_auc_score(y, s)),
        "recall_at_top10pct": float((pred & (y == 1)).sum() / n_pos),
        "top10_effective_share": float(pred.mean()),
    }


def calibration_bins(y_true, score, n_bins: int = N_CALIB_BINS) -> list[dict]:
    """Deciles of score (ascending) with observed presence rate per bin."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(score, dtype=float)
    order = np.argsort(s, kind="stable")
    out = []
    for chunk in np.array_split(order, n_bins):
        if len(chunk) == 0:
            continue
        out.append({
            "mean_score": float(s[chunk].mean()),
            "presence_rate": float(y[chunk].mean()),
            "n": int(len(chunk)),
        })
    return out


def bootstrap_ci(y_true, scores: dict[str, np.ndarray],
                 n_boot: int = BOOTSTRAP_B, seed: int | None = None) -> dict:
    """Percentile 95% CI per model per metric, PLUS the CI of the paired
    DIFFERENCE (each model minus the naive baseline) on the SAME resample
    indices — that difference CI is the honest answer to "beats the baseline":
    it beats it only where the interval excludes 0.

    Same seed => identical resample indices across models (paired)."""
    y = np.asarray(y_true, dtype=int)
    rng = np.random.default_rng(config.RANDOM_SEED if seed is None else seed)
    n = len(y)
    names = list(scores)
    base = "naive" if "naive" in names else names[-1]
    keys = ("pr_auc", "roc_auc", "recall_at_top10pct")
    acc = {m: {k: [] for k in keys} for m in names}
    diff = {m: {k: [] for k in keys} for m in names if m != base}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        ms = {m: score_metrics(yb, s[idx]) for m, s in scores.items()}
        if any(ms[m]["pr_auc"] is None for m in names):
            continue  # degenerate resample (single class)
        for m in names:
            for k in keys:
                acc[m][k].append(ms[m][k])
                if m != base:
                    diff[m][k].append(ms[m][k] - ms[base][k])

    def _ci(vals: list[float]) -> list[float]:
        return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]

    out = {
        "B": n_boot,
        "seed": int(config.RANDOM_SEED if seed is None else seed),
        "paired": True,
        "models": {m: {k: _ci(v) for k, v in acc[m].items()} for m in names},
    }
    if diff:
        out["diff_vs_naive"] = {
            m: {k: _ci(v) for k, v in metrics.items()}
            for m, metrics in diff.items()
        }
        if "lgbm" in diff:
            out["diff_lgbm_minus_naive"] = out["diff_vs_naive"]["lgbm"]
    return out


# --------------------------------------------------------------------------- #
# Evaluation                                                                  #
# --------------------------------------------------------------------------- #
def cohort_map() -> dict[int, str]:
    """year -> source cohort, derived from conflict_events (must be 1:1)."""
    con = sqlite3.connect(config.DB_PATH)
    try:
        rows = con.execute(
            "SELECT DISTINCT year, source FROM conflict_events"
        ).fetchall()
    finally:
        con.close()
    m: dict[int, str] = {}
    for year, source in rows:
        year = int(year)
        if year in m and m[year] != source:
            raise SystemExit(
                f"FAIL: year {year} maps to two sources: {m[year]} and {source}"
            )
        m[year] = str(source)
    return m


def _metrics_block(g: pd.DataFrame, models: tuple[str, ...]) -> dict:
    return {
        "n_pos": int((g["label"] == 1).sum()),
        "n_bg": int((g["label"] == 0).sum()),
        **{m: score_metrics(g["label"], g[f"score_{m}"]) for m in models},
    }


def run_evaluation() -> dict:
    """Compute all Phase 2 metrics, write metrics_latest.json, log to MLflow
    if a run is active. Returns the full metrics dict."""
    if not SUMMARY_PATH.is_file() or not MODEL_PATH.is_file():
        raise SystemExit(
            "FAIL: model/summary missing — run: python ml/src/train_lgbm.py"
        )
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    features: list[str] = summary["feature_order"]
    best_iter: int = int(summary["best_iteration"])
    booster = lgb.Booster(model_file=str(MODEL_PATH))

    feats = pd.read_parquet(config.PROCESSED_DIR / "features.parquet")
    splits = pd.read_parquet(config.PROCESSED_DIR / "splits.parquet")
    df = feats.merge(splits, on=["cell_id", "year"], validate="one_to_one")
    lab = df[df["label"].notna()].copy()
    lab["label"] = lab["label"].astype(int)
    # num_iteration = best_iteration — the txt contains best+patience trees
    lab["score_lgbm"] = booster.predict(
        lab[features], num_iteration=best_iter
    )
    benchmark_meta = None
    if BENCHMARK_MODELS_PATH.is_file():
        benchmark = joblib.load(BENCHMARK_MODELS_PATH)
        for name, estimator in benchmark["models"].items():
            lab[f"score_{name}"] = estimator.predict_proba(lab[features])[:, 1]
        benchmark_meta = benchmark.get("metadata")
    lab["score_naive"] = lab["past_conflict_density"].astype(float)
    models = tuple(["lgbm", *(benchmark["models"].keys() if benchmark_meta else []), "naive"])

    # --- per held-out year ------------------------------------------------
    held_out: dict[str, dict] = {}
    ho_years = sorted(
        int(y) for y in lab.loc[lab["split"].isin(HELD_OUT_SPLITS), "year"].unique()
    )
    for y in ho_years:
        g = lab[lab["year"] == y]
        held_out[str(y)] = {
            "split": str(g["split"].iloc[0]),
            **_metrics_block(g, models),
        }

    # --- bootstrap CIs (mandatory for 2023; done for every held-out year) --
    bootstrap: dict[str, dict] = {}
    for y_str in held_out:
        g = lab[lab["year"] == int(y_str)]
        bootstrap[y_str] = bootstrap_ci(
            g["label"], {m: g[f"score_{m}"].to_numpy() for m in models}
        )

    # --- per cohort (regime-tagged; cohort1 has no held-out years) ---------
    cmap = cohort_map()
    per_cohort: dict[str, dict] = {}
    for cohort in sorted(set(cmap.values())):
        c = lab[lab["year"].map(cmap) == cohort]
        entry: dict = {}
        for regime, mask in (("in_sample", c["split"] == "train"),
                             ("held_out", c["split"] != "train")):
            g = c[mask]
            entry[regime] = (
                None if g.empty else {
                    "years": sorted(int(v) for v in g["year"].unique()),
                    **_metrics_block(g, models),
                }
            )
        if entry["held_out"] is None:
            entry["note"] = (
                "no held-out years — cohort ends 2010 "
                "(2011-2018 export gap, §8)"
            )
        per_cohort[cohort] = entry

    # --- calibration deciles (held-out years, both models) ----------------
    calibration = {
        y_str: {
            m: calibration_bins(
                lab.loc[lab["year"] == int(y_str), "label"],
                lab.loc[lab["year"] == int(y_str), f"score_{m}"],
            )
            for m in models
        }
        for y_str in held_out
    }

    evaluation = {
        "date": date.today().isoformat(),
        "model_file": str(MODEL_PATH.relative_to(config.REPO_ROOT)),
        "benchmark_models": benchmark_meta,
        "best_iteration_used": best_iter,
        "baseline_definition": (
            "naive_hotspot = past_conflict_density ranking "
            "(Chainey 2008: past-conflict cell frequency, years < scored year)"
        ),
        "held_out_by_year": held_out,
        "bootstrap_95ci": bootstrap,
        "per_cohort": per_cohort,
        "calibration_deciles": calibration,
        "calibration_caveat": CALIBRATION_CAVEAT,
        "test_policy": (
            "2023 read after fitting only; hyperparams a priori + ES on 2022"
        ),
    }
    out = {"training": summary, "evaluation": evaluation}
    config.ML_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(
        json.dumps(out, indent=2, default=float), encoding="utf-8", newline="\n"
    )

    # --- MLflow scalar metrics (only inside an active run) ----------------
    active = mlflow.active_run()
    if active is not None:
        flat: dict[str, float] = {}
        for y_str, e in held_out.items():
            for m in models:
                for k, v in e[m].items():
                    if v is not None:
                        flat[f"held_out/{y_str}/{m}/{k}"] = float(v)
        for y_str, e in bootstrap.items():
            for m, mets in e["models"].items():
                for k, (lo, hi) in mets.items():
                    flat[f"held_out/{y_str}/{m}/{k}_ci_low"] = lo
                    flat[f"held_out/{y_str}/{m}/{k}_ci_high"] = hi
            for model_name, metrics in e.get("diff_vs_naive", {}).items():
                for k, (lo, hi) in metrics.items():
                    flat[f"held_out/{y_str}/diff_{model_name}_minus_naive/{k}_ci_low"] = lo
                    flat[f"held_out/{y_str}/diff_{model_name}_minus_naive/{k}_ci_high"] = hi
        cv = summary.get("spatial_block_cv") or {}
        if cv.get("pr_auc_mean") is not None:
            flat["spatial_block_cv/pr_auc_mean"] = float(cv["pr_auc_mean"])
            flat["spatial_block_cv/pr_auc_std"] = float(cv["pr_auc_std"])
        mlflow.log_metrics(flat)
        mlflow.log_artifact(str(METRICS_PATH))

    _print_report(summary, evaluation)
    print(f"  wrote: {METRICS_PATH}")
    return out


def _print_report(summary: dict, ev: dict) -> None:
    print("Phase 2 evaluation "
          f"(best_iteration={summary['best_iteration']}, "
          f"dedup={summary['dedup_mode']})")

    print("\nheld-out by year")
    hdr = (f"  {'year':>5} {'split':>9} {'n_pos':>6} {'model':>7} "
           f"{'pr_auc':>7} {'roc_auc':>7} {'recall@10%':>11} {'share':>6}")
    print(hdr)
    for y_str, e in sorted(ev["held_out_by_year"].items()):
        for m in e.keys():
            if m in {"split", "n_pos", "n_bg"}:
                continue
            d = e[m]
            print(f"  {y_str:>5} {e['split']:>9} {e['n_pos']:>6} {m:>7} "
                  f"{d['pr_auc']:>7.3f} {d['roc_auc']:>7.3f} "
                  f"{d['recall_at_top10pct']:>11.3f} "
                  f"{d['top10_effective_share']:>6.2f}")

    print("\nbootstrap 95% CI (paired, B=1000)")
    print(f"  {'year':>5} {'model':>11} {'metric':>20} {'low':>7} {'high':>7}")
    for y_str, e in sorted(ev["bootstrap_95ci"].items()):
        for m in e["models"]:
            for k, (lo, hi) in e["models"][m].items():
                print(f"  {y_str:>5} {m:>11} {k:>20} {lo:>7.3f} {hi:>7.3f}")
        for model_name, metrics in e.get("diff_vs_naive", {}).items():
            for k, (lo, hi) in metrics.items():
                verdict = (f"{model_name} beats baseline" if lo > 0 else
                           "baseline better" if hi < 0 else "indistinguishable")
                print(f"  {y_str:>5} {model_name + '-naive':>11} {k:>20} "
                      f"{lo:>7.3f} {hi:>7.3f}  -> {verdict}")

    print("\nper cohort (regime-tagged — in-sample is optimistic)")
    for cohort, entry in ev["per_cohort"].items():
        for regime in ("in_sample", "held_out"):
            blk = entry.get(regime)
            if blk is None:
                print(f"  {cohort} / {regime}: n/a"
                      + (f" ({entry.get('note', '')})" if regime == "held_out"
                         else ""))
                continue
            for m in ("lgbm", "logistic_regression", "random_forest", "naive"):
                if m not in blk:
                    continue
                d = blk[m]
                print(f"  {cohort} / {regime:>9} / {m:>5}: "
                      f"pr_auc={d['pr_auc']:.3f} roc_auc={d['roc_auc']:.3f} "
                      f"n={blk['n_pos'] + blk['n_bg']}")

    cv = summary.get("spatial_block_cv") or {}
    folds = cv.get("folds", [])
    skipped = cv.get("skipped", [])
    if folds:
        print(f"\nspatial-block CV (diagnostic only): "
              f"{len(folds)} folds, pr_auc "
              f"{cv['pr_auc_mean']:.3f} +/- {cv['pr_auc_std']:.3f}, "
              f"roc_auc {cv['roc_auc_mean']:.3f} +/- {cv['roc_auc_std']:.3f}"
              + (f", skipped {len(skipped)}" if skipped else ""))
    print(f"calibration caveat: {CALIBRATION_CAVEAT}")


def main() -> int:
    run_evaluation()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
