"""Backend settings — reads the repo-root ``.env`` (Agent.md §3 rule 9).

Boundary rules enforced here:
  - NEVER imports ``ml/`` (§3: no cross-imports) — thresholds and H3
    resolution come from the SAME .env keys as ml/src/config.py, so the
    two stay in lock-step without sharing code.
  - NEVER projects coordinates — UTM values are precomputed at ingest
    (``conflict_events.utm_x/utm_y``); no pyproj in backend/requirements.txt.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# backend/app/config.py -> parents[0]=app, parents[1]=backend, [2]=repo root
REPO_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(REPO_ROOT / ".env")


def _path(key: str, default: str) -> Path:
    raw = os.getenv(key, default)
    p = Path(raw)
    return p if p.is_absolute() else REPO_ROOT / p


def _float(key: str, default: str) -> float:
    return float(os.getenv(key, default))


def _int(key: str, default: str) -> int:
    return int(os.getenv(key, default))


DB_PATH = _path("ELEPHANT_DB_PATH", "data/elephant.db")
MODEL_PATH = _path("ELEPHANT_MODEL_PATH", "ml/models/lgbm_latest.txt")
TRAIN_SUMMARY_PATH = _path("ELEPHANT_TRAIN_SUMMARY",
                           "ml/models/train_summary.json")
METRICS_PATH = _path("ELEPHANT_METRICS_PATH", "ml/models/metrics_latest.json")
MODEL_FEATURE_SUMMARY_PATH = _path(
    "ELEPHANT_MODEL_FEATURE_SUMMARY", "ml/models/model_feature_summary.json"
)
PREDICTIONS_DIR = _path("ELEPHANT_PREDICTIONS_DIR", "data/predictions")
# tests only: the §7 parity test compares against the pipeline's parquet
PROCESSED_DIR = _path("ELEPHANT_DATA_DIR", "data") / "processed"

H3_RESOLUTION = _int("H3_RESOLUTION", "8")
BOUNDARY_SOURCE = os.getenv("BOUNDARY_SOURCE", "provisional_bbox")
FRONTEND_ORIGIN = os.getenv("FRONTEND_ORIGIN", "http://localhost:3000")

# Same keys + defaults as ml/src/config.py (single .env = single source).
RISK_THRESHOLD_MODERATE = _float("RISK_THRESHOLD_MODERATE", "0.25")
RISK_THRESHOLD_HIGH = _float("RISK_THRESHOLD_HIGH", "0.50")
RISK_THRESHOLD_CRITICAL = _float("RISK_THRESHOLD_CRITICAL", "0.75")
RISK_LEVELS: tuple[str, ...] = ("low", "moderate", "high", "critical")


def risk_level(score: float) -> str:
    """Map a relative risk score to its level (mirror of ml/src/config.py,
    same .env thresholds — scores are relative rankings, never calibrated
    attack probabilities)."""
    if score >= RISK_THRESHOLD_CRITICAL:
        return "critical"
    if score >= RISK_THRESHOLD_HIGH:
        return "high"
    if score >= RISK_THRESHOLD_MODERATE:
        return "moderate"
    return "low"
