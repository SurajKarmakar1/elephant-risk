"""Single source of truth for the Elephant Risk pipeline (Agent.md §3, Phase 0).

Every path, grid/CRS setting, seed, dedup mode and risk threshold used by the
ml pipeline is defined HERE and loaded from the repo-root ``.env`` (template:
``.env.example``). Nothing else in ``ml/`` may hardcode these values.

Frontend mirror: ``frontend_hec/lib/riskColors.ts`` is GENERATED from the
thresholds below by ``ml/src/gen_risk_colors.py`` — never edit it by hand.
Run ``python ml/src/gen_risk_colors.py --check`` to detect drift (this is the
contract test required by Agent.md §4/§7).

Usage::

    from config import H3_RESOLUTION, STUDY_BBOX, risk_level   # from ml/src/
    python ml/src/config.py                                    # smoke print
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# --------------------------------------------------------------------------- #
# Paths — resolved against the repo root, never against the CWD               #
# --------------------------------------------------------------------------- #
# ml/src/config.py -> parents[0]=src, parents[1]=ml, parents[2]=repo root
REPO_ROOT = Path(__file__).resolve().parents[2]

# Load repo-root .env once at import time (values already in the OS env win).
load_dotenv(REPO_ROOT / ".env")


def _path(key: str, default: str) -> Path:
    """Read a path-like env var and resolve it against the repo root."""
    raw = os.getenv(key, default)
    p = Path(raw)
    return p if p.is_absolute() else REPO_ROOT / p


def _int(key: str, default: str) -> int:
    return int(os.getenv(key, default))


def _float(key: str, default: str) -> float:
    return float(os.getenv(key, default))


DATA_DIR: Path = _path("ELEPHANT_DATA_DIR", "data")
RAW_DIR: Path = DATA_DIR / "raw"
EXTERNAL_DIR: Path = DATA_DIR / "external"
PROCESSED_DIR: Path = DATA_DIR / "processed"
PREDICTIONS_DIR: Path = _path("ELEPHANT_PREDICTIONS_DIR", "data/predictions")
DB_PATH: Path = _path("ELEPHANT_DB_PATH", "data/elephant.db")

ML_MODELS_DIR: Path = REPO_ROOT / "ml" / "models"
MLRUNS_DIR: Path = REPO_ROOT / "ml" / "mlruns"

# External covariate layers (Agent.md §4.5) — acquisition dates are recorded
# per layer in data/external/<layer>/ at download time (Phase 1).
BOUNDARY_DIR: Path = EXTERNAL_DIR / "boundary"
OSM_DIR: Path = EXTERNAL_DIR / "osm"
DEM_DIR: Path = EXTERNAL_DIR / "dem"
WORLDCOVER_DIR: Path = EXTERNAL_DIR / "worldcover"


# --------------------------------------------------------------------------- #
# Study area — PROVISIONAL bbox until an authoritative boundary is acquired    #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class StudyBBox:
    """Geographic bounding box in EPSG:4326 (degrees).

    Provisional value = cleaned data extent padded by ~0.05 deg
    (Agent.md §4 "Study boundary"). Every downstream product must carry
    ``boundary_source`` so the provisional status stays visible.
    """

    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float

    @property
    def lat_range(self) -> tuple[float, float]:
        return (self.lat_min, self.lat_max)

    @property
    def lon_range(self) -> tuple[float, float]:
        return (self.lon_min, self.lon_max)

    @property
    def as_tuple(self) -> tuple[float, float, float, float]:
        """(lat_min, lat_max, lon_min, lon_max) — osmnx 2.x bbox order."""
        return (self.lat_min, self.lat_max, self.lon_min, self.lon_max)


STUDY_BBOX = StudyBBox(
    lat_min=_float("STUDY_BBOX_LAT_MIN", "26.23"),
    lat_max=_float("STUDY_BBOX_LAT_MAX", "27.05"),
    lon_min=_float("STUDY_BBOX_LON_MIN", "92.38"),
    lon_max=_float("STUDY_BBOX_LON_MAX", "93.42"),
)

# "provisional_bbox" until a park/district boundary is acquired (Phase 0 gate);
# switched to "nagaon_sonitpur_biswanath_union" on 2026-12-12 (Phase 0 gate
# passed — see data/external/boundary/acquisition.json for provenance).
BOUNDARY_SOURCE: str = os.getenv("BOUNDARY_SOURCE", "provisional_bbox")

# Authoritative boundary polygon (EPSG:4326 GeoJSON). Drives the H3 grid
# extent in Phase 1; STUDY_BBOX above stays the background-sampling area.
BOUNDARY_PATH: Path = _path(
    "BOUNDARY_PATH", "data/external/boundary/study_boundary.geojson"
)


# --------------------------------------------------------------------------- #
# Grid / CRS (Agent.md §3 rules 1-2)                                          #
# --------------------------------------------------------------------------- #
H3_RESOLUTION: int = _int("H3_RESOLUTION", "8")  # ~0.74 km² hexagons
UTM_EPSG: int = _int("UTM_EPSG", "32646")  # UTM zone 46N — ALL distance math


# --------------------------------------------------------------------------- #
# Reproducibility / dedup (Agent.md §3 rules 5, 7)                             #
# --------------------------------------------------------------------------- #
RANDOM_SEED: int = _int("RANDOM_SEED", "42")

DEDUP_MODE: str = os.getenv("DEDUP_MODE", "deduped")
DEDUP_MODES: tuple[str, ...] = ("deduped", "repeats_as_intensity")


# --------------------------------------------------------------------------- #
# Risk thresholds — ONCE here, mirrored to riskColors.ts by gen_risk_colors.py #
# Levels: low < 0.25 <= moderate < 0.50 <= high < 0.75 <= critical             #
# Scores are RELATIVE ranking values, never calibrated attack probabilities.   #
# --------------------------------------------------------------------------- #
RISK_THRESHOLD_MODERATE: float = _float("RISK_THRESHOLD_MODERATE", "0.25")
RISK_THRESHOLD_HIGH: float = _float("RISK_THRESHOLD_HIGH", "0.50")
RISK_THRESHOLD_CRITICAL: float = _float("RISK_THRESHOLD_CRITICAL", "0.75")

RISK_LEVELS: tuple[str, ...] = ("low", "moderate", "high", "critical")


def risk_level(score: float) -> str:
    """Map a relative risk score to its level using the config thresholds."""
    if score >= RISK_THRESHOLD_CRITICAL:
        return "critical"
    if score >= RISK_THRESHOLD_HIGH:
        return "high"
    if score >= RISK_THRESHOLD_MODERATE:
        return "moderate"
    return "low"


# --------------------------------------------------------------------------- #
# Validation — fail fast on a bad .env instead of training on garbage          #
# --------------------------------------------------------------------------- #
def _validate() -> None:
    if not (STUDY_BBOX.lat_min < STUDY_BBOX.lat_max):
        raise ValueError("STUDY_BBOX: lat_min must be < lat_max")
    if not (STUDY_BBOX.lon_min < STUDY_BBOX.lon_max):
        raise ValueError("STUDY_BBOX: lon_min must be < lon_max")
    if DEDUP_MODE not in DEDUP_MODES:
        raise ValueError(
            f"DEDUP_MODE={DEDUP_MODE!r} must be one of {DEDUP_MODES}"
        )
    if not 0 <= H3_RESOLUTION <= 15:
        raise ValueError(f"H3_RESOLUTION={H3_RESOLUTION} must be in [0, 15]")
    if not (
        0.0
        <= RISK_THRESHOLD_MODERATE
        < RISK_THRESHOLD_HIGH
        < RISK_THRESHOLD_CRITICAL
        <= 1.0
    ):
        raise ValueError(
            "Risk thresholds must satisfy "
            "0 <= moderate < high < critical <= 1"
        )
    # Once .env claims an acquired boundary, the polygon MUST exist — a
    # missing file here would silently fall back to grid-building on nothing.
    if BOUNDARY_SOURCE != "provisional_bbox" and not BOUNDARY_PATH.is_file():
        raise ValueError(
            f"BOUNDARY_SOURCE={BOUNDARY_SOURCE!r} but BOUNDARY_PATH does not "
            f"exist: {BOUNDARY_PATH} — re-run python ml/src/fetch_boundary.py"
        )


_validate()


def summary() -> str:
    """Human-readable config dump (used by the ``__main__`` smoke test)."""
    lines = [
        f"REPO_ROOT          = {REPO_ROOT}",
        f"DATA_DIR           = {DATA_DIR}",
        f"DB_PATH            = {DB_PATH}",
        f"STUDY_BBOX         = {STUDY_BBOX}",
        f"BOUNDARY_SOURCE    = {BOUNDARY_SOURCE}",
        f"BOUNDARY_PATH      = {BOUNDARY_PATH} "
        f"({'exists' if BOUNDARY_PATH.is_file() else 'MISSING'})",
        f"H3_RESOLUTION      = {H3_RESOLUTION}",
        f"UTM_EPSG           = {UTM_EPSG}",
        f"RANDOM_SEED        = {RANDOM_SEED}",
        f"DEDUP_MODE         = {DEDUP_MODE}",
        "risk thresholds    = "
        f"low < {RISK_THRESHOLD_MODERATE} <= moderate < "
        f"{RISK_THRESHOLD_HIGH} <= high < "
        f"{RISK_THRESHOLD_CRITICAL} <= critical",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    print(summary())
