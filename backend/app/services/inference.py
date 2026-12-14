"""Inference service — loads LightGBM ONCE at app startup (Phase 4).

Two paths to a score (§5):

  1. **Precomputed row** — ``risk_cells`` written by ``ml/src/predict.py``
     for every (grid cell x observed year). This is the normal path.
  2. **Fallback** for a cell-year with no stored row (e.g. an unobserved
     year): static features from ``cell_features`` + ``past_conflict_density``
     rebuilt from ``conflict_events.utm_x/utm_y`` with a scipy ``cKDTree``
     (radius 10 km, STRICT ``year < target``, dedup mode from
     ``model_versions.dedup_mode``) — a pure reimplementation of
     ``ml/src/past_density.py`` WITHOUT importing it (§3: no cross-imports,
     no pandas in backend/, never reads data/external/, never projects).

Feature order always comes from ``model_versions.feature_order_json`` —
never re-declared here (§5). ``num_iteration`` matches the pipeline
(``ml/models/train_summary.json``) so fallback scores are on exactly the
same trees as the stored ones.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import h3
import lightgbm as lgb
import numpy as np
from scipy.spatial import cKDTree
from sqlalchemy import select

from app import config
from app.db import SessionLocal
from app.models import CellFeature, ConflictEvent, ModelVersion, RiskCell

RADIUS_M = 10_000.0  # §4.5: 10 km
STATIC_FEATURES = (
    "dist_forest_km", "dist_road_km", "dist_rail_km", "dist_water_km",
    "dist_settlement_km", "elev_m", "slope_deg", "forest_frac",
)


class CellOutsideGrid(Exception):
    """lat/lon resolves to an H3 cell that is not in the study grid."""


@dataclass
class ScoredCell:
    cell_id: str
    risk_score: float
    risk_level: str
    top_factors: list[str]
    source: str  # "stored" | "fallback"
    features: dict[str, float] = field(default_factory=dict)


class InferenceService:
    """Loaded once in the FastAPI lifespan; then read-only."""

    def __init__(self) -> None:
        self.booster: lgb.Booster | None = None
        self.feature_order: list[str] = []
        self.dedup_mode: str = "deduped"
        self.best_iteration: int = -1
        self._events_xy: np.ndarray | None = None   # UTM, deduped (fixed mode)
        self._events_year: np.ndarray | None = None
        self._tree: cKDTree | None = None

    # ------------------------------------------------------------------ #
    # Startup                                                            #
    # ------------------------------------------------------------------ #
    def load(self) -> None:
        if not config.MODEL_PATH.is_file():
            raise FileNotFoundError(
                f"model artifact missing: {config.MODEL_PATH} "
                "— run python ml/src/train_lgbm.py"
            )
        self.booster = lgb.Booster(model_file=str(config.MODEL_PATH))

        # num_iteration must match the pipeline for score parity — the txt
        # holds exactly the best trees; the value is read from the training
        # summary in ml/models/ (an allowed ml<->backend artifact, §4).
        self.best_iteration = -1
        if config.TRAIN_SUMMARY_PATH.is_file():
            summary = json.loads(
                config.TRAIN_SUMMARY_PATH.read_text(encoding="utf-8")
            )
            best = int(summary.get("best_iteration", -1))
            self.best_iteration = best if best > 0 else -1

        with SessionLocal() as s:
            mv = s.scalars(
                select(ModelVersion).order_by(ModelVersion.id.desc())
            ).first()
            if mv is None or not mv.feature_order_json:
                raise RuntimeError(
                    "model_versions has no registered model — "
                    "run python ml/src/predict.py first"
                )
            self.feature_order = json.loads(mv.feature_order_json)
            self.dedup_mode = mv.dedup_mode or "deduped"
            rows = s.execute(
                select(ConflictEvent.lat, ConflictEvent.lon,
                       ConflictEvent.source, ConflictEvent.year,
                       ConflictEvent.utm_x, ConflictEvent.utm_y)
            ).all()

        # Dedup BEFORE caching — mirrors past_density.py's pandas
        # drop_duplicates(subset=["lat","lon","source","year"]) keeping the
        # first occurrence, without pandas.
        if self.dedup_mode == "deduped":
            seen: set[tuple] = set()
            kept = []
            for r in rows:
                key = (r.lat, r.lon, r.source, r.year)
                if key not in seen:
                    seen.add(key)
                    kept.append(r)
        elif self.dedup_mode == "repeats_as_intensity":
            kept = list(rows)
        else:
            raise ValueError(f"unknown dedup_mode: {self.dedup_mode!r}")

        self._events_xy = np.array([(r.utm_x, r.utm_y) for r in kept],
                                   dtype=float)
        self._events_year = np.array([r.year for r in kept], dtype=int)
        self._tree = cKDTree(self._events_xy) if len(self._events_xy) else None

    # ------------------------------------------------------------------ #
    # §5 fallback density (pure reimplementation of past_density.py)      #
    # ------------------------------------------------------------------ #
    def past_density(self, utm_x: float, utm_y: float, year: int) -> int:
        """Events within 10 km (UTM 46N) with STRICT ``year < target``.

        Equivalent to the pipeline's filter-then-query order: neighbours of
        the centroid are found once, then the strict year test is applied —
        same result set, and ``<=`` would leak the target year (§3 rule 3).
        """
        if self._tree is None:
            return 0
        idx = self._tree.query_ball_point([utm_x, utm_y], r=RADIUS_M)
        if not idx:
            return 0
        return int(np.count_nonzero(
            self._events_year[np.asarray(idx, dtype=int)] < year
        ))

    # ------------------------------------------------------------------ #
    # Scoring                                                            #
    # ------------------------------------------------------------------ #
    @staticmethod
    def resolve_cell(lat: float, lon: float) -> str:
        return h3.latlng_to_cell(lat, lon, config.H3_RESOLUTION)

    def predict(self, lat: float, lon: float, year: int) -> ScoredCell:
        cell_id = self.resolve_cell(lat, lon)
        with SessionLocal() as s:
            lgbm_version_id = s.scalar(
                select(ModelVersion.id).where(ModelVersion.name == "lgbm_latest")
            )
            row = s.scalars(
                select(RiskCell).where(
                    RiskCell.cell_id == cell_id,
                    RiskCell.year == year,
                    RiskCell.model_version == lgbm_version_id,
                )
            ).first()
            if row is not None:
                return ScoredCell(
                    cell_id=cell_id,
                    risk_score=float(row.risk_score),
                    risk_level=row.risk_level,
                    top_factors=json.loads(row.top_factors_json or "[]"),
                    source="stored",
                )
        return self.fallback(cell_id, year)

    def fallback(self, cell_id: str, year: int) -> ScoredCell:
        """§5 fallback path — also exercised directly by the §7 parity test."""
        with SessionLocal() as s:
            cf = s.get(CellFeature, cell_id)
            if cf is None:
                raise CellOutsideGrid(cell_id)
            statics = {f: float(getattr(cf, f)) for f in STATIC_FEATURES}
            cx, cy = float(cf.centroid_utm_x), float(cf.centroid_utm_y)

        features = {
            **statics,
            "past_conflict_density": float(self.past_density(cx, cy, year)),
        }
        return self._score(cell_id, features, source="fallback")

    def _score(self, cell_id: str, features: dict[str, float],
               source: str) -> ScoredCell:
        if self.booster is None:
            raise RuntimeError("service not loaded — lifespan did not run")
        missing = [f for f in self.feature_order if f not in features]
        if missing:
            raise KeyError(f"missing features: {missing}")
        vec = np.array([[features[f] for f in self.feature_order]],
                       dtype=float)
        raw = self.booster.predict(vec, num_iteration=self.best_iteration)
        score = round(float(raw[0]), 6)
        # LightGBM's built-in TreeSHAP (pred_contrib) — identical algorithm
        # to shap's TreeExplainer, no shap dependency in backend/requirements
        contrib = self.booster.predict(
            vec, num_iteration=self.best_iteration, pred_contrib=True
        )[0]
        top = [
            self.feature_order[j]
            for j in sorted(range(len(self.feature_order)),
                            key=lambda j: (-abs(float(contrib[j])), j))[:3]
        ]
        return ScoredCell(
            cell_id=cell_id,
            risk_score=score,
            risk_level=config.risk_level(score),
            top_factors=top,
            source=source,
            features=features,
        )


# module-level singleton — loaded once by the FastAPI lifespan
inference = InferenceService()
