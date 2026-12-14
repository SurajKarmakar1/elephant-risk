"""The §5 API contract — build exactly these endpoints.

Errors are JSON ``{detail}`` with proper status codes; validation failures
(bad lat/lon/year) are FastAPI 422s from the pydantic schemas.
"""
from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from sqlalchemy import func, select

from app import config
from app.db import SessionLocal
from app.models import ConflictEvent, ModelVersion, RiskCell
from app.schemas import (
    ConflictFeatureCollection,
    FeatureCollection,
    HealthResponse,
    HotspotCell,
    HotspotsResponse,
    InsightsResponse,
    PredictRequest,
    PredictResponse,
    ShapEntry,
    ShapSummary,
)
from app.services import geo
from app.services.inference import CellOutsideGrid, inference

router = APIRouter()

INSIGHTS_CAVEAT = (
    "Feature influence method depends on the selected model; values describe "
    "ranking behavior, not calibrated attack probabilities. Background cells "
    "are sampled pseudo-absences, never verified negatives."
)
_shap_summary_cache: ShapSummary | None = None


@router.get("/health", response_model=HealthResponse,
           summary="Liveness probe")
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@router.get("/risk-map", response_model=FeatureCollection,
           summary="GeoJSON FeatureCollection of risk hexagons")
def risk_map(
    year: int | None = Query(None, ge=2000, le=2100,
                             description="default: latest scored year"),
    model: str = Query("lgbm", description="lgbm|logistic_regression|random_forest"),
    level: str | None = Query(None,
                              description="low|moderate|high|critical filter"),
) -> dict[str, Any]:
    model_versions = {
        "lgbm": "lgbm_latest",
        "logistic_regression": "logistic_regression_latest",
        "random_forest": "random_forest_latest",
    }
    if model not in model_versions:
        raise HTTPException(422, f"invalid model {model!r}; must be one of {tuple(model_versions)}")
    if level is not None and level not in config.RISK_LEVELS:
        raise HTTPException(
            422, f"invalid level {level!r}; must be one of {config.RISK_LEVELS}"
        )
    with SessionLocal() as s:
        version = s.scalar(select(ModelVersion).where(ModelVersion.name == model_versions[model]))
        if version is None:
            raise HTTPException(404, f"no map scores for model {model!r}; run python ml/src/score_benchmark_maps.py")
        if year is None:
            year = s.scalar(select(func.max(RiskCell.year)).where(RiskCell.model_version == version.id))
            if year is None:
                raise HTTPException(404, "no risk data — run ml/src/predict.py")
        n_year = s.scalar(
            select(func.count()).where(RiskCell.year == year,
                                       RiskCell.model_version == version.id)
        )
        if not n_year:
            raise HTTPException(404, f"no risk data for year {year}")
        q = select(RiskCell).where(RiskCell.year == year,
                                   RiskCell.model_version == version.id)
        if level is not None:
            q = q.where(RiskCell.risk_level == level)
        rows = s.scalars(q.order_by(RiskCell.cell_id)).all()
    return geo.risk_collection(rows)


@router.post("/predict", response_model=PredictResponse,
            summary="Score one lat/lon/year (stored row or §5 fallback)")
def predict(req: PredictRequest) -> PredictResponse:
    try:
        scored = inference.predict(req.lat, req.lon, req.year)
    except CellOutsideGrid as exc:
        raise HTTPException(
            404, f"cell {exc.args[0]} is outside the study grid"
        ) from exc
    return PredictResponse(
        cell_id=scored.cell_id,
        risk_score=scored.risk_score,
        risk_level=scored.risk_level,
        top_factors=scored.top_factors,
    )


@router.get("/explain/{cell_id}", response_model=list[ShapEntry],
           summary="Cell contributions for the selected supported model")
def explain(
    cell_id: str,
    year: int | None = Query(None, ge=2000, le=2100,
                             description="default: cell's latest year"),
    model: str = Query("lgbm", description="lgbm|logistic_regression|random_forest"),
) -> list[dict[str, Any]]:
    model_versions = {
        "lgbm": "lgbm_latest",
        "logistic_regression": "logistic_regression_latest",
        "random_forest": "random_forest_latest",
    }
    if model not in model_versions:
        raise HTTPException(422, f"invalid model {model!r}; must be one of {tuple(model_versions)}")
    if model == "random_forest":
        raise HTTPException(404, "Random Forest map uses global feature importance; no per-cell contributions are stored")
    with SessionLocal() as s:
        lgbm_version = s.scalar(
            select(ModelVersion).where(ModelVersion.name == model_versions[model])
        )
        if lgbm_version is None:
            raise HTTPException(404, "LightGBM explanations are not available")
        if year is None:
            year = s.scalar(
                select(func.max(RiskCell.year)).where(
                    RiskCell.cell_id == cell_id,
                    RiskCell.model_version == lgbm_version.id,
                )
            )
            if year is None:
                raise HTTPException(404, f"unknown cell_id {cell_id!r}")
        row = s.scalars(
            select(RiskCell).where(RiskCell.cell_id == cell_id,
                                   RiskCell.year == year,
                                   RiskCell.model_version == lgbm_version.id)
        ).first()
        if row is None:
            known = s.scalar(
                select(func.count()).where(RiskCell.cell_id == cell_id,
                                           RiskCell.model_version == lgbm_version.id)
            )
            if not known:
                raise HTTPException(404, f"unknown cell_id {cell_id!r}")
            raise HTTPException(
                404, f"no explanation stored for {cell_id!r} year {year}"
            )
        shap_json = row.shap_json
    if not shap_json:
        raise HTTPException(
            404, f"no cell contributions stored for {cell_id!r} year {year} "
                 f"for model {model!r}"
        )
    return json.loads(shap_json)


@router.get("/conflicts", response_model=ConflictFeatureCollection,
           summary="GeoJSON of historical conflict points")
def conflicts(
    year_from: int | None = Query(None, ge=2000, le=2100),
    year_to: int | None = Query(None, ge=2000, le=2100),
) -> dict[str, Any]:
    if year_from is not None and year_to is not None and year_from > year_to:
        raise HTTPException(
            422, f"year_from ({year_from}) must be <= year_to ({year_to})"
        )
    with SessionLocal() as s:
        q = select(ConflictEvent)
        if year_from is not None:
            q = q.where(ConflictEvent.year >= year_from)
        if year_to is not None:
            q = q.where(ConflictEvent.year <= year_to)
        rows = s.scalars(q.order_by(ConflictEvent.year, ConflictEvent.id)).all()
    return geo.conflict_collection(rows)


@router.get("/hotspots", response_model=HotspotsResponse,
           summary="Top-N cells sorted by risk_score")
def hotspots(
    year: int | None = Query(None, ge=2000, le=2100,
                             description="default: latest scored year"),
    limit: int = Query(20, ge=1, le=1000),
    model: str = Query("lgbm", description="lgbm|logistic_regression|random_forest"),
) -> dict[str, Any]:
    model_versions = {
        "lgbm": ("lgbm_latest", "cell_contribution"),
        "logistic_regression": ("logistic_regression_latest", "cell_contribution"),
        "random_forest": ("random_forest_latest", "global_feature_importance"),
    }
    if model not in model_versions:
        raise HTTPException(422, f"invalid model {model!r}; must be one of {tuple(model_versions)}")
    with SessionLocal() as s:
        lgbm_version = s.scalar(
            select(ModelVersion).where(ModelVersion.name == model_versions[model][0])
        )
        if lgbm_version is None:
            raise HTTPException(404, f"no scores for {model}; run ml/src/score_benchmark_maps.py")
        if year is None:
            year = s.scalar(select(func.max(RiskCell.year)).where(
                RiskCell.model_version == lgbm_version.id
            ))
            if year is None:
                raise HTTPException(404, "no risk data — run ml/src/predict.py")
        n_year = s.scalar(select(func.count()).where(
            RiskCell.year == year,
            RiskCell.model_version == lgbm_version.id,
        ))
        if not n_year:
            raise HTTPException(404, f"no risk data for year {year}")
        rows = s.scalars(
            select(RiskCell)
            .where(RiskCell.year == year,
                   RiskCell.model_version == lgbm_version.id)
            .order_by(RiskCell.risk_score.desc(), RiskCell.cell_id)
            .limit(limit)
        ).all()
    return {
        "year": year,
        "model": model,
        "factor_scope": model_versions[model][1],
        "cells": [
            HotspotCell(
                cell_id=r.cell_id,
                risk_score=float(r.risk_score),
                risk_level=r.risk_level,
                top_factors=json.loads(r.top_factors_json or "[]"),
            )
            for r in rows
        ],
    }


def _global_shap_summary() -> ShapSummary:
    """Mean |SHAP| per feature over LightGBM's scored cell-years (§5 /insights).

    Streams shap_json straight from the DB (100 MB — never held in memory
    at once) and caches the aggregate for the process lifetime; the model
    and its explanations are immutable at runtime.
    """
    sums: dict[str, float] = {}
    n = 0
    with SessionLocal() as s:
        lgbm_id = s.scalar(select(ModelVersion.id).where(ModelVersion.name == "lgbm_latest"))
        for (shap_json,) in s.execute(
            select(RiskCell.shap_json).where(RiskCell.model_version == lgbm_id)
        ):
            if not shap_json:
                continue
            for e in json.loads(shap_json):
                sums[e["feature"]] = sums.get(e["feature"], 0.0) \
                    + abs(e["contribution"])
            n += 1
    return ShapSummary(
        scope="all scored cell-years",
        n_cell_years=n,
        mean_abs_shap={k: round(v / n, 6) for k, v in
                       sorted(sums.items(), key=lambda kv: -kv[1])},
    )


@router.get("/insights", response_model=InsightsResponse,
           summary="Selected model feature influence + fixed held-out benchmark")
def insights(
    model: str = Query("lgbm", description="lgbm|logistic_regression|random_forest"),
) -> dict[str, Any]:
    global _shap_summary_cache
    model_versions = ("lgbm", "logistic_regression", "random_forest")
    if model not in model_versions:
        raise HTTPException(422, f"invalid model {model!r}; must be one of {model_versions}")
    if model == "lgbm":
        if _shap_summary_cache is None:
            _shap_summary_cache = _global_shap_summary()
        feature_summary = {
            "method": "mean absolute SHAP contribution",
            "n_cell_years": _shap_summary_cache.n_cell_years,
            "values": _shap_summary_cache.mean_abs_shap,
        }
    else:
        if not config.MODEL_FEATURE_SUMMARY_PATH.is_file():
            raise HTTPException(404, "model feature summary missing; run ml/src/score_benchmark_maps.py")
        feature_summary = json.loads(
            config.MODEL_FEATURE_SUMMARY_PATH.read_text(encoding="utf-8")
        )[model]
    metrics = None
    if config.METRICS_PATH.is_file():
        metrics = json.loads(config.METRICS_PATH.read_text(encoding="utf-8"))
    return {
        "comparison": metrics.get("evaluation") if metrics else None,
        "feature_summary": feature_summary,
        "caveat": INSIGHTS_CAVEAT,
    }
