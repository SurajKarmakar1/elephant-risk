"""Pydantic request/response schemas — these ARE the /docs contracts."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str


class PredictRequest(BaseModel):
    lat: float = Field(ge=-90, le=90, description="WGS84 latitude")
    lon: float = Field(ge=-180, le=180, description="WGS84 longitude")
    year: int = Field(ge=2000, le=2100, description="target year to score")


class PredictResponse(BaseModel):
    """Relative risk score — NOT a calibrated attack probability (§4)."""

    cell_id: str
    risk_score: float
    risk_level: Literal["low", "moderate", "high", "critical"]
    top_factors: list[str]


class ShapEntry(BaseModel):
    feature: str
    value: float
    contribution: float  # SHAP value on the raw log-odds margin


class RiskProperties(BaseModel):
    cell_id: str
    year: int
    risk_score: float
    risk_level: str
    boundary: str
    top_factors: list[str]


class Feature(BaseModel):
    type: Literal["Feature"] = "Feature"
    geometry: dict[str, Any]
    properties: RiskProperties


class FeatureCollection(BaseModel):
    type: Literal["FeatureCollection"] = "FeatureCollection"
    features: list[Feature]


class ConflictProperties(BaseModel):
    year: int
    source: str


class ConflictFeature(BaseModel):
    type: Literal["Feature"] = "Feature"
    geometry: dict[str, Any]
    properties: ConflictProperties


class ConflictFeatureCollection(BaseModel):
    type: Literal["FeatureCollection"] = "FeatureCollection"
    features: list[ConflictFeature]


class HotspotCell(BaseModel):
    cell_id: str
    risk_score: float
    risk_level: str
    top_factors: list[str]


class HotspotsResponse(BaseModel):
    year: int
    model: str = "lgbm"
    factor_scope: str = "cell_contribution"
    cells: list[HotspotCell]


class ShapSummary(BaseModel):
    scope: str
    n_cell_years: int
    mean_abs_shap: dict[str, float]  # ordered by mean |SHAP| desc


class InsightsResponse(BaseModel):
    """Selected model feature summary and fixed held-out benchmark."""

    comparison: dict[str, Any] | None
    feature_summary: dict[str, Any]
    caveat: str
