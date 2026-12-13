"""SQLAlchemy models — exact mirror of the Agent.md §4 schema.

Tables are CREATED by the ml pipeline (``ml/src/ingest.py`` /
``features.py`` / ``predict.py``); this module only maps them for reads.
No geometry columns: geometry lives as GeoJSON TEXT (risk_cells.geom_geojson)
or as precomputed UTM scalars (conflict_events.utm_x/utm_y) — no spatial
operations ever happen in the DB layer (§4).
"""
from __future__ import annotations

from sqlalchemy import Float, Index, Integer, PrimaryKeyConstraint, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.db import Base


class ConflictEvent(Base):
    __tablename__ = "conflict_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    lat: Mapped[float] = mapped_column(Float)
    lon: Mapped[float] = mapped_column(Float)
    year: Mapped[int] = mapped_column(Integer)
    source: Mapped[str] = mapped_column(String)
    attrs_json: Mapped[str | None] = mapped_column(Text)
    # EPSG:32646, computed at ingest — the backend never projects (§5)
    utm_x: Mapped[float | None] = mapped_column(Float)
    utm_y: Mapped[float | None] = mapped_column(Float)


class CellFeature(Base):
    """Static per-cell features written once by ml/src/features.py."""

    __tablename__ = "cell_features"

    cell_id: Mapped[str] = mapped_column(String, primary_key=True)
    dist_forest_km: Mapped[float] = mapped_column(Float)
    dist_road_km: Mapped[float] = mapped_column(Float)
    dist_rail_km: Mapped[float] = mapped_column(Float)
    dist_water_km: Mapped[float] = mapped_column(Float)
    dist_settlement_km: Mapped[float] = mapped_column(Float)
    elev_m: Mapped[float] = mapped_column(Float)
    slope_deg: Mapped[float] = mapped_column(Float)
    forest_frac: Mapped[float] = mapped_column(Float)
    dist_protected_area_km: Mapped[float | None] = mapped_column(Float)  # §4.5 v1.1
    centroid_utm_x: Mapped[float] = mapped_column(Float)
    centroid_utm_y: Mapped[float] = mapped_column(Float)


class RiskCell(Base):
    __tablename__ = "risk_cells"
    __table_args__ = (
        PrimaryKeyConstraint("cell_id", "year", "model_version"),
        Index("ix_risk_cells_year_level", "year", "risk_level"),
    )

    cell_id: Mapped[str] = mapped_column(String)
    year: Mapped[int] = mapped_column(Integer)
    model_version: Mapped[int] = mapped_column(Integer)
    geom_geojson: Mapped[str] = mapped_column(Text)  # Polygon, EPSG:4326
    risk_score: Mapped[float] = mapped_column(Float)
    risk_level: Mapped[str] = mapped_column(String)
    top_factors_json: Mapped[str | None] = mapped_column(Text)
    shap_json: Mapped[str | None] = mapped_column(Text)  # full [{feature,...}]


class ModelVersion(Base):
    __tablename__ = "model_versions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String, unique=True)
    trained_at: Mapped[str | None] = mapped_column(String)
    dedup_mode: Mapped[str | None] = mapped_column(String)
    metrics_json: Mapped[str | None] = mapped_column(Text)
    artifact_path: Mapped[str | None] = mapped_column(String)
    # canonical training feature order — /predict fallback builds features
    # in exactly this order (§5); never re-declared in backend code
    feature_order_json: Mapped[str | None] = mapped_column(Text)
