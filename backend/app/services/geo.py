"""Geo service — read rows → build GeoJSON (Phase 4).

No spatial operations: ``risk_cells.geom_geojson`` is already a Polygon in
EPSG:4326 (written by ``ml/src/predict.py``); conflict points are plain
lat/lon columns. The ``boundary`` property (§4) is stamped from config so
every feature carries the boundary provenance.
"""
from __future__ import annotations

import json
from typing import Any, Iterable

from app import config
from app.models import ConflictEvent, RiskCell


def risk_feature(row: RiskCell) -> dict[str, Any]:
    """One risk cell → GeoJSON Feature (§4 property contract)."""
    return {
        "type": "Feature",
        "geometry": json.loads(row.geom_geojson),
        "properties": {
            "cell_id": row.cell_id,
            "year": int(row.year),
            "risk_score": float(row.risk_score),
            "risk_level": row.risk_level,
            "boundary": config.BOUNDARY_SOURCE,
            "top_factors": json.loads(row.top_factors_json or "[]"),
        },
    }


def risk_collection(rows: Iterable[RiskCell]) -> dict[str, Any]:
    return {"type": "FeatureCollection",
            "features": [risk_feature(r) for r in rows]}


def conflict_feature(row: ConflictEvent) -> dict[str, Any]:
    """One conflict record → GeoJSON Point (lon, lat order per RFC 7946)."""
    return {
        "type": "Feature",
        "geometry": {"type": "Point",
                     "coordinates": [float(row.lon), float(row.lat)]},
        "properties": {"year": int(row.year), "source": row.source},
    }


def conflict_collection(rows: Iterable[ConflictEvent]) -> dict[str, Any]:
    return {"type": "FeatureCollection",
            "features": [conflict_feature(r) for r in rows]}
