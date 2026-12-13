"""Phase 4 tests — every §5 endpoint + errors + the §7 parity gate.

Run from the repo root::

    python -m pytest backend/tests -q

Requires data/elephant.db + ml/models artifacts (Phase 1–3 must have run).
The ``app`` package is put on sys.path by ``tests/conftest.py``.
"""
from __future__ import annotations

import json
import sqlite3

import numpy as np
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app import config
from app.db import SessionLocal
from app.models import CellFeature, ModelVersion, RiskCell
from app.services.inference import STATIC_FEATURES, inference

# §7 mandated spot location (max-repeat: 78 rows)
SPOT_LAT, SPOT_LON = 26.847492, 92.746609
N_PARITY_SAMPLES = 30


@pytest.fixture(scope="module")
def client() -> TestClient:
    from app.main import app
    with TestClient(app) as c:  # `with` runs the lifespan (booster load)
        yield c


@pytest.fixture(scope="module")
def feature_order() -> list[str]:
    with SessionLocal() as s:
        mv = s.scalars(
            select(ModelVersion).order_by(ModelVersion.id.desc())
        ).first()
    assert mv is not None and mv.feature_order_json
    return json.loads(mv.feature_order_json)


def db_count(sql: str, params: tuple = ()) -> int:
    con = sqlite3.connect(config.DB_PATH)
    try:
        return con.execute(sql, params).fetchone()[0]
    finally:
        con.close()


# --------------------------------------------------------------------------- #
# /health + docs                                                              #
# --------------------------------------------------------------------------- #
def test_health(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_cors_allows_frontend_origin(client: TestClient) -> None:
    r = client.get("/health", headers={"Origin": config.FRONTEND_ORIGIN})
    assert r.headers.get("access-control-allow-origin") == \
        config.FRONTEND_ORIGIN


def test_openapi_lists_all_endpoints(client: TestClient) -> None:
    spec = client.get("/openapi.json").json()
    for path in ("/health", "/risk-map", "/predict", "/explain/{cell_id}",
                 "/conflicts", "/hotspots", "/insights"):
        assert path in spec["paths"], f"{path} missing from /docs schema"
    assert spec["info"]["title"] == "Elephant Risk API"
    # /docs must be served (Done-when)
    assert client.get("/docs").status_code == 200


# --------------------------------------------------------------------------- #
# /risk-map                                                                   #
# --------------------------------------------------------------------------- #
def test_risk_map_default_is_latest_full_grid(client: TestClient) -> None:
    r = client.get("/risk-map")
    assert r.status_code == 200
    fc = r.json()
    assert fc["type"] == "FeatureCollection"
    assert len(fc["features"]) == 12115
    years = {f["properties"]["year"] for f in fc["features"]}
    assert years == {2023}  # latest scored year by default
    for f in fc["features"][:200]:
        p = f["properties"]
        assert {"cell_id", "year", "risk_score", "risk_level", "boundary",
                "top_factors"} <= set(p)
        assert p["boundary"] == config.BOUNDARY_SOURCE
        ring = f["geometry"]["coordinates"][0]
        assert f["geometry"]["type"] == "Polygon" and ring[0] == ring[-1]


def test_risk_map_level_filter(client: TestClient) -> None:
    r = client.get("/risk-map?year=2023&level=critical")
    assert r.status_code == 200
    fc = r.json()
    assert fc["features"]
    assert all(f["properties"]["risk_level"] == "critical"
               for f in fc["features"])
    expected = db_count(
        "SELECT COUNT(*) FROM risk_cells WHERE year=2023 "
        "AND risk_level='critical'"
    )
    assert len(fc["features"]) == expected


def test_risk_map_unknown_year_404(client: TestClient) -> None:
    r = client.get("/risk-map?year=2011")  # export-gap year, no rows
    assert r.status_code == 404
    assert "detail" in r.json()


def test_risk_map_invalid_level_422(client: TestClient) -> None:
    r = client.get("/risk-map?level=extreme")
    assert r.status_code == 422
    assert "detail" in r.json()


def test_risk_map_out_of_range_year_422(client: TestClient) -> None:
    assert client.get("/risk-map?year=9999").status_code == 422


def test_risk_map_matches_geojson_file(client: TestClient) -> None:
    """/risk-map output must equal the file predict.py wrote (§4 parity)."""
    path = config.PREDICTIONS_DIR / "risk_2023.geojson"
    assert path.is_file(), "run python ml/src/predict.py first"
    on_disk = {f["properties"]["cell_id"]: f
               for f in json.loads(path.read_text(encoding="utf-8"))["features"]}
    api = client.get("/risk-map?year=2023").json()["features"]
    assert len(api) == len(on_disk)
    for f in api:
        ref = on_disk[f["properties"]["cell_id"]]
        assert f["properties"] == ref["properties"]
        assert f["geometry"] == ref["geometry"]


# --------------------------------------------------------------------------- #
# POST /predict                                                               #
# --------------------------------------------------------------------------- #
def test_predict_matches_stored_row(client: TestClient) -> None:
    r = client.post("/predict",
                    json={"lat": SPOT_LAT, "lon": SPOT_LON, "year": 2023})
    assert r.status_code == 200, r.text
    body = r.json()
    with SessionLocal() as s:
        row = s.scalars(select(RiskCell).where(
            RiskCell.cell_id == body["cell_id"], RiskCell.year == 2023
        )).one()
    assert body["cell_id"] == inference.resolve_cell(SPOT_LAT, SPOT_LON)
    assert body["risk_score"] == pytest.approx(row.risk_score, abs=1e-9)
    assert body["risk_level"] == row.risk_level
    assert body["top_factors"] == json.loads(row.top_factors_json)


@pytest.mark.parametrize("bad", [
    {"lat": 91.0, "lon": 92.7, "year": 2023},    # invalid lat
    {"lat": 26.8, "lon": 181.0, "year": 2023},   # invalid lon
    {"lat": -91.0, "lon": 92.7, "year": 2023},   # invalid lat (south)
    {"lat": 26.8, "lon": 92.7, "year": 1999},    # invalid year
    {"lat": 26.8, "lon": 92.7, "year": 2101},    # invalid year
])
def test_predict_invalid_input_422(client: TestClient, bad: dict) -> None:
    r = client.post("/predict", json=bad)
    assert r.status_code == 422, r.text
    assert "detail" in r.json()


def test_predict_outside_grid_404(client: TestClient) -> None:
    # far outside the study area: valid coordinates, unknown cell
    r = client.post("/predict", json={"lat": 20.0, "lon": 85.0, "year": 2023})
    assert r.status_code == 404
    assert "outside the study grid" in r.json()["detail"]


def test_predict_fallback_unobserved_year(client: TestClient,
                                          feature_order: list[str]) -> None:
    """No stored row for 2026 (never observed) -> §5 fallback scores it."""
    r = client.post("/predict",
                    json={"lat": SPOT_LAT, "lon": SPOT_LON, "year": 2026})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["cell_id"] == inference.resolve_cell(SPOT_LAT, SPOT_LON)
    assert 0.0 <= body["risk_score"] <= 1.0
    assert body["risk_level"] == config.risk_level(body["risk_score"])
    assert len(body["top_factors"]) == 3
    assert set(body["top_factors"]) <= set(feature_order)


# --------------------------------------------------------------------------- #
# /explain                                                                    #
# --------------------------------------------------------------------------- #
def test_explain_full_canonical_list(client: TestClient,
                                     feature_order: list[str]) -> None:
    cell = inference.resolve_cell(SPOT_LAT, SPOT_LON)
    r = client.get(f"/explain/{cell}?year=2023")
    assert r.status_code == 200, r.text
    entries = r.json()
    assert len(entries) == len(feature_order) == 9
    assert [e["feature"] for e in entries] == feature_order  # canonical order
    for e in entries:
        assert set(e) == {"feature", "value", "contribution"}
        assert isinstance(e["value"], (int, float))
        assert isinstance(e["contribution"], (int, float))


def test_explain_default_year_is_latest(client: TestClient) -> None:
    cell = inference.resolve_cell(SPOT_LAT, SPOT_LON)
    r = client.get(f"/explain/{cell}")
    assert r.status_code == 200
    assert len(r.json()) == 9


def test_explain_unknown_cell_404(client: TestClient) -> None:
    r = client.get("/explain/ffffffffffffffff?year=2023")
    assert r.status_code == 404
    assert "unknown cell_id" in r.json()["detail"]


def test_explain_known_cell_unknown_year_404(client: TestClient) -> None:
    cell = inference.resolve_cell(SPOT_LAT, SPOT_LON)
    r = client.get(f"/explain/{cell}?year=2011")  # export-gap year
    assert r.status_code == 404
    assert "no explanation" in r.json()["detail"]


# --------------------------------------------------------------------------- #
# /conflicts                                                                  #
# --------------------------------------------------------------------------- #
def test_conflicts_all_points(client: TestClient) -> None:
    r = client.get("/conflicts")
    assert r.status_code == 200
    fc = r.json()
    assert fc["type"] == "FeatureCollection"
    assert len(fc["features"]) == 5096  # §4 cleaned count
    f0 = fc["features"][0]
    assert f0["geometry"]["type"] == "Point"
    lon, lat = f0["geometry"]["coordinates"]
    assert 92.0 < lon < 94.0 and 26.0 < lat < 27.5  # (lng, lat) order
    assert {"year", "source"} <= set(f0["properties"])


def test_conflicts_year_filter(client: TestClient) -> None:
    r = client.get("/conflicts?year_from=2019&year_to=2021")
    assert r.status_code == 200
    years = [f["properties"]["year"] for f in r.json()["features"]]
    assert years and min(years) >= 2019 and max(years) <= 2021
    assert len(years) == db_count(
        "SELECT COUNT(*) FROM conflict_events "
        "WHERE year >= 2019 AND year <= 2021"
    )


def test_conflicts_invalid_range_422(client: TestClient) -> None:
    r = client.get("/conflicts?year_from=2022&year_to=2010")
    assert r.status_code == 422
    assert "detail" in r.json()


# --------------------------------------------------------------------------- #
# /hotspots                                                                   #
# --------------------------------------------------------------------------- #
def test_hotspots_sorted_desc_limit(client: TestClient) -> None:
    r = client.get("/hotspots?year=2023&limit=10")
    assert r.status_code == 200
    body = r.json()
    assert body["year"] == 2023
    cells = body["cells"]
    assert len(cells) == 10
    scores = [c["risk_score"] for c in cells]
    assert scores == sorted(scores, reverse=True)
    # matches DB top-10 exactly
    con = sqlite3.connect(config.DB_PATH)
    try:
        top = con.execute(
            "SELECT cell_id FROM risk_cells WHERE year=2023 "
            "ORDER BY risk_score DESC, cell_id LIMIT 10"
        ).fetchall()
    finally:
        con.close()
    assert [c["cell_id"] for c in cells] == [t[0] for t in top]


def test_hotspots_invalid_limit_422(client: TestClient) -> None:
    assert client.get("/hotspots?limit=0").status_code == 422
    assert client.get("/hotspots?limit=5000").status_code == 422


def test_hotspots_unknown_year_404(client: TestClient) -> None:
    assert client.get("/hotspots?year=2015").status_code == 404


# --------------------------------------------------------------------------- #
# /insights                                                                   #
# --------------------------------------------------------------------------- #
def test_insights_comparison_null_and_shap_summary(
    client: TestClient, feature_order: list[str]
) -> None:
    r = client.get("/insights")
    assert r.status_code == 200
    body = r.json()
    assert body["comparison"] is None  # Phase 6 fills this (§5)
    summary = body["shap_summary"]
    assert summary["n_cell_years"] == 145380
    assert set(summary["mean_abs_shap"]) == set(feature_order)
    assert all(v > 0 for v in summary["mean_abs_shap"].values())
    # ordered by mean |SHAP| descending
    vals = list(summary["mean_abs_shap"].values())
    assert vals == sorted(vals, reverse=True)
    assert "not calibrated" in body["caveat"]


# --------------------------------------------------------------------------- #
# §7 PARITY: /predict fallback == pipeline for the same cell-year             #
# --------------------------------------------------------------------------- #
def test_parity_fallback_matches_pipeline(client: TestClient,          # noqa: F811
                                          feature_order: list[str]) -> None:
    """The §7 gate: fallback features/score for an existing cell-year must
    equal the pipeline's — statics vs features.parquet (the same source
    that fed cell_features), density vs the stored column, and the
    resulting score vs risk_cells. ``client`` just guarantees the lifespan
    loaded the booster."""
    # reference: the pipeline's canonical features.parquet
    tbl = pq.read_table(
        config.PROCESSED_DIR / "features.parquet",
        columns=["cell_id", "year", *feature_order],
    )
    cells = tbl.column("cell_id").to_pylist()
    years = tbl.column("year").to_pylist()
    cols = {f: tbl.column(f).to_pylist() for f in feature_order}

    with SessionLocal() as s:
        keys = [(r.cell_id, r.year) for r in s.execute(
            select(RiskCell.cell_id, RiskCell.year)
        )]
        rng = np.random.default_rng(42)
        sample = [keys[i] for i in rng.choice(len(keys), N_PARITY_SAMPLES,
                                              replace=False)]
        # single pass: pull the pipeline rows for the sample only
        want = set(sample)
        ref = {
            (cells[i], years[i]): {f: cols[f][i] for f in feature_order}
            for i in range(len(cells)) if (cells[i], years[i]) in want
        }
        assert len(ref) == N_PARITY_SAMPLES

        for cell_id, year in sample:
            expected = ref[(cell_id, year)]
            # fallback path: cell_features statics + rebuilt density
            scored = inference.fallback(cell_id, year)
            fb = scored.features

            # 1. static features byte-identical (float64 == SQLite REAL)
            for f in STATIC_FEATURES:
                assert fb[f] == expected[f], (
                    f"{cell_id}/{year} {f}: fallback {fb[f]} "
                    f"!= pipeline {expected[f]}"
                )
            # 2. rebuilt density == stored pipeline density
            assert fb["past_conflict_density"] == \
                expected["past_conflict_density"], (
                    f"{cell_id}/{year} density fallback "
                    f"{fb['past_conflict_density']} != "
                    f"{expected['past_conflict_density']}"
                )
            # 3. score on the same trees == the pipeline's stored score
            row = s.scalars(select(RiskCell).where(
                RiskCell.cell_id == cell_id, RiskCell.year == year
            )).one()
            assert scored.risk_score == pytest.approx(row.risk_score,
                                                      abs=1e-9), (
                f"{cell_id}/{year} score fallback {scored.risk_score} "
                f"!= pipeline {row.risk_score}"
            )


def test_density_brute_force_agrees_with_ckdtree(client: TestClient) -> None:
    """Independent check of the §5 density rule (radius + STRICT year <
    target + dedup) without cKDTree — catches tree/index mistakes."""
    con = sqlite3.connect(config.DB_PATH)
    try:
        rows = con.execute(
            "SELECT lat, lon, source, year, utm_x, utm_y FROM conflict_events"
        ).fetchall()
    finally:
        con.close()
    seen: set[tuple] = set()
    deduped = []
    for r in rows:
        key = (r[0], r[1], r[2], r[3])
        if key not in seen:
            seen.add(key)
            deduped.append(r)
    xy = np.array([(r[4], r[5]) for r in deduped], dtype=float)
    yr = np.array([r[3] for r in deduped], dtype=int)

    con = sqlite3.connect(config.DB_PATH)
    try:
        cells = con.execute(
            "SELECT cell_id, centroid_utm_x, centroid_utm_y "
            "FROM cell_features LIMIT 25"
        ).fetchall()
    finally:
        con.close()
    for cell_id, cx, cy in cells:
        for target in (2010, 2020, 2026):
            d = np.hypot(xy[:, 0] - cx, xy[:, 1] - cy)
            brute = int(np.count_nonzero((d <= 10_000.0) & (yr < target)))
            tree = inference.past_density(cx, cy, target)
            assert tree == brute, (
                f"{cell_id} year {target}: cKDTree {tree} != brute {brute}"
            )
