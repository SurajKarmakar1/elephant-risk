"""Phase 1 task 3 — features: per-cell distances, terrain, forest, past density.

Builds Agent.md §4 ``data/processed/features.parquet`` — one row per (cell, year)
for ALL study-bbox cells x all observed years — plus the static per-cell rows of
the ``cell_features`` table (§4 schema) in elephant.db.

Algorithms (§4.5 — ALL math in EPSG:32646, never in degrees):
  - OSM layers are clipped to the study bbox FIRST, reprojected to UTM 46N,
    nearest-feature distance via Shapely 2 STRtree -> dist_*_km.
    Empty layer -> column dropped + logged. Never NaN (§4.5).
  - DEM (4 Copernicus tiles) mosaic -> UTM 30 m grid; Horn 3x3 slope computed
    on that grid; elev_m / slope_deg = zonal means per hex (rasterstats).
  - forest_frac = zonal mean of the WorldCover class-10 (tree cover) mask on
    the same UTM grid (share of forest pixels per hex).
  - past_conflict_density from ``past_density.py`` (cKDTree, 10 km, events with
    year STRICTLY < target, dedup mode from config) — leakage-safe (§3 rule 3).

Staleness note (documented per §4.5): covariates are a single ~2026 snapshot,
so every year's map is a hindcast under current conditions. Across the
2011-2018 export gap, past_conflict_density for 2019+ only sees 2004-2010
events — the feature is stale across the gap by design, never interpolated.

Run from the repo root::

    python ml/src/features.py
"""
from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
from datetime import date
from pathlib import Path

import geopandas as gpd
import h3
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject, transform_bounds
from rasterstats import zonal_stats
from shapely import STRtree, distance
from shapely.geometry import Polygon, box

import config  # ml/src/ on sys.path when run as a script
import past_density

GRID_PQ = config.PROCESSED_DIR / "grid.parquet"
EVENTS_PQ = config.PROCESSED_DIR / "conflict_points.parquet"
OUT_PQ = config.PROCESSED_DIR / "features.parquet"
LOG_JSON = config.PROCESSED_DIR / "features_log.json"

OSM_LAYERS = ("forest", "road", "rail", "water", "settlement")
DEM_RES_M = 30.0  # working resolution of the UTM grid (≈ source GLO-30)
PAD_M = 1000.0  # pad UTM grid so edge hexes are fully covered
NODATA = -9999.0
FOREST_CLASS = 10  # ESA WorldCover tree cover

# Canonical feature column order (recorded later in model_versions.feature_order_json)
STATIC_FEATURES = [
    "dist_forest_km", "dist_road_km", "dist_rail_km",
    "dist_water_km", "dist_settlement_km",
    "elev_m", "slope_deg", "forest_frac",
]


# --------------------------------------------------------------------------- #
# Grid geometry (UTM)                                                         #
# --------------------------------------------------------------------------- #
def hexes_utm(cell_ids: list[str]) -> gpd.GeoDataFrame:
    """Hex polygons for the cell ids, in EPSG:32646 (v4 boundary is lat,lng!)."""
    rings = [
        [(lng, lat) for lat, lng in h3.cell_to_boundary(c)]  # swap to GeoJSON order
        for c in cell_ids
    ]
    gdf = gpd.GeoDataFrame(
        {"cell_id": cell_ids}, geometry=[Polygon(r) for r in rings], crs="EPSG:4326"
    )
    return gdf.to_crs(epsg=config.UTM_EPSG)


def centroids_utm(cell_ids: list[str]) -> tuple[np.ndarray, np.ndarray, gpd.GeoSeries]:
    """Hex centroids as UTM (x, y) arrays plus a GeoSeries of point geometries."""
    latlngs = [h3.cell_to_latlng(c) for c in cell_ids]
    pts = gpd.GeoSeries(
        gpd.points_from_xy([ll[1] for ll in latlngs], [ll[0] for ll in latlngs]),
        crs="EPSG:4326",
    ).to_crs(epsg=config.UTM_EPSG)
    return pts.x.to_numpy(), pts.y.to_numpy(), pts


# --------------------------------------------------------------------------- #
# OSM distances (clip to bbox FIRST — §4.5)                                   #
# --------------------------------------------------------------------------- #
def layer_geoms_utm(name: str) -> tuple[gpd.GeoSeries | None, str]:
    """One OSM layer, clipped to the study bbox, reprojected to UTM 46N."""
    path = config.OSM_DIR / f"{name}.geojson"
    if not path.is_file():
        return None, "file missing"
    gdf = gpd.read_file(path)
    if gdf.empty:
        return None, "layer empty"
    b = config.STUDY_BBOX
    gdf = gpd.clip(gdf, box(b.lon_min, b.lat_min, b.lon_max, b.lat_max))
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty]
    if gdf.empty:
        return None, "empty after bbox clip"
    geoms = gdf.to_crs(epsg=config.UTM_EPSG).geometry.reset_index(drop=True)
    return geoms, f"{len(geoms):,} features"


def nearest_dist_km(geoms: gpd.GeoSeries, pts: gpd.GeoSeries) -> np.ndarray:
    """Distance from every centroid to the nearest geometry, in km (§4.5)."""
    tree = STRtree(geoms.to_numpy())
    idx = tree.nearest(pts.to_numpy())
    return distance(pts.to_numpy(), geoms.to_numpy()[idx]) / 1000.0


# --------------------------------------------------------------------------- #
# Rasters: DEM mosaic + Horn slope, WorldCover forest mask                    #
# --------------------------------------------------------------------------- #
def utm_grid_bounds() -> tuple[float, float, float, float]:
    """Study bbox -> padded, 30 m-snapped bounds in EPSG:32646."""
    b = config.STUDY_BBOX
    left, bottom, right, top = transform_bounds(
        "EPSG:4326", f"EPSG:{config.UTM_EPSG}",
        b.lon_min, b.lat_min, b.lon_max, b.lat_max, densify_pts=21,
    )
    left, bottom = left - PAD_M, bottom - PAD_M
    right, top = right + PAD_M, top + PAD_M
    left = np.floor(left / DEM_RES_M) * DEM_RES_M
    bottom = np.floor(bottom / DEM_RES_M) * DEM_RES_M
    right = np.ceil(right / DEM_RES_M) * DEM_RES_M
    top = np.ceil(top / DEM_RES_M) * DEM_RES_M
    return float(left), float(bottom), float(right), float(top)


def warp_tiles_to_utm(tiles: list[Path], dtype: np.dtype, fill) -> tuple[
    np.ndarray, rasterio.Affine
]:
    """Mosaic GeoTIFF tiles onto the shared padded UTM grid (tiles don't overlap)."""
    left, bottom, right, top = utm_grid_bounds()
    w = int(round((right - left) / DEM_RES_M))
    h = int(round((top - bottom) / DEM_RES_M))
    transform = from_origin(left, top, DEM_RES_M, DEM_RES_M)
    dest = np.full((h, w), fill, dtype=dtype)
    for tile in tiles:
        with rasterio.open(tile) as src:
            reproject(
                source=rasterio.band(src, 1),
                destination=dest,
                dst_transform=transform,
                dst_crs=f"EPSG:{config.UTM_EPSG}",
                src_nodata=src.nodata,
                resampling=Resampling.bilinear if dtype == np.float32
                else Resampling.nearest,
                init_dest_nodata=False,  # keep earlier tiles' pixels
            )
    return dest, transform


def horn_slope_deg(dem: np.ndarray, res_m: float) -> np.ndarray:
    """Horn (1981) 3x3 slope in degrees on the UTM grid (§4.5)."""
    p = np.pad(dem.astype(np.float64), 1, mode="edge")
    a, b, c = p[:-2, :-2], p[:-2, 1:-1], p[:-2, 2:]
    d, _, f = p[1:-1, :-2], p[1:-1, 1:-1], p[1:-1, 2:]
    g, h, i = p[2:, :-2], p[2:, 1:-1], p[2:, 2:]
    dzdx = ((c + 2 * f + i) - (a + 2 * d + g)) / (8 * res_m)
    dzdy = ((g + 2 * h + i) - (a + 2 * b + c)) / (8 * res_m)
    slope = np.degrees(np.arctan(np.hypot(dzdx, dzdy)))
    invalid = np.zeros_like(dem, dtype=bool)
    for nb in (a, b, c, d, f, g, h, i):
        invalid |= nb == NODATA
    invalid |= dem == NODATA
    slope[invalid] = NODATA
    return slope.astype(np.float32)


def write_tif(path: Path, arr: np.ndarray, transform: rasterio.Affine) -> None:
    with rasterio.open(
        path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1],
        count=1, dtype=arr.dtype, crs=f"EPSG:{config.UTM_EPSG}",
        transform=transform, nodata=NODATA, compress="deflate",
    ) as dst:
        dst.write(arr, 1)


def zonal_mean(hexes: gpd.GeoDataFrame, tif: Path) -> np.ndarray:
    """Mean of ``tif`` per hex polygon — NaN is never allowed through (§4.5)."""
    stats = zonal_stats(
        hexes.geometry, str(tif), stats=["mean"], nodata=NODATA, all_touched=False
    )
    vals = np.array(
        [np.nan if s["mean"] is None else s["mean"] for s in stats], dtype=float
    )
    n_bad = int(np.isnan(vals).sum())
    if n_bad:
        raise SystemExit(
            f"FAIL: {n_bad} hex(es) have no valid pixels in {tif.name} "
            "(zonal stats returned NaN — grid/coverage mismatch)"
        )
    return vals


# --------------------------------------------------------------------------- #
# DB: static per-cell features (§4 cell_features schema)                      #
# --------------------------------------------------------------------------- #
def write_cell_features(df: pd.DataFrame) -> int:
    """Full refresh of cell_features (idempotent). dist_protected_area_km stays
    NULL until the optional v1.1 protected-area layer is fetched (§4.5)."""
    config.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(config.DB_PATH)
    try:
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS cell_features(
                cell_id TEXT PRIMARY KEY,
                dist_forest_km REAL, dist_road_km REAL, dist_rail_km REAL,
                dist_water_km REAL, dist_settlement_km REAL,
                elev_m REAL, slope_deg REAL, forest_frac REAL,
                dist_protected_area_km REAL,
                centroid_utm_x REAL, centroid_utm_y REAL
            )
            """
        )
        con.execute("DELETE FROM cell_features")
        cols = [c for c in df.columns if c != "cell_id"]
        sql = (
            "INSERT INTO cell_features (cell_id, "
            + ", ".join(cols)
            + ") VALUES (?, "
            + ", ".join("?" * len(cols))
            + ")"
        )
        rows = [tuple(r) for r in df.itertuples(index=False, name=None)]
        con.executemany(sql, rows)
        con.commit()
        return len(rows)
    finally:
        con.close()


# --------------------------------------------------------------------------- #
# Main                                                                        #
# --------------------------------------------------------------------------- #
def main() -> int:
    grid = pd.read_parquet(GRID_PQ)
    events = pd.read_parquet(EVENTS_PQ)
    cell_ids = grid["cell_id"].tolist()
    n_cells = len(cell_ids)

    # Every adjudicated event must fall inside a grid cell, or labels.py would
    # silently lose positives (bbox pad ~5 km >> hex radius ~0.5 km — must hold).
    ev_cells = {
        h3.latlng_to_cell(r.lat, r.lon, config.H3_RESOLUTION)
        for r in events.itertuples(index=False)
    }
    missing = ev_cells - set(cell_ids)
    if missing:
        raise SystemExit(
            f"FAIL: {len(missing)} event cell(s) outside the grid — "
            "expand the polyfill or shrink the bbox"
        )

    cx, cy, pts = centroids_utm(cell_ids)
    static = pd.DataFrame(
        {"cell_id": cell_ids, "centroid_utm_x": cx, "centroid_utm_y": cy}
    )

    # 1. OSM nearest-feature distances (clip to bbox FIRST)
    dropped: dict[str, str] = {}
    layer_info: dict[str, str] = {}
    for name in OSM_LAYERS:
        geoms, info = layer_geoms_utm(name)
        if geoms is None:
            dropped[f"dist_{name}_km"] = info
            continue
        static[f"dist_{name}_km"] = nearest_dist_km(geoms, pts)
        layer_info[name] = info

    # 2. DEM -> elev_m + Horn slope_deg (zonal means per hex)
    dem_tiles = sorted(config.DEM_DIR.glob("*.tif"))
    if not dem_tiles:
        raise SystemExit(f"FAIL: no DEM tiles in {config.DEM_DIR}")
    dem, transform = warp_tiles_to_utm(dem_tiles, np.float32, NODATA)
    n_gap = int((dem == NODATA).sum())
    if n_gap:
        raise SystemExit(f"FAIL: {n_gap} DEM pixel(s) outside tile coverage")
    slope = horn_slope_deg(dem, DEM_RES_M)

    # 3. WorldCover -> forest_frac (zonal mean of class-10 mask)
    wc_tiles = sorted(config.WORLDCOVER_DIR.glob("*.tif"))
    if not wc_tiles:
        raise SystemExit(f"FAIL: no WorldCover tiles in {config.WORLDCOVER_DIR}")
    wc, wc_transform = warp_tiles_to_utm(wc_tiles, np.uint8, 0)
    forest_mask = (wc == FOREST_CLASS).astype(np.float32)

    hexes = hexes_utm(cell_ids)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        elev_tif, slope_tif, forest_tif = (
            tmp / "elev.tif", tmp / "slope.tif", tmp / "forest.tif"
        )
        write_tif(elev_tif, dem, transform)
        write_tif(slope_tif, slope, transform)
        write_tif(forest_tif, forest_mask, transform)
        static["elev_m"] = zonal_mean(hexes, elev_tif)
        static["slope_deg"] = zonal_mean(hexes, slope_tif)
        static["forest_frac"] = zonal_mean(hexes, forest_tif)

    # 4. Sanity on static columns — never emit NaN, keep units honest (§4.5)
    for col in STATIC_FEATURES:
        if col not in static.columns:
            continue  # dropped empty layer, logged above
        v = static[col].to_numpy(dtype=float)
        if not np.isfinite(v).all():
            raise SystemExit(f"FAIL: non-finite values in {col}")
    left, bottom, right, top = utm_grid_bounds()
    diag_km = float(np.hypot(right - left, top - bottom) / 1000.0)
    for col in [c for c in static.columns if c.startswith("dist_")]:
        v = static[col].to_numpy(dtype=float)
        if v.min() < 0 or v.max() > diag_km:
            raise SystemExit(
                f"FAIL: {col} out of range [{v.min():.3f}, {v.max():.3f}] km "
                f"(bbox diagonal {diag_km:.1f} km)"
            )
    if not static["forest_frac"].between(0, 1).all():
        raise SystemExit("FAIL: forest_frac outside [0, 1]")
    if static["slope_deg"].min() < 0 or static["slope_deg"].max() > 90:
        raise SystemExit("FAIL: slope_deg outside [0, 90]")

    # 5. cell_features table (§4 schema)
    n_db = write_cell_features(static)

    # 6. One row per (cell, year): cell-major cross join of observed years
    years = sorted(int(y) for y in events["year"].unique())
    n_years = len(years)
    feats = pd.DataFrame(
        {
            "cell_id": np.repeat(static["cell_id"].to_numpy(), n_years),
            "year": np.tile(np.array(years, dtype=np.int32), n_cells),
        }
    )
    for col in STATIC_FEATURES:
        if col in static.columns:
            feats[col] = np.repeat(static[col].to_numpy(), n_years)

    # 7. Leakage-safe past_conflict_density per target year (§3 rule 3)
    density = np.stack(
        [
            past_density.past_density(
                np.column_stack([cx, cy]), events, y,
                past_density.RADIUS_KM, config.DEDUP_MODE,
            )
            for y in years
        ],
        axis=1,
    ).ravel()  # cell-major: [cell0: y0..yN, cell1: y0..yN, ...]
    feats["past_conflict_density"] = density.astype(np.int64)

    feats = feats[["cell_id", "year", *[
        c for c in STATIC_FEATURES if c in feats.columns
    ], "past_conflict_density"]]
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(OUT_PQ, index=False)

    # 8. Log (§3 rule 5)
    log = {
        "date": date.today().isoformat(),
        "grid_cells": n_cells,
        "years": years,
        "rows": len(feats),
        "dedup_mode": config.DEDUP_MODE,
        "past_density_radius_km": past_density.RADIUS_KM,
        "utm_epsg": config.UTM_EPSG,
        "dem_res_m": DEM_RES_M,
        "layers": layer_info,
        "dropped_columns": dropped,
        "outputs": {
            "features_parquet": str(OUT_PQ.relative_to(config.REPO_ROOT)),
            "db_table": "cell_features (data/elephant.db)",
        },
    }
    LOG_JSON.write_text(json.dumps(log, indent=2), encoding="utf-8", newline="\n")

    # 9. Console summary
    print(f"features: {n_cells:,} cells x {n_years} years = {len(feats):,} rows")
    for name in OSM_LAYERS:
        col = f"dist_{name}_km"
        if col in feats.columns:
            v = static[col]
            print(f"  {col:<20}: min {v.min():6.3f}  mean {v.mean():6.3f}  "
                  f"max {v.max():7.3f} km")
        else:
            print(f"  {col:<20}: DROPPED ({dropped[col]})")
    print(f"  elev_m               : min {static['elev_m'].min():7.1f}  "
          f"mean {static['elev_m'].mean():7.1f}  max {static['elev_m'].max():7.1f} m")
    print(f"  slope_deg            : min {static['slope_deg'].min():5.1f}  "
          f"mean {static['slope_deg'].mean():5.1f}  max {static['slope_deg'].max():5.1f}")
    print(f"  forest_frac          : mean {static['forest_frac'].mean():.3f}  "
          f"max {static['forest_frac'].max():.3f}")
    for y in years:
        d = feats.loc[feats["year"] == y, "past_conflict_density"]
        print(f"  density {y}: max {int(d.max()):4d}  mean {d.mean():6.2f}")
    print(f"  cell_features rows   : {n_db:,}")
    print(f"  wrote: {OUT_PQ}")
    print(f"  wrote: {LOG_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
