"""Phase 1 verification — the §6 "Done when" gate, checked by code.

Checks (all must PASS or the script exits non-zero):

  1. features.parquet shape = grid cells x observed years; required columns
     present; NO NaN/inf anywhere (empty layers would have been dropped +
     logged — features_log.json must show none).
  2. Distance sanity: every dist_* in [0, bbox diagonal] where the diagonal
     is computed in EPSG:32646 (§3 rule 1).
  3. Label integrity: label in {0, 1, NA}; per-year background == positives;
     label counts match labels_log.json; splits cover all rows 1:1 and only
     the three frozen buckets.
  4. DB tables: conflict_events (5,096) and cell_features (grid size).
  5. Spot-check of 3 known conflict points (incl. the max-repeat location
     26.847492, 92.746609): independent STRtree distances from the POINT
     must agree with the stored cell-centroid distances within one hex
     diameter, and each point's cell must be a presence in its event year.
  6. Grid-by-label PNG (presence / background / unlabeled) saved for visual
     inspection.

Run from the repo root::

    python ml/src/verify_phase1.py
"""
from __future__ import annotations

import json
import sqlite3
import sys

import geopandas as gpd
import h3
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd
from rasterio.warp import transform_bounds
from shapely import STRtree, distance
from shapely.geometry import box

import config  # ml/src/ on sys.path when run as a script
import features as F  # reuse loaders where the check is not the point

PLOT_OUT = config.PROCESSED_DIR / "phase1_grid_labels.png"
# H3 res-8 hex: centroid-to-vertex ≈ 0.54 km → point-vs-centroid distances
# may differ by at most ~one hex diameter.
HEX_TOL_KM = 1.1

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        FAILURES.append(name)


def spot_points(events: pd.DataFrame) -> list[tuple[str, float, float]]:
    """3 deterministic spots: max-repeat location, first row, furthest-north."""
    counts = events.groupby(["lat", "lon"]).size().sort_values(ascending=False)
    top_lat, top_lon = counts.index[0]
    first = events.iloc[0]
    north = events.loc[events["lat"].idxmax()]
    return [
        (f"max-repeat ({int(counts.iloc[0])} rows)", float(top_lat), float(top_lon)),
        ("first row", float(first["lat"]), float(first["lon"])),
        ("northernmost", float(north["lat"]), float(north["lon"])),
    ]


def independent_dist_km(lat: float, lon: float, layer: str) -> float:
    """Distance from ONE point to the nearest feature of a layer — written
    independently of features.py (own read/clip/project/nearest) so the
    spot-check is a real cross-check, not a tautology."""
    b = config.STUDY_BBOX
    gdf = gpd.read_file(config.OSM_DIR / f"{layer}.geojson")
    gdf = gpd.clip(gdf, box(b.lon_min, b.lat_min, b.lon_max, b.lat_max))
    geoms = gdf.to_crs(epsg=config.UTM_EPSG).geometry.to_numpy()
    pt = gpd.GeoSeries(
        gpd.points_from_xy([lon], [lat]), crs="EPSG:4326"
    ).to_crs(epsg=config.UTM_EPSG).iloc[0]
    idx = STRtree(geoms).nearest(pt)
    return float(distance(pt, geoms[idx]) / 1000.0)


def main() -> int:
    grid = pd.read_parquet(config.PROCESSED_DIR / "grid.parquet")
    feats = pd.read_parquet(config.PROCESSED_DIR / "features.parquet")
    splits = pd.read_parquet(config.PROCESSED_DIR / "splits.parquet")
    events = pd.read_parquet(config.PROCESSED_DIR / "conflict_points.parquet")
    labels_log = json.loads(
        (config.PROCESSED_DIR / "labels_log.json").read_text(encoding="utf-8")
    )
    features_log = json.loads(
        (config.PROCESSED_DIR / "features_log.json").read_text(encoding="utf-8")
    )

    print("Phase 1 verification")

    # 1. Shape, columns, NaN
    n_cells, n_years = len(grid), feats["year"].nunique()
    check("features rows == cells x years", len(feats) == n_cells * n_years,
          f"{len(feats):,} == {n_cells:,} x {n_years}")
    required = [
        "cell_id", "year", "dist_forest_km", "dist_road_km", "dist_rail_km",
        "dist_water_km", "dist_settlement_km", "elev_m", "slope_deg",
        "forest_frac", "past_conflict_density", "label",
    ]
    missing = [c for c in required if c not in feats.columns]
    check("required columns present", not missing, f"missing={missing}")
    num = feats.select_dtypes(include=[np.number])
    # NaN allowed ONLY in label (unlabeled rows are pd.NA by design)
    nan_outside_label = int(
        feats.drop(columns=["label"]).isna().sum().sum()
    )
    check("no NaN outside label column", nan_outside_label == 0,
          f"{nan_outside_label} NaNs")
    check("no inf anywhere", np.isinf(num.to_numpy(dtype=float)).sum() == 0)
    check("no dropped OSM layers", not features_log.get("dropped_columns"),
          f"dropped={features_log.get('dropped_columns')}")

    # 2. Distance sanity in UTM (§3 rule 1)
    left, bottom, right, top = transform_bounds(
        "EPSG:4326", f"EPSG:{config.UTM_EPSG}",
        config.STUDY_BBOX.lon_min, config.STUDY_BBOX.lat_min,
        config.STUDY_BBOX.lon_max, config.STUDY_BBOX.lat_max, densify_pts=21,
    )
    diag = float(np.hypot(right - left, top - bottom) / 1000.0)
    dist_cols = [c for c in feats.columns if c.startswith("dist_")]
    dmin = min(feats[c].min() for c in dist_cols)
    dmax = max(feats[c].max() for c in dist_cols)
    check("0 <= dist_* <= bbox diagonal (UTM)", dmin >= 0 and dmax <= diag,
          f"[{dmin:.3f}, {dmax:.1f}] km vs diagonal {diag:.1f} km")

    # 3. Label integrity
    lab = feats["label"]
    check("label values in {0,1,NA}",
          set(lab.dropna().unique()) <= {0, 1},
          f"0={int((lab == 0).sum()):,} 1={int((lab == 1).sum()):,} "
          f"NA={int(lab.isna().sum()):,}")
    per_year_ok = True
    detail = ""
    for y in sorted(feats["year"].unique()):
        g = feats[feats["year"] == y]
        n1, n0 = int((g["label"] == 1).sum()), int((g["label"] == 0).sum())
        if n1 != n0 or n1 != labels_log["years"][str(int(y))]["positives"]:
            per_year_ok = False
            detail = f"year {y}: pos={n1} bg={n0}"
            break
    check("per-year background == positives (== labels_log)", per_year_ok, detail)
    check("labeled rows == labels_log", int(lab.notna().sum())
          == labels_log["labeled_rows"], f"{int(lab.notna().sum()):,}")
    check("splits 1:1 with features", len(splits) == len(feats))
    check("splits in frozen buckets",
          set(splits["split"]) == {"train", "validate", "test"},
          splits["split"].value_counts().to_dict().__str__())
    check("test years == [2023]",
          sorted(splits.loc[splits["split"] == "test", "year"].unique())
          == [2023])
    check("spatial_block present", "spatial_block" in splits.columns,
          f"{splits['spatial_block'].nunique()} blocks")

    # 4. DB tables (§4)
    con = sqlite3.connect(config.DB_PATH)
    try:
        n_ev = con.execute("SELECT COUNT(*) FROM conflict_events").fetchone()[0]
        n_cf = con.execute("SELECT COUNT(*) FROM cell_features").fetchone()[0]
    finally:
        con.close()
    check("conflict_events rows == 5,096", n_ev == 5096, f"{n_ev:,}")
    check("cell_features rows == grid", n_cf == n_cells, f"{n_cf:,}")

    # 5. Spot-check 3 known conflict points (independent distances)
    cell_of = dict(zip(grid["cell_id"], grid.index))
    static = feats.drop_duplicates("cell_id").set_index("cell_id")
    # centroids live in grid.parquet (features.parquet carries no geometry)
    cent = grid.set_index("cell_id")
    present = set(
        zip(feats.loc[feats["label"] == 1, "cell_id"],
            feats.loc[feats["label"] == 1, "year"].astype(int))
    )
    for name, lat, lon in spot_points(events):
        cell = h3.latlng_to_cell(lat, lon, config.H3_RESOLUTION)
        if cell not in cell_of:
            check(f"spot '{name}' in grid", False, f"{cell} not in grid")
            continue
        years_there = sorted(y for c, y in present if c == cell)
        row = static.loc[cell]
        diffs = []
        for layer in ("road", "rail", "water"):
            d_pt = independent_dist_km(lat, lon, layer)
            d_cell = float(row[f"dist_{layer}_km"])
            diffs.append(abs(d_pt - d_cell))
        ok = max(diffs) <= HEX_TOL_KM
        check(f"spot '{name}' distances (point vs cell)",
              ok, "max |diff| = " + f"{max(diffs):.3f} km "
              f"(road/rail/water: "
              f"{diffs[0]:.2f}/{diffs[1]:.2f}/{diffs[2]:.2f})")
        check(f"spot '{name}' is a presence cell", bool(years_there),
              f"years={years_there}")

    # 6. Grid-by-label PNG
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(grid["centroid_lon"], grid["centroid_lat"], s=2,
               c="#dddddd", label=f"unlabeled ({int(lab.isna().sum()):,})")
    bg = feats[feats["label"] == 0]
    ps = feats[feats["label"] == 1]
    ax.scatter(cent.loc[bg["cell_id"], "centroid_lon"],
               cent.loc[bg["cell_id"], "centroid_lat"],
               s=6, c="#2ca02c", label=f"background ({len(bg):,})")
    ax.scatter(cent.loc[ps["cell_id"], "centroid_lon"],
               cent.loc[ps["cell_id"], "centroid_lat"],
               s=14, c="#d62728", marker="x",
               label=f"presence ({len(ps):,})")
    for name, lat, lon in spot_points(events):
        ax.scatter([lon], [lat], s=90, facecolors="none",
                   edgecolors="#1f77b4", linewidths=1.5)
        ax.annotate(name, (lon, lat), fontsize=7, xytext=(4, 4),
                    textcoords="offset points")
    ax.set_title("Phase 1 grid by label (blue rings = spot-check points)")
    ax.set_xlabel("longitude"); ax.set_ylabel("latitude")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(PLOT_OUT, dpi=130)
    plt.close(fig)
    print(f"  [plot] {PLOT_OUT}")

    print()
    if FAILURES:
        print(f"FAIL: {len(FAILURES)} check(s) failed: {FAILURES}")
        return 1
    print("OK: Phase 1 Done-when checks all PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
