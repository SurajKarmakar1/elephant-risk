"""Phase 1 task 2 — grid: H3 polyfill of the study bbox (Agent.md §3 rule 2).

One hexagon = one risk unit; the H3 index string is the cell key everywhere.
Resolution comes from `config.H3_RESOLUTION` (default 8, ≈0.74 km²).

The grid covers the configured STUDY_BBOX (the accessible area for background
sampling, §4) — built for ALL bbox cells, not just cells with conflicts (§4.5).
H3 v4 API names only (`geo_to_cells`, `cell_to_latlng`).

Output: `data/processed/grid.parquet` (cell_id, centroid_lat, centroid_lon).

Run from the repo root::

    python ml/src/grid.py
"""
from __future__ import annotations

import json

import h3
import pandas as pd

import config  # ml/src/ on sys.path when run as a script

OUT = config.PROCESSED_DIR / "grid.parquet"


def bbox_polygon() -> dict:
    """Study bbox as a GeoJSON Polygon (coordinates are lon,lat — GeoJSON order)."""
    b = config.STUDY_BBOX
    ring = [
        [b.lon_min, b.lat_min],
        [b.lon_max, b.lat_min],
        [b.lon_max, b.lat_max],
        [b.lon_min, b.lat_max],
        [b.lon_min, b.lat_min],  # closed ring
    ]
    return {"type": "Polygon", "coordinates": [ring]}


def build_grid() -> pd.DataFrame:
    """Polyfill the bbox at the configured resolution; add centroid columns."""
    cells = sorted(h3.geo_to_cells(bbox_polygon(), config.H3_RESOLUTION))
    latlngs = [h3.cell_to_latlng(c) for c in cells]
    return pd.DataFrame(
        {
            "cell_id": cells,
            "centroid_lat": [ll[0] for ll in latlngs],
            "centroid_lon": [ll[1] for ll in latlngs],
        }
    )


def main() -> int:
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    grid = build_grid()
    grid.to_parquet(OUT, index=False)

    # Sanity: every centroid must sit inside the bbox it was built from
    b = config.STUDY_BBOX
    inside = (
        grid["centroid_lat"].between(b.lat_min, b.lat_max)
        & grid["centroid_lon"].between(b.lon_min, b.lon_max)
    )
    print(f"H3 res {config.H3_RESOLUTION}: {len(grid):,} cells")
    print(f"bbox: lat {b.lat_min}-{b.lat_max}, lon {b.lon_min}-{b.lon_max}")
    print(f"centroids inside bbox: {int(inside.sum()):,}/{len(grid):,}")
    print(f"wrote: {OUT}")
    if not inside.all():
        raise SystemExit("FAIL: centroids outside bbox")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
