"""Download the OSM feature layers for the study area (Phase 1, Agent.md §4.5).

Queries the Overpass API through ``osmnx.features_from_bbox`` — **no API key**
(ODbL; osmnx caches every raw Overpass response on disk). The five layers and
their tags come straight from the §4.5 tag table:

    road        highway in {motorway, trunk, primary, secondary, tertiary,
                            unclassified, residential, living_street}
    rail        railway=rail
    water       waterway in {river, stream, canal} + natural=water
                            + landuse=reservoir
    forest      natural=wood + landuse=forest
    settlement  place in {city, town, village, hamlet} (points)
                UNION landuse=residential (polygons)

Query extent: the union of the configured STUDY_BBOX and the acquired study
boundary's envelope — a superset of both, so Phase 1 can build the grid from
either definition and still have features everywhere (still a bounded,
bbox-limited query; the "clip first" rule is about not pulling whole states).

Outputs (data/external/osm/, gitignored local cache):
    <layer>.geojson      per-layer features (EPSG:4326) — omitted if empty
    raw/                 osmnx/Overpass response cache (the raw cache)
    acquisition.json      source + date + per-layer counts (audit §4.5)

Empty layers are NOT written and are flagged in the manifest — Phase 1 drops
the corresponding column and logs it (§4.5 "never emit NaN").

Re-runnable: existing layer files are skipped (--refetch forces new queries
and ignores the osmnx cache). Run from the repo root::

    python ml/src/fetch_osm.py [--refetch]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

import geopandas as gpd

import config  # ml/src/ on sys.path when run as a script

# Agent.md §4.5 tag table
LAYERS: dict[str, dict[str, bool | str | list[str]]] = {
    "road": {
        "highway": [
            "motorway", "trunk", "primary", "secondary", "tertiary",
            "unclassified", "residential", "living_street",
        ]
    },
    "rail": {"railway": "rail"},
    "water": {
        "waterway": ["river", "stream", "canal"],
        "natural": "water",
        "landuse": "reservoir",
    },
    "forest": {"natural": "wood", "landuse": "forest"},
    "settlement": {
        "place": ["city", "town", "village", "hamlet"],
        "landuse": "residential",
    },
}

ATTEMPTS = 3
BACKOFF_S = 15


def _query_bbox() -> tuple[float, float, float, float]:
    """(left, bottom, right, top) = STUDY_BBOX union boundary envelope."""
    left, bottom = config.STUDY_BBOX.lon_min, config.STUDY_BBOX.lat_min
    right, top = config.STUDY_BBOX.lon_max, config.STUDY_BBOX.lat_max
    if config.BOUNDARY_PATH.is_file():
        b = gpd.read_file(config.BOUNDARY_PATH).total_bounds  # minx,miny,maxx,maxy
        left, bottom = min(left, b[0]), min(bottom, b[1])
        right, top = max(right, b[2]), max(top, b[3])
    return (left, bottom, right, top)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refetch", action="store_true",
        help="ignore layer files AND the osmnx response cache",
    )
    args = parser.parse_args(argv)

    import osmnx as ox  # imported here so --help works without the dep loaded

    config.OSM_DIR.mkdir(parents=True, exist_ok=True)
    raw_dir = config.OSM_DIR / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    ox.settings.use_cache = not args.refetch
    ox.settings.cache_folder = str(raw_dir)
    ox.settings.timeout = 240

    bbox = _query_bbox()
    print(f"query bbox (left,bottom,right,top): {bbox}")
    print(f"raw Overpass cache: {raw_dir}")

    manifest_layers: dict[str, dict] = {}
    failures: list[str] = []

    for name, tags in LAYERS.items():
        dest = config.OSM_DIR / f"{name}.geojson"

        if dest.exists() and not args.refetch:
            gdf = gpd.read_file(dest)
            print(f"{name}: already present ({len(gdf)} features)")
            manifest_layers[name] = {
                "features": len(gdf), "file": dest.name, "status": "cached",
                "tags": tags,
            }
            continue

        gdf = None
        for attempt in range(1, ATTEMPTS + 1):
            try:
                print(f"{name}: querying Overpass (attempt {attempt}/{ATTEMPTS})")
                gdf = ox.features_from_bbox(bbox, tags)
                break
            except Exception as exc:  # noqa: BLE001 — Overpass flakes: retry
                print(f"  failed: {exc}", file=sys.stderr)
                if attempt < ATTEMPTS:
                    time.sleep(BACKOFF_S * attempt)

        if gdf is None:
            failures.append(name)
            manifest_layers[name] = {
                "features": None, "file": None, "status": "FAILED",
                "tags": tags,
            }
            continue

        if len(gdf) == 0:
            print(f"{name}: EMPTY — no features (column dropped at build, §4.5)")
            manifest_layers[name] = {
                "features": 0, "file": None, "status": "empty",
                "tags": tags,
            }
            continue

        # GeoJSON requires WGS84 — osmnx already returns EPSG:4326
        gdf.to_file(dest, driver="GeoJSON")
        geom_counts = gdf.geom_type.value_counts().to_dict()
        print(f"{name}: {len(gdf)} features -> {dest.name} ({geom_counts})")
        manifest_layers[name] = {
            "features": int(len(gdf)), "file": dest.name, "status": "downloaded",
            "geometry_types": {k: int(v) for k, v in geom_counts.items()},
            "tags": tags,
        }

    meta = {
        "layer": "osm_features",
        "acquired_date": date.today().isoformat(),
        "source": "OpenStreetMap via Overpass API (osmnx "
                  f"{ox.__version__}, endpoint {ox.settings.overpass_url})",
        "license": "ODbL — © OpenStreetMap contributors",
        "api_key_required": False,
        "query_bbox_left_bottom_right_top": list(bbox),
        "query_bbox_note": (
            "union of config.STUDY_BBOX and the acquired boundary envelope "
            "(superset, so Phase 1 may grid either extent)"
        ),
        "raw_cache": "data/external/osm/raw/ (osmnx Overpass response cache)",
        "layers": manifest_layers,
        "failures": failures,
    }
    out = config.OSM_DIR / "acquisition.json"
    out.write_text(json.dumps(meta, indent=2), encoding="utf-8", newline="\n")
    print(f"wrote: {out}")

    if failures:
        print(f"FAILED layers: {failures} — re-run this script", file=sys.stderr)
        return 1
    print(f"OK: {sum(1 for v in manifest_layers.values() if v['features'])} "
          f"/ {len(LAYERS)} OSM layers ready")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
