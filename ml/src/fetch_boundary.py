"""Acquire the study boundary — Nagaon + Sonitpur + Biswanath union (Phase 0 gate).

Agent.md §4 "Study boundary": no authoritative polygon was supplied with the
conflict data. Per the Phase 0 decision (2026-12-12) we acquire the **Nagaon +
Sonitpur district union** — the two districts that cover the cleaned data
extent (a Kaziranga-polygon-only boundary would clip the western points).
Biswanath district is added because it was split from Sonitpur in 2016, mid
data-window: without it 4 cleaned points fall outside (verified by
reverse-geocoding each outside point).

Source: OpenStreetMap via the Nominatim search API — **no API key, no login**
(usage policy: 1 req/s, descriptive User-Agent; we sleep between requests and
cache every raw response).

Outputs (all under data/external/boundary/, gitignored local cache):
  nagaon_sonitpur_union.geojson  — the boundary (EPSG:4326 FeatureCollection)
  acquisition.json               — source URLs + acquisition date + coverage
                                   stats (audit requirement §4.5)
  raw_nominatim_*.geojson        — cached raw responses

Re-runnable: raw responses are reused if already cached (pass --refetch to
force a new download). Run from the repo root::

    python ml/src/fetch_boundary.py [--refetch]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

import pandas as pd
import shapely
from shapely.geometry import shape
from shapely.ops import unary_union

import config  # ml/src/ on sys.path when run as a script

NOMINATIM = "https://nominatim.openstreetmap.org/search"
USER_AGENT = "elephant-risk-hec-research/1.0 (local academic HEC risk project)"
QUERIES = {
    "nagaon": "Nagaon district, Assam, India",
    "sonitpur": "Sonitpur district, Assam, India",
    # Biswanath was split FROM Sonitpur district in 2016, mid-way through our
    # data window — Nominatim's "Sonitpur" polygon is the post-bifurcation one,
    # so the old-Sonitpur extent (4 cleaned points) only comes back with this.
    "biswanath": "Biswanath district, Assam, India",
}
RAW_CACHE = config.BOUNDARY_DIR / "raw_nominatim_{key}.geojson"
OUT_GEOJSON = config.BOUNDARY_DIR / "study_boundary.geojson"
OUT_META = config.BOUNDARY_DIR / "acquisition.json"
CLEANED_CSV = (
    config.REPO_ROOT
    / "Elephant Human Conflict EDA"
    / "hec_eda_results"
    / "cleaned_data.csv"
)


def _fetch(query: str, retries: int = 3) -> dict:
    """GET a Nominatim search result as a GeoJSON FeatureCollection."""
    params = urllib.parse.urlencode(
        {
            "q": query,
            "format": "geojson",
            "polygon_geojson": 1,
            "limit": 10,
            "countrycodes": "in",
        }
    )
    url = f"{NOMINATIM}?{params}"
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.load(resp)
        except Exception as exc:  # noqa: BLE001 — retry any network failure
            last_err = exc
            print(f"  attempt {attempt}/{retries} failed: {exc}", file=sys.stderr)
            time.sleep(2 * attempt)
    raise RuntimeError(f"Nominatim query failed after {retries} tries: {query}") from last_err


def _pick(feature_collection: dict, district: str) -> dict:
    """Pick the district polygon (not a town of the same name)."""
    best, best_score = None, -1
    for feat in feature_collection.get("features", []):
        props = feat.get("properties", {})
        dn = str(props.get("display_name", "")).lower()
        score = 0
        if district in dn:
            score += 4
        if "assam" in dn:
            score += 2
        if "district" in dn:
            score += 3
        if props.get("osm_type") == "relation":
            score += 3
        if props.get("category") == "boundary":
            score += 2
        if score > best_score:
            best, best_score = feat, score
    if best is None or best_score < 6:
        raise RuntimeError(
            f"No credible polygon for {district!r} (best score {best_score}). "
            "Query Nominatim manually or try GADM."
        )
    return best


def _load_or_fetch(key: str, query: str, refetch: bool) -> dict:
    path = Path(str(RAW_CACHE).format(key=key))
    if path.exists() and not refetch:
        print(f"cache hit: {path}")
        return json.loads(path.read_text(encoding="utf-8"))
    print(f"fetching: {query}")
    data = _fetch(query)
    time.sleep(1.1)  # Nominatim usage policy: max 1 request/second
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    print(f"cached:   {path}")
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refetch", action="store_true", help="ignore cache, download again"
    )
    args = parser.parse_args(argv)

    config.BOUNDARY_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Acquire + union -----------------------------------------------------
    parts: dict[str, object] = {}
    for key, query in QUERIES.items():
        fc = _load_or_fetch(key, query, args.refetch)
        feat = _pick(fc, key)
        geom = shape(feat["geometry"])
        if not geom.is_valid:
            geom = geom.buffer(0)  # repair minor topology errors
        parts[key] = geom
        print(f"{key}: {feat['properties'].get('display_name')}")

    union = unary_union(list(parts.values()))
    if not union.is_valid:
        union = union.buffer(0)
    print(f"union: {union.geom_type}, valid={union.is_valid}, "
          f"area~{union.area:.4f} deg^2")

    # 2. Coverage check against the cleaned conflict points -------------------
    df = pd.read_csv(CLEANED_CSV)
    xs = df["LongitudeD"].to_numpy()
    ys = df["latitudeDD"].to_numpy()
    inside = shapely.intersects_xy(union, xs, ys)
    n_in, n_total = int(inside.sum()), len(df)
    pct = 100.0 * n_in / n_total
    outside = df.loc[~inside, ["latitudeDD", "LongitudeD"]]
    print(f"coverage: {n_in}/{n_total} cleaned points inside ({pct:.2f}%)")
    if n_in < n_total:
        print(f"OUTSIDE points ({len(outside)}):")
        print(outside.head(20).to_string(index=False))

    # 3. Write boundary + acquisition metadata --------------------------------
    fc_out = {
        "type": "FeatureCollection",
        "name": "study_boundary",
        "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"}},
        "features": [
            {
                "type": "Feature",
                "properties": {
                    "name": "Nagaon + Sonitpur + Biswanath district union",
                    "boundary_source": "nagaon_sonitpur_biswanath_union",
                    "source": "OpenStreetMap via Nominatim (ODbL)",
                    "acquired": date.today().isoformat(),
                    "coverage_pct": round(pct, 2),
                },
                "geometry": shapely.geometry.mapping(union),
            }
        ],
    }
    OUT_GEOJSON.write_text(json.dumps(fc_out), encoding="utf-8", newline="\n")
    print(f"wrote: {OUT_GEOJSON}")

    meta = {
        "layer": "study_boundary",
        "boundary_source": "nagaon_sonitpur_biswanath_union",
        "acquired_date": date.today().isoformat(),
        "source": "OpenStreetMap via Nominatim search API",
        "license": "ODbL — © OpenStreetMap contributors",
        "api_key_required": False,
        "queries": list(QUERIES.values()),
        "raw_cache": [
            str(Path(str(RAW_CACHE).format(key=k)).relative_to(config.REPO_ROOT))
            for k in QUERIES
        ],
        "output": str(OUT_GEOJSON.relative_to(config.REPO_ROOT)),
        "geometry": union.geom_type,
        "coverage": {
            "cleaned_points_total": n_total,
            "cleaned_points_inside": n_in,
            "cleaned_points_outside": n_total - n_in,
            "coverage_pct": round(pct, 4),
            "checked_against": str(CLEANED_CSV.relative_to(config.REPO_ROOT)),
        },
        "note": (
            "District union chosen over Kaziranga-NP-only because the cleaned "
            "data centroid (26.8114, 92.7201) lies west of the park; this "
            "boundary must cover the full cleaned extent (Agent.md §4). "
            "Biswanath district is included because it was split from "
            "Sonitpur in 2016 (mid data-window) — without it, 4 cleaned "
            "points in old-Sonitpur territory fall outside the boundary."
        ),
    }
    OUT_META.write_text(json.dumps(meta, indent=2), encoding="utf-8", newline="\n")
    print(f"wrote: {OUT_META}")

    # 4. Gate: refuse a boundary that misses clean points ---------------------
    if n_in < n_total:
        print(
            f"WARNING: {n_total - n_in} cleaned points fall OUTSIDE the "
            "boundary — decide before Phase 1 (buffer / extra district / keep).",
            file=sys.stderr,
        )
        return 2
    print("OK: boundary covers 100% of cleaned points")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
