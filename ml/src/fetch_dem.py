"""Download the Copernicus GLO-30 DEM tiles covering the study area (Phase 1).

Agent.md §4.5: elev_m + slope_deg (Horn method) come from the Copernicus
GLO-30 DEM, reprojected to EPSG:32646 at feature-build time. This script only
acquires + verifies the raw tiles.

Source: AWS Open Data bucket ``s3://copernicus-dem-30m`` via plain HTTPS —
**no API key, no AWS account**. URLs verified against the live bucket listing
at download time (2026-12-12); object keys follow
``Copernicus_DSM_COG_10_<Nxx>_00_<Exx>_00_DEM/Copernicus_DSM_10_..._DEM.tif``.

Tiles (1°x1°, named by SW corner — exactly the 4 that cover
STUDY_BBOX 26.23-27.05N / 92.38-93.42E):
    N26E092, N26E093, N27E092, N27E093

Outputs (data/external/dem/, gitignored local cache):
    N26E092.tif ... N27E093.tif   (renamed short; original keys in metadata)
    acquisition.json               (source URLs + date + raster checks, audit §4.5)

Re-runnable: valid existing tiles are skipped (use --refetch to force).
Run from the repo root::

    python ml/src/fetch_dem.py [--refetch]
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from datetime import date
from pathlib import Path

import rasterio

import config  # ml/src/ on sys.path when run as a script

BUCKET = "https://copernicus-dem-30m.s3.amazonaws.com"
TILES = ["N26E092", "N26E093", "N27E092", "N27E093"]
USER_AGENT = "elephant-risk-hec-research/1.0 (local academic HEC risk project)"
CHUNK = 1 << 20  # 1 MiB


def _object_key(tile: str) -> tuple[str, str]:
    """N26E092 -> (folder key, file key) inside the bucket.

    Both use the ``Copernicus_DSM_COG_10_`` prefix — verified against the live
    bucket listing AND a ranged GET on 2026-12-12 (the inner file is NOT
    ``Copernicus_DSM_10_...``; that key 404s).
    """
    n, e = tile[:3], tile[3:]  # 'N26', 'E092'
    stem = f"Copernicus_DSM_COG_10_{n}_00_{e}_00_DEM"
    return stem, f"{stem}.tif"


def _url(tile: str) -> str:
    folder, fname = _object_key(tile)
    return f"{BUCKET}/{folder}/{fname}"


def _verify(path: Path) -> dict:
    """Open the tile with rasterio and sanity-check it."""
    with rasterio.open(path) as ds:
        info = {
            "crs": str(ds.crs),
            "width": ds.width,
            "height": ds.height,
            "bounds": list(ds.bounds),
            "dtype": ds.dtypes[0],
        }
    if info["crs"] != "EPSG:4326":
        raise RuntimeError(f"{path.name}: expected EPSG:4326, got {info['crs']}")
    if info["width"] < 3600 or info["height"] < 3600:
        raise RuntimeError(
            f"{path.name}: too small ({info['width']}x{info['height']}), "
            "expected ~3601x3601 for a 1-degree tile"
        )
    return info


def _download(url: str, dest: Path) -> int:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    total = 0
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as fh:
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status} for {url}")
        while True:
            chunk = resp.read(CHUNK)
            if not chunk:
                break
            fh.write(chunk)
            total += len(chunk)
    return total


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refetch", action="store_true", help="re-download even if present"
    )
    args = parser.parse_args(argv)

    config.DEM_DIR.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict] = {}

    for tile in TILES:
        dest = config.DEM_DIR / f"{tile}.tif"
        url = _url(tile)

        if dest.exists() and not args.refetch:
            try:
                info = _verify(dest)
                print(f"{tile}: already present, verified ({dest.stat().st_size} B)")
                results[tile] = {"url": url, "bytes": dest.stat().st_size,
                                 "status": "cached", **info}
                continue
            except Exception as exc:  # noqa: BLE001 — corrupt file: refetch
                print(f"{tile}: existing file bad ({exc}); re-downloading",
                      file=sys.stderr)

        print(f"{tile}: downloading {url}")
        nbytes = _download(url, dest)
        info = _verify(dest)
        print(f"{tile}: {nbytes} bytes, {info['width']}x{info['height']}, "
              f"{info['crs']}")
        results[tile] = {"url": url, "bytes": nbytes, "status": "downloaded", **info}

    meta = {
        "layer": "dem",
        "product": "Copernicus GLO-30 (copernicus-dem-30m), 1 arc-second",
        "acquired_date": date.today().isoformat(),
        "source": "AWS Open Data — s3://copernicus-dem-30m (public HTTPS)",
        "license": "Free use under Copernicus data licence (see tile INFO/eula_F.pdf)",
        "api_key_required": False,
        "tiles": results,
        "tile_naming": "1x1 degree tiles named by SW corner; saved short as <tile>.tif",
        "covers_study_bbox": True,
        "clip_note": (
            "Full tiles cached raw here; mosaic + clip to STUDY_BBOX and "
            "reproject to EPSG:32646 happens in ml/src/features.py (Phase 1)"
        ),
        "why": "elev_m + slope_deg (Horn method) per Agent.md §4.5",
    }
    out = config.DEM_DIR / "acquisition.json"
    out.write_text(json.dumps(meta, indent=2), encoding="utf-8", newline="\n")
    print(f"wrote: {out}")
    print(f"OK: {len(results)}/{len(TILES)} DEM tiles ready")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
