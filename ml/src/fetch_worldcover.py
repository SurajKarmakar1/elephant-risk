"""Download ESA WorldCover 2021 v200 (10 m) tiles covering the study area.

Agent.md §4.5: ``forest_frac`` = share of class-10 (tree cover) pixels per hex
comes from ESA WorldCover 2021, version 200, 10 m resolution.

Source: AWS Open Data bucket ``s3://esa-worldcover`` (eu-central-1) via plain
HTTPS — **no API key, no login**. The bucket listing was checked live at
download time (2026-12-12); tiles are 3°x3°, named by SW corner and aligned
to multiples of 3, so our bbox (26.23-27.05N / 92.38-93.42E) — which crosses
lat 27 and lon 93 — needs exactly 4 tiles:

    N24E090 (24-27N, 90-93E)   N24E093 (24-27N, 93-96E)
    N27E090 (27-30N, 90-93E)   N27E093 (27-30N, 93-96E)

Outputs (data/external/worldcover/, gitignored local cache — files are
~100-400 MB each, total well under 1 GB):
    <tile>.tif ...          (renamed short; original keys in metadata)
    acquisition.json        (source URLs + date + raster checks, audit §4.5)

Re-runnable: valid existing tiles are skipped (--refetch to force).
Run from the repo root::

    python ml/src/fetch_worldcover.py [--refetch]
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

BUCKET = "https://esa-worldcover.s3.eu-central-1.amazonaws.com"
TILES = ["N24E090", "N24E093", "N27E090", "N27E093"]
KEY_TEMPLATE = "v200/2021/map/ESA_WorldCover_10m_2021_v200_{tile}_Map.tif"
USER_AGENT = "elephant-risk-hec-research/1.0 (local academic HEC risk project)"
CHUNK = 1 << 20  # 1 MiB


def _url(tile: str) -> str:
    return f"{BUCKET}/{KEY_TEMPLATE.format(tile=tile)}"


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
    if info["width"] < 10000 or info["height"] < 10000:
        raise RuntimeError(
            f"{path.name}: too small ({info['width']}x{info['height']}), "
            "expected ~10800x10800 for a 3-degree tile at 10 m"
        )
    return info


def _download(url: str, dest: Path) -> int:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    total = 0
    with urllib.request.urlopen(req, timeout=300) as resp, open(dest, "wb") as fh:
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status} for {url}")
        while True:
            chunk = resp.read(CHUNK)
            if not chunk:
                break
            fh.write(chunk)
            total += len(chunk)
            if total % (100 << 20) < CHUNK:  # progress every ~100 MB
                print(f"  ... {total >> 20} MiB", flush=True)
    return total


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refetch", action="store_true", help="re-download even if present"
    )
    args = parser.parse_args(argv)

    config.WORLDCOVER_DIR.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict] = {}

    for tile in TILES:
        dest = config.WORLDCOVER_DIR / f"{tile}.tif"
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

        print(f"{tile}: downloading {url}", flush=True)
        nbytes = _download(url, dest)
        info = _verify(dest)
        print(f"{tile}: {nbytes} bytes, {info['width']}x{info['height']}, "
              f"{info['crs']}", flush=True)
        results[tile] = {"url": url, "bytes": nbytes, "status": "downloaded", **info}

    meta = {
        "layer": "worldcover",
        "product": "ESA WorldCover 2021, version 200, 10 m",
        "acquired_date": date.today().isoformat(),
        "source": "AWS Open Data — s3://esa-worldcover (public HTTPS, eu-central-1)",
        "license": "CC BY 4.0 — ESA / TU Wien VITO",
        "api_key_required": False,
        "tiles": results,
        "tile_naming": "3x3 degree tiles, SW corner, aligned to multiples of 3; "
                       "saved short as <tile>.tif",
        "covers_study_bbox": True,
        "why": "forest_frac = share of class 10 (tree cover) pixels per hex "
               "(Agent.md §4.5)",
        "clip_note": (
            "Full tiles cached raw here; mosaic + clip to STUDY_BBOX happens "
            "in ml/src/features.py (Phase 1)"
        ),
    }
    out = config.WORLDCOVER_DIR / "acquisition.json"
    out.write_text(json.dumps(meta, indent=2), encoding="utf-8", newline="\n")
    print(f"wrote: {out}")
    print(f"OK: {len(results)}/{len(TILES)} WorldCover tiles ready")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
