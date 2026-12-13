"""Leakage-safe past-conflict density (Agent.md §3 rule 3, §4.5).

Pure function, deliberately isolated from rasters/OSM so
`ml/tests/test_leakage.py` can import it cheaply and prove that injecting
synthetic FUTURE events leaves the stored column byte-for-byte unchanged.

Algorithm (must match the backend's §5 reimplementation):
  - cKDTree over adjudicated event coordinates in UTM 46N,
  - radius 10 km,
  - events counted only when ``year < target_year`` (STRICTLY before —
    ``<=`` would leak the target year's own conflicts into its features),
  - dedup mode from ``config.DEDUP_MODE``: ``deduped`` drops exact
    duplicate record rows (same lat/lon/source/year) before counting;
    ``repeats_as_intensity`` keeps them (sensitivity run, §3 rule 5).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

RADIUS_KM: float = 10.0


def past_density(
    centroids_xy: np.ndarray,
    events: pd.DataFrame,
    target_year: int,
    radius_km: float = RADIUS_KM,
    dedup_mode: str = "deduped",
) -> np.ndarray:
    """Count events within ``radius_km`` of each centroid, year < target.

    Parameters
    ----------
    centroids_xy : (n, 2) array of UTM coordinates (cell centroids).
    events       : adjudicated events with columns
                   ``lat, lon, source, year, utm_x, utm_y``.
    target_year  : only events with ``year < target_year`` are counted.
    radius_km    : search radius in kilometres (10 km per §4.5).
    dedup_mode   : ``deduped`` | ``repeats_as_intensity`` (§3 rule 5).

    Returns
    -------
    (n,) int array of event counts. Year 2004 = zeros by definition.
    """
    if dedup_mode == "deduped":
        ev = events.drop_duplicates(subset=["lat", "lon", "source", "year"])
    elif dedup_mode == "repeats_as_intensity":
        ev = events
    else:
        raise ValueError(f"unknown dedup_mode: {dedup_mode!r}")

    # STRICT year filter — this line is what the leakage test guards.
    ev = ev[ev["year"] < target_year]
    if ev.empty:
        return np.zeros(len(centroids_xy), dtype=np.int64)

    tree = cKDTree(ev[["utm_x", "utm_y"]].to_numpy(dtype=float))
    counts = tree.query_ball_point(
        centroids_xy, r=radius_km * 1000.0, return_length=True
    )
    return np.asarray(counts, dtype=np.int64)
