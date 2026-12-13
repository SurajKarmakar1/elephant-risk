"""Phase 1 leakage test (Agent.md §4 Done-when).

Two layers of proof that ``past_conflict_density`` can never see the future:

1. **Synthetic unit tests** — tiny hand-built frames that fail loudly on a
   ``<=`` vs ``<`` off-by-one (events dated exactly the target year, or in
   the future, must contribute ZERO).
2. **Stored-column test** — recompute the density for a real target year
   from the real adjudicated events, assert it matches the stored
   ``features.parquet`` column **byte-for-byte**, then inject synthetic
   future-year events and assert the recomputed column is *still*
   byte-for-byte identical to what is stored.

Run from the repo root::

    python -m pytest ml/tests -q
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import past_density

# --------------------------------------------------------------------------- #
# 1. Synthetic unit tests                                                     #
# --------------------------------------------------------------------------- #
def _events(rows: list[tuple[float, float, int]]) -> pd.DataFrame:
    """(utm_x, utm_y, year) -> minimal events frame for past_density."""
    return pd.DataFrame(
        {
            "lat": [0.0] * len(rows),
            "lon": [0.0] * len(rows),
            "source": ["synthetic"] * len(rows),
            "year": [y for _, _, y in rows],
            "utm_x": [x for x, _, _ in rows],
            "utm_y": [y for _, y, _ in rows],
        }
    )


def test_target_year_events_do_not_count():
    """An event dated exactly the target year must NOT be counted (§3 rule 3).

    This is the ``<=`` vs ``<`` off-by-one guard: event A sits ON centroid 0
    but is dated the target year; event B is 1 km away and dated earlier.
    Correct answer is [1, 1] — a ``<=`` bug would give centroid 0 a count of 2.
    """
    centroids = np.array([[0.0, 0.0], [1000.0, 0.0]])
    events = _events([(0.0, 0.0, 2010), (1000.0, 0.0, 2009)])
    out = past_density.past_density(centroids, events, target_year=2010)
    assert out.tolist() == [1, 1], (
        "event dated == target_year leaked into the density (uses <= instead of <)"
    )


def test_future_events_do_not_count_synthetic():
    """Events AFTER the target year contribute zero — injected freely."""
    centroids = np.array([[0.0, 0.0]])
    base = _events([(0.0, 0.0, 2009)])
    future = _events([(0.0, 0.0, 2010), (0.0, 0.0, 2021), (500.0, 0.0, 2099)])
    before = past_density.past_density(centroids, base, target_year=2010)
    after = past_density.past_density(
        centroids, pd.concat([base, future], ignore_index=True), target_year=2010
    )
    assert before.tolist() == [1]
    assert np.array_equal(before, after), "future events changed the density"


def test_year_2004_is_all_zeros_by_definition():
    centroids = np.array([[0.0, 0.0], [500.0, 0.0]])
    events = _events([(0.0, 0.0, 2004), (500.0, 0.0, 2004)])
    out = past_density.past_density(centroids, events, target_year=2004)
    assert out.tolist() == [0, 0]


def test_dedup_modes_differ_as_configured():
    """deduped collapses exact repeats; repeats_as_intensity keeps them."""
    centroids = np.array([[0.0, 0.0]])
    dup = _events([(0.0, 0.0, 2009), (0.0, 0.0, 2009)])  # identical rows
    deduped = past_density.past_density(
        centroids, dup, target_year=2010, dedup_mode="deduped"
    )
    intense = past_density.past_density(
        centroids, dup, target_year=2010, dedup_mode="repeats_as_intensity"
    )
    assert deduped.tolist() == [1]
    assert intense.tolist() == [2]


def test_unknown_dedup_mode_fails_loudly():
    centroids = np.array([[0.0, 0.0]])
    with pytest.raises(ValueError):
        past_density.past_density(
            centroids, _events([(0.0, 0.0, 2009)]), 2010, dedup_mode="typo"
        )


# --------------------------------------------------------------------------- #
# 2. Stored-column test (the Done-when gate)                                  #
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def real():
    """Stored density + the exact inputs needed to recompute it."""
    import config
    import features  # centroids_utm — same code path as the pipeline

    grid = pd.read_parquet(config.PROCESSED_DIR / "grid.parquet")
    events = pd.read_parquet(config.PROCESSED_DIR / "conflict_points.parquet")
    feats = pd.read_parquet(config.PROCESSED_DIR / "features.parquet")
    cx, cy, _ = features.centroids_utm(grid["cell_id"].tolist())
    return grid, events, feats, np.column_stack([cx, cy])


def test_stored_density_reproducible_and_leakage_free(real):
    """Recompute for 2021 -> must equal the stored column byte-for-byte.
    Then inject synthetic future events -> still byte-for-byte identical."""
    grid, events, feats, xy = real
    target = 2021  # a training year with plenty of history before it

    stored = (
        feats.loc[feats["year"] == target, "past_conflict_density"]
        .to_numpy(dtype=np.int64)
    )
    assert len(stored) == len(grid)

    # (a) baseline: pipeline output is exactly reproducible
    base = past_density.past_density(xy, events, target)
    assert base.dtype == stored.dtype
    assert base.tobytes() == stored.tobytes(), "stored column not reproducible"

    # (b) inject synthetic FUTURE events (target year + beyond) — must not budge
    rng = np.random.default_rng(0)
    n = 200
    inj = pd.DataFrame(
        {
            "lat": rng.uniform(26.3, 27.0, n),
            "lon": rng.uniform(92.4, 93.4, n),
            "source": ["synthetic_future"] * n,
            "year": rng.choice([target, target + 1, 2099], n),  # == and >
            "utm_x": xy[rng.integers(0, len(xy), n), 0],  # ON real centroids
            "utm_y": xy[rng.integers(0, len(xy), n), 1],
        }
    )
    with_fut = past_density.past_density(
        xy, pd.concat([events, inj], ignore_index=True), target
    )
    assert with_fut.tobytes() == stored.tobytes(), (
        "injecting future-year events changed past_conflict_density — LEAKAGE"
    )
