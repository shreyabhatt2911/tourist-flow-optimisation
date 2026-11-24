"""How long card holders stay at a venue, estimated from entry-only scans.

The data has no exit scans, so dwell comes from the gap to the next scan at a nearby venue:
``gap = dwell + walking + slack``. Restricting to destinations within 1 km keeps travel small,
walking time is subtracted, and a low quantile of what remains (the 30th percentile) is taken as
the median dwell, because the median would also count lunch and wandering. This estimator is an
assumption, so results are reported for dwell multipliers 0.5, 1 and 1.5.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..geo import haversine_km

WALK_KMH = 4.8
DETOUR_FACTOR = 1.3  # walking distance / straight-line distance
NEAR_KM = 1.0
DWELL_QUANTILE = 0.30
MIN_PAIRS = 200
PRIOR_WEIGHT = 200
DWELL_CLAMP_H = (0.25, 4.0)
SIGMA = 0.5  # log-scale spread of the lognormal dwell distribution
KERNEL_HOURS = 6  # S_j(k) for k = 0..5


@dataclass(frozen=True)
class DwellModel:
    venues: tuple[str, ...]
    median_h: np.ndarray
    """Median dwell per venue in hours, after shrinkage, clamping and the multiplier."""
    n_pairs: np.ndarray
    """Number of nearby transitions behind each venue's own estimate."""
    source: tuple[str, ...]
    """``venue`` (enough pairs), ``shrunk`` (some pairs) or ``category`` (none)."""
    kernel: np.ndarray
    """``(n, KERNEL_HOURS)`` survival kernel ``S_j(k)``."""


def survival_kernel(median_h: np.ndarray, sigma: float = SIGMA, hours: int = KERNEL_HOURS) -> np.ndarray:
    """``S_j(k) = P(LogNormal(log m_j, sigma) > k + 0.5)`` for ``k = 0 .. hours - 1``.

    An arrival during hour ``h`` arrives on average at its middle, so it is still present in
    hour ``h + k`` when it stays longer than ``k + 0.5`` hours.
    """
    median_h = np.asarray(median_h, dtype=float)
    z = (np.log(np.arange(hours) + 0.5)[None, :] - np.log(median_h)[:, None]) / sigma
    normal_sf = np.vectorize(lambda x: 0.5 * math.erfc(x / math.sqrt(2)))
    return normal_sf(z)


def nearby_residuals(transitions: pd.DataFrame, coords: Mapping[str, tuple[float, float]]) -> pd.DataFrame:
    """``venue, residual_h`` for transitions to a destination within ``NEAR_KM``.

    The residual is the gap minus the walking time at ``WALK_KMH`` over ``DETOUR_FACTOR`` times the
    straight-line distance. It belongs to the origin venue, where the time was spent.
    """
    known = transitions["origin"].isin(coords.keys()) & transitions["dest"].isin(coords.keys())
    pairs = transitions[known]
    origin = np.array([coords[v] for v in pairs["origin"]], dtype=float).reshape(-1, 2)
    dest = np.array([coords[v] for v in pairs["dest"]], dtype=float).reshape(-1, 2)
    km = haversine_km(origin[:, 0], origin[:, 1], dest[:, 0], dest[:, 1])
    near = km <= NEAR_KM
    walk_h = DETOUR_FACTOR * km[near] / WALK_KMH
    return pd.DataFrame({"venue": pairs["origin"].to_numpy()[near], "residual_h": pairs["gap_h"].to_numpy()[near] - walk_h})


def estimate_dwell(
    transitions: pd.DataFrame,
    venues: Sequence[str],
    coords: Mapping[str, tuple[float, float]],
    categories: Mapping[str, str],
    multiplier: float = 1.0,
) -> DwellModel:
    """Median dwell per venue with shrinkage toward its category (fit on train transitions only).

    With at least ``MIN_PAIRS`` pairs a venue uses its own 30th percentile. With fewer it is
    shrunk toward its category, ``(n * m_j + 200 * m_cat) / (n + 200)``. The category value is the
    30th percentile of all the category's pairs, or of all pairs when the category has none. The
    result is clamped to 0.25-4 hours and then multiplied by ``multiplier`` (not clamped again, so
    the sensitivity runs really scale it).
    """
    residuals = nearby_residuals(transitions, coords)
    if residuals.empty:
        raise ValueError("no transitions between nearby venues: cannot estimate dwell times")
    residuals["category"] = residuals["venue"].map(lambda v: categories.get(v, "other"))
    overall = float(residuals["residual_h"].quantile(DWELL_QUANTILE))
    by_category = residuals.groupby("category")["residual_h"].quantile(DWELL_QUANTILE)
    by_venue = residuals.groupby("venue")["residual_h"].agg(["size", lambda x: x.quantile(DWELL_QUANTILE)])
    by_venue.columns = ["n", "m"]

    median, n_pairs, source = [], [], []
    for venue in venues:
        m_cat = float(by_category.get(categories.get(venue, "other"), overall))
        n = int(by_venue["n"].get(venue, 0))
        if n >= MIN_PAIRS:
            m, src = float(by_venue.loc[venue, "m"]), "venue"
        elif n > 0:
            m, src = (n * float(by_venue.loc[venue, "m"]) + PRIOR_WEIGHT * m_cat) / (n + PRIOR_WEIGHT), "shrunk"
        else:
            m, src = m_cat, "category"
        median.append(min(max(m, DWELL_CLAMP_H[0]), DWELL_CLAMP_H[1]) * multiplier)
        n_pairs.append(n)
        source.append(src)

    median_h = np.array(median, dtype=float)
    return DwellModel(tuple(venues), median_h, np.array(n_pairs), tuple(source), survival_kernel(median_h))
