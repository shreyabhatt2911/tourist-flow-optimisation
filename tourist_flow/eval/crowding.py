"""Occupancy, capacity and overflow of card holders at each venue-hour.

Call these what they are: card-holder occupancy relative to the venue's own busy level. They are
not headcounts and not safety limits. Card holders are a small, changing share of all visitors.

Arrays use the axes ``(days, venues, 24 hours)``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

HOURS = 24
MIN_CAPACITY = 10.0
CAPACITY_QUANTILE = 0.90


def arrivals_by_day(visits: pd.DataFrame, venues: Sequence[str], days: pd.DatetimeIndex) -> np.ndarray:
    """``A[d, j, h]``: scans at venue ``j`` on day ``d`` in hour ``h``.

    Rows with an unknown time, on other days, or at venues not in ``venues`` are left out.
    """
    timed = visits[~visits["time_unknown"]] if "time_unknown" in visits.columns else visits
    day = days.get_indexer(timed["DATUM"].dt.normalize())
    position = {venue: i for i, venue in enumerate(venues)}
    venue = timed["LOCATIE"].map(position).fillna(-1).to_numpy(dtype=int)
    keep = (day >= 0) & (venue >= 0)
    arrivals = np.zeros((len(days), len(venues), HOURS), dtype=np.int32)
    np.add.at(arrivals, (day[keep], venue[keep], timed["DATUM"].dt.hour.to_numpy()[keep]), 1)
    return arrivals


def occupancy(arrivals: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """``L[..., j, h] = sum_k A[..., j, h - k] * S_j(k)``: card holders present (within one day)."""
    load = np.zeros(arrivals.shape, dtype=float)
    for k in range(min(kernel.shape[1], HOURS)):
        load[..., k:] += arrivals[..., : HOURS - k] * kernel[:, k][:, None]
    return load


def capacity(
    load: np.ndarray,
    open_by_hour: np.ndarray,
    active: np.ndarray | None = None,
    quantile: float = CAPACITY_QUANTILE,
    min_capacity: float = MIN_CAPACITY,
) -> np.ndarray:
    """``C[j] = max(min_capacity, quantile of L[d, j, h])`` over open hours of the days the venue was active.

    Fit on the training period only. Days on which a venue was not part of the card (``active``
    false) are left out, so a long absence does not make the venue look quiet.
    """
    n_days, n_venues, _ = load.shape
    active = np.ones((n_days, n_venues), dtype=bool) if active is None else active
    result = np.full(n_venues, float(min_capacity))
    for j in range(n_venues):
        values = load[active[:, j]][:, j][:, open_by_hour[j]]
        if values.size:
            result[j] = max(float(min_capacity), float(np.quantile(values, quantile)))
    return result


def overflow(load: np.ndarray, cap: np.ndarray, open_by_hour: np.ndarray) -> np.ndarray:
    """Per-cell ``max(0, L - C)`` in open hours, 0 in closed hours (same shape as ``load``)."""
    return np.maximum(load - cap[:, None], 0.0) * open_by_hour
