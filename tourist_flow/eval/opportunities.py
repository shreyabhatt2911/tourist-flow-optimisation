"""The moves to replay, and which venues were possible at each one.

An *opportunity* is a transition (see :func:`tourist_flow.data.build_transitions`) of a card that
belongs to the replayed period: a card at ``origin`` that actually went on to ``actual``. Policies are
told the hour of that next arrival. Simulated moves keep the actual arrival time, so the arrival
hour is the hour of the actual next scan.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..data import build_transitions
from ..geo import haversine_km
from ..venues import location_info
from .crowding import HOURS, arrivals_by_day
from .split import period_days, split_visits

ACTIVE_WINDOW_DAYS = 30


@dataclass(frozen=True)
class VenueSpace:
    """The venue axis shared by every array of the evaluation, plus what is known about each venue."""

    venues: tuple[str, ...]
    index: dict[str, int]
    lat: np.ndarray
    lon: np.ndarray
    dist_km: np.ndarray
    """``(n, n)`` straight-line distances."""
    category: tuple[str, ...]
    open_by_hour: np.ndarray
    """``(n, 24)`` opening hours, fitted on the training period."""
    first_day: pd.Timestamp
    active: np.ndarray
    """``(days, n)``: venue had a scan in the 30 days *before* the day (row 0 = ``first_day``)."""

    def active_on(self, day: pd.Timestamp) -> np.ndarray:
        row = (pd.Timestamp(day).normalize() - self.first_day).days
        if 0 <= row < len(self.active):
            return self.active[row]
        return np.zeros(len(self.venues), dtype=bool)

    def active_on_days(self, days: pd.DatetimeIndex) -> np.ndarray:
        return np.stack([self.active_on(day) for day in days]) if len(days) else np.zeros((0, len(self.venues)), bool)


def causal_activity(visits: pd.DataFrame, venues: Sequence[str]) -> tuple[pd.Timestamp, np.ndarray]:
    """Rolling activity that uses only the past: active on ``d`` if scanned in ``[d - 30, d - 1]``.

    Unlike :meth:`tourist_flow.data.CityData.is_active`, the day itself is left out, so a replayed day
    never learns from its own scans.
    """
    first = visits["DATUM"].min().normalize()
    day = (visits["DATUM"].dt.normalize() - first).dt.days.to_numpy()
    position = {venue: i for i, venue in enumerate(venues)}
    venue = visits["LOCATIE"].map(position).fillna(-1).to_numpy(dtype=int)
    keep = venue >= 0
    n_days = int(day.max()) + ACTIVE_WINDOW_DAYS + 1
    scanned = np.zeros((n_days, len(venues)), dtype=np.int64)
    scanned[day[keep], venue[keep]] = 1
    running = np.cumsum(scanned, axis=0)
    upto_yesterday = np.vstack([np.zeros((1, len(venues)), np.int64), running[:-1]])
    before_window = np.vstack([np.zeros((ACTIVE_WINDOW_DAYS + 1, len(venues)), np.int64), running[: -ACTIVE_WINDOW_DAYS - 1]])
    return first, upto_yesterday - before_window > 0


def venue_space(visits: pd.DataFrame, open_by_hour_of: dict[str, np.ndarray]) -> VenueSpace:
    """Venue axis in venue-table order, with distances, categories and causal activity."""
    present = set(visits["LOCATIE"].dropna())
    venues = tuple([v for v in location_info if v in present] + sorted(present - set(location_info)))
    lat = np.array([location_info.get(v, {"coords": [np.nan, np.nan]})["coords"][0] for v in venues])
    lon = np.array([location_info.get(v, {"coords": [np.nan, np.nan]})["coords"][1] for v in venues])
    dist = haversine_km(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
    first_day, active = causal_activity(visits, venues)
    closed = np.zeros(HOURS, dtype=bool)
    return VenueSpace(
        venues=venues,
        index={v: i for i, v in enumerate(venues)},
        lat=lat,
        lon=lon,
        dist_km=dist,
        category=tuple(location_info.get(v, {}).get("category", "other") for v in venues),
        open_by_hour=np.stack([open_by_hour_of.get(v, closed) for v in venues]),
        first_day=first_day,
        active=active,
    )


@dataclass(frozen=True)
class Opportunities:
    """All opportunities of one period, sorted by day and then by time at the origin."""

    period: str
    days: pd.DatetimeIndex
    day: np.ndarray
    """Day index into :attr:`days`, per opportunity."""
    t_origin: np.ndarray
    origin: np.ndarray
    actual: np.ndarray
    hour: np.ndarray
    """Arrival hour (the hour of the actual next scan)."""
    support: np.ndarray
    """``(m, n)``: venues the organic choice model may pick (active, open on arrival, not the origin,
    not yet visited by the card that day), always including the actual destination."""
    forced: np.ndarray
    """The actual destination was outside the model's support and had to be added."""
    feasible: np.ndarray
    """``(m, n)``: venues a policy may show (the unforced support within the distance cap)."""
    arrivals: np.ndarray
    """``(days, n, 24)``: every scan with a known time, of any card, on each period day."""
    max_km: float

    def __len__(self) -> int:
        return len(self.origin)

    def rows_of_day(self, d: int) -> slice:
        return slice(int(np.searchsorted(self.day, d, "left")), int(np.searchsorted(self.day, d, "right")))


def build_opportunities(visits: pd.DataFrame, period: str, space: VenueSpace, max_km: float) -> Opportunities:
    """Opportunities of ``period`` from the cleaned visits of all periods (see module docstring)."""
    days = period_days(period)
    own = split_visits(visits)[period]
    moves = build_transitions(own)
    moves = moves[moves["date"].isin(days) & moves["origin"].isin(space.index) & moves["dest"].isin(space.index)]
    moves = moves.sort_values(["date", "t_origin"], kind="stable").reset_index(drop=True)
    m, n = len(moves), len(space.venues)

    day = days.get_indexer(moves["date"])
    origin = moves["origin"].map(space.index).to_numpy(dtype=int)
    actual = moves["dest"].map(space.index).to_numpy(dtype=int)
    hour = pd.to_datetime(moves["t_dest"]).dt.hour.to_numpy(dtype=int)

    # Venues the card scanned earlier that day (up to and including the origin scan).
    timed = own[~own["time_unknown"]] if "time_unknown" in own.columns else own
    scans = pd.DataFrame(
        {"card": timed["CCID_UPPER"].to_numpy(), "date": timed["DATUM"].dt.normalize().to_numpy(),
         "t_scan": timed["DATUM"].to_numpy(), "venue": timed["LOCATIE"].map(space.index).to_numpy()}
    ).dropna(subset=["venue"])
    pairs = moves[["card", "date", "t_origin"]].reset_index(names="row").merge(scans, on=["card", "date"])
    pairs = pairs[pairs["t_scan"] <= pairs["t_origin"]]
    visited = np.zeros((m, n), dtype=bool)
    visited[pairs["row"].to_numpy(), pairs["venue"].to_numpy(dtype=int)] = True
    visited[np.arange(m), origin] = True

    support = space.active_on_days(days)[day] & space.open_by_hour[:, hour].T & ~visited
    forced = ~support[np.arange(m), actual]
    feasible = support & (space.dist_km[origin] <= max_km)
    support = support.copy()
    support[np.arange(m), actual] = True

    return Opportunities(
        period=period,
        days=days,
        day=day,
        t_origin=moves["t_origin"].to_numpy(),
        origin=origin,
        actual=actual,
        hour=hour,
        support=support,
        forced=forced,
        feasible=feasible,
        arrivals=arrivals_by_day(visits, space.venues, days),
        max_km=max_km,
    )
