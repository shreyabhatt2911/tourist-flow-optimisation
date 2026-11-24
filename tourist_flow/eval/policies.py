"""The policies compared by the replay, all behind :class:`.replay.Policy`.

| name | what it does |
|---|---|
| ``organic`` | shows nothing; must reproduce the data exactly |
| ``random`` | ``k`` random feasible venues |
| ``legacy`` | the current :func:`tourist_flow.recommend.recommend`, with live load counters for the day |
| ``least_loaded`` | the ``k`` feasible venues with the lowest forecast occupancy / capacity at arrival |
| ``oracle`` | knows the day's true arrivals; shows the venues where one more arrival removes the most overflow |

Feasible means active, open at arrival, within the travel-mode distance cap, not the origin and not
already visited by the card that day (see :mod:`.opportunities`).
"""

from __future__ import annotations

import numpy as np

from ..recommend import Counters, record_recommendation
from ..recommend import recommend as legacy_recommend
from .replay import POLICY_STREAM, DayContext, DayState, Policy, apply_move

POLICY_IDS = {"organic": 0, "random": 1, "legacy": 2, "least_loaded": 3, "oracle": 4, "priced": 5}
BENEFIT_TOL = 1e-9


def _fill(order: np.ndarray, ok: np.ndarray, k: int) -> np.ndarray:
    """First ``k`` entries of ``order`` per row, -1 where ``ok`` is false."""
    order = order[:, :k]
    return np.where(np.take_along_axis(ok, order, axis=1), order, -1)


class Organic(Policy):
    name = "organic"

    def recommend(self, i, day, state):
        return None


class RandomPolicy(Policy):
    name = "random"

    def start_day(self, day: DayContext, state: DayState) -> None:
        self.keys = np.stack(
            [np.random.default_rng([POLICY_STREAM, POLICY_IDS[self.name], s, day.d]).random((day.m, day.feasible.shape[1])) for s in day.seeds]
        )

    def recommend(self, i, day, state):
        feasible = day.feasible[i]
        if not feasible.any():
            return None
        keys = np.where(feasible, self.keys[:, i], -1.0)
        return _fill(np.argsort(-keys, axis=1, kind="stable"), np.broadcast_to(feasible, keys.shape), day.k)


class LegacyPolicy(Policy):
    """The current recommender with its default weights, neutral weather and a fresh ``Counters`` per day.

    Its lists do not depend on what visitors did, so they are the same for every seed. It is asked for a
    few extra venues and filtered to the feasible ones, because it does not know what the card already
    visited.
    """

    name = "legacy"
    EXTRA = 6

    def __init__(self, travel_mode: str = "walk"):
        self.travel_mode = travel_mode

    def start_day(self, day, state):
        self.counters = Counters()
        self.city = day.fitted.legacy_city
        self.index = day.fitted.space.index

    def recommend(self, i, day, state):
        feasible = day.feasible[i]
        if not feasible.any():
            return None
        venues = day.fitted.space.venues
        hour = int(day.hour[i])
        result = legacy_recommend(
            self.city, venues[day.origin[i]], hour=hour, month=day.date.month, k=day.k + self.EXTRA,
            travel_mode=self.travel_mode, counters=self.counters, as_of=day.date,
        )
        picks = [self.index[v] for v in result["LOCATIE"] if v in self.index and feasible[self.index[v]]][: day.k]
        record_recommendation(self.counters, self.city, [venues[j] for j in picks], hour)
        row = np.full(day.k, -1)
        row[: len(picks)] = picks
        return np.broadcast_to(row, (len(day.seeds), day.k))


class LeastLoaded(Policy):
    """Lowest forecast load / capacity at the arrival hour, with its own redirects added to the forecast."""

    name = "least_loaded"

    def start_day(self, day, state):
        forecast = day.fitted.forecast[day.date.dayofweek, day.date.month - 1]
        self.lhat = np.broadcast_to(forecast, (len(day.seeds),) + forecast.shape).copy()

    def recommend(self, i, day, state):
        feasible = day.feasible[i]
        if not feasible.any():
            return None
        ratio = self.lhat[:, :, day.hour[i]] / day.fitted.capacity
        ratio = np.where(feasible, ratio, np.inf)
        return _fill(np.argsort(ratio, axis=1, kind="stable"), np.broadcast_to(feasible, ratio.shape), day.k)

    def observe(self, i, new, day, state):
        moved = np.flatnonzero(new != day.actual[i])
        if moved.size:
            src = np.full(moved.size, int(day.actual[i]))
            apply_move(self.lhat, moved, src, new[moved], int(day.hour[i]), day.fitted.dwell.kernel)


class Oracle(Policy):
    """Hindsight reference: knows the whole day's arrivals and the actual next venue.

    It shows the feasible venues where moving this arrival removes the most overflow, and nothing when
    no venue helps. Visitors still respond through the same choice model, so it is the best that good
    targeting can do under that response, not a hard upper bound.
    """

    name = "oracle"

    def recommend(self, i, day, state):
        feasible = day.feasible[i]
        if not feasible.any():
            return None
        fitted = day.fitted
        kernel, cap, open_mask = fitted.dwell.kernel, fitted.capacity, fitted.space.open_by_hour
        hour, a = int(day.hour[i]), int(day.actual[i])
        width = min(kernel.shape[1], 24 - hour)
        hours = slice(hour, hour + width)
        here = state.load[:, a, hours]
        relief = ((np.maximum(here - cap[a], 0) - np.maximum(here - kernel[a, :width] - cap[a], 0)) * open_mask[a, hours]).sum(axis=1)
        there = state.load[:, :, hours]
        added = ((np.maximum(there + kernel[None, :, :width] - cap[None, :, None], 0) - np.maximum(there - cap[None, :, None], 0))
                 * open_mask[None, :, hours]).sum(axis=2)
        benefit = np.where(feasible, relief[:, None] - added, -np.inf)
        return _fill(np.argsort(-benefit, axis=1, kind="stable"), benefit > BENEFIT_TOL, day.k)


def make_policy(name: str, travel_mode: str = "walk") -> Policy:
    factories = {"organic": Organic, "random": RandomPolicy, "legacy": lambda: LegacyPolicy(travel_mode),
                 "least_loaded": LeastLoaded, "oracle": Oracle}
    if name not in factories:
        raise ValueError(f"unknown policy {name!r}; expected one of {', '.join(factories)}")
    return factories[name]()
