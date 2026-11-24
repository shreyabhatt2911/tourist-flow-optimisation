"""Everything the replay needs, fitted on the training period only."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from ..data import CityData, build_city_data, build_transitions
from ..venues import location_info
from .choice import (
    ALPHA_GRID,
    DEFAULT_ALPHA,
    SCENARIOS,
    ChoiceModel,
    calibrate_delta,
    evaluate_choice,
    fit_choice,
    random_lists,
)
from .crowding import CAPACITY_QUANTILE, MIN_CAPACITY, arrivals_by_day, capacity, occupancy
from .dwell import DwellModel, estimate_dwell
from .opportunities import Opportunities, VenueSpace, venue_space
from .split import period_days, split_visits


@dataclass(frozen=True)
class Fitted:
    space: VenueSpace
    dwell: DwellModel
    capacity: np.ndarray
    """``(n,)`` card holders present at the venue's busy level (see :func:`.crowding.capacity`)."""
    forecast: np.ndarray
    """``(7, 12, n, 24)`` mean train occupancy by weekday and month: what a planner expects."""
    forecast_arrivals: np.ndarray
    """``(7, 12, n, 24)`` mean train arrivals by weekday and month (``forecast`` is their occupancy)."""
    choice: ChoiceModel
    legacy_city: CityData
    """The current recommender's lookups, built from train visits, with replay-safe activity."""
    dwell_multiplier: float
    capacity_quantile: float
    min_capacity: float


def _forecast(load: np.ndarray, days: pd.DatetimeIndex) -> np.ndarray:
    overall = load.mean(axis=0)
    table = np.broadcast_to(overall, (7, 12) + overall.shape).copy()
    for (weekday, month), rows in pd.Series(range(len(days))).groupby([days.dayofweek, days.month]):
        table[weekday, month - 1] = load[rows.to_numpy()].mean(axis=0)
    return table


def fit(
    visits: pd.DataFrame,
    *,
    dwell_multiplier: float = 1.0,
    capacity_quantile: float = CAPACITY_QUANTILE,
    min_capacity: float = MIN_CAPACITY,
    alpha: float = DEFAULT_ALPHA,
) -> Fitted:
    """Fit on the cards of the training period (see :mod:`.split`).

    ``min_capacity`` is the floor below which a venue never counts as crowded: 10 card holders on the
    real data. A smaller dataset (the synthetic sample has about a tenth of the real scans per day)
    needs a proportionally smaller floor to show any crowding at all; the value used is recorded with
    every result.
    """
    train = split_visits(visits)["train"]
    if train.empty:
        raise ValueError("the data has no cards in the training period (2022-04-01 to 2023-06-30)")
    city = build_city_data(train)
    open_of = {venue: city.open_by_hour[i] for i, venue in enumerate(city.locations)}
    space = venue_space(visits, open_of)

    moves = build_transitions(train)
    coords = {v: tuple(info["coords"]) for v, info in location_info.items()}
    categories = dict(zip(space.venues, space.category))
    dwell = estimate_dwell(moves, space.venues, coords, categories, multiplier=dwell_multiplier)

    days = period_days("train")
    arrivals = arrivals_by_day(train, space.venues, days)
    load = occupancy(arrivals, dwell.kernel)
    cap = capacity(load, space.open_by_hour, space.active_on_days(days), quantile=capacity_quantile, min_capacity=min_capacity)

    # The legacy recommender keeps its own venue axis; give it the same past-only activity.
    position = [space.index[v] for v in city.locations]
    legacy_city = replace(city, active_by_day=space.active[:, position], date_min=space.first_day)

    return Fitted(
        space=space,
        dwell=dwell,
        capacity=cap,
        forecast=_forecast(load, days),
        forecast_arrivals=_forecast(arrivals.astype(float), days),
        choice=fit_choice(train, moves, space.venues, alpha=alpha),
        legacy_city=legacy_city,
        dwell_multiplier=dwell_multiplier,
        capacity_quantile=capacity_quantile,
        min_capacity=min_capacity,
    )


def tune_alpha(choice: ChoiceModel, validation: Opportunities, grid=ALPHA_GRID) -> tuple[float, pd.DataFrame]:
    """The smoothing ``alpha`` with the lowest validation log-loss, and the scores of every value tried."""
    rows = []
    for alpha in grid:
        scores = evaluate_choice(choice.with_alpha(alpha), validation.origin, validation.hour, validation.support, validation.actual)
        rows.append({"alpha": alpha, **scores["model"]})
    table = pd.DataFrame(rows)
    return float(table.loc[table["log_loss"].idxmin(), "alpha"]), table


CALIBRATION_ROWS = 20_000
CALIBRATION_SEED = 20231231


def calibrate_scenarios(
    choice: ChoiceModel, validation: Opportunities, k: int = 3, max_rows: int = CALIBRATION_ROWS
) -> dict[str, float]:
    """Salience ``delta`` per follow-rate scenario, so that random ``k``-lists reach that rate.

    Calibrated on (a seeded sample of) validation opportunities where at least one venue can be
    shown. The follow rates themselves are assumptions, not estimates (see :mod:`.choice`).
    """
    rng = np.random.default_rng(CALIBRATION_SEED)
    rows = np.flatnonzero(validation.feasible.any(axis=1))
    if len(rows) > max_rows:
        rows = np.sort(rng.choice(rows, size=max_rows, replace=False))
    u = choice.utilities(validation.origin[rows], validation.hour[rows])
    lists = random_lists(validation.feasible[rows], k, rng)
    support = validation.support[rows]
    return {name: calibrate_delta(rate, u, support, lists) for name, rate in SCENARIOS.items()}
