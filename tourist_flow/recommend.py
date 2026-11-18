"""The recommender: ``recommend`` (pure) and the explicit load-balancing counters.

``recommend`` never performs I/O and never changes its arguments: the same inputs always
give the same recommendations. Load balancing across recommendations is opt-in — keep a
:class:`Counters` object, pass it to ``recommend`` and call :func:`record_recommendation`
when a recommendation has actually been issued.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config, scoring
from .data import CityData
from .geo import haversine_km
from .routing import gmaps_directions_link, google_travel_mode, maps_anchor
from .weather import compute_weather_score, normalize_weather

#: Columns of the frame returned by :func:`recommend`, in order.
RESULT_COLUMNS = [
    "LOCATIE",
    "NormalizedScore",
    "FinalScore",
    "relevance",
    "novelty",
    "time_score",
    "weather_score",
    "pop_norm",
    "dist_km",
    "pressure_capped",
    "cap",
    "assigned_so_far",
    "rec_count",
    "dist_hour_count",
    "prob",
    "Venue_Type",
    "maps",
]
_INT_COLUMNS = ("assigned_so_far", "rec_count", "dist_hour_count")
_TEXT_COLUMNS = ("LOCATIE", "Venue_Type", "maps")
NEUTRAL_PRESSURE = 1.0  # used when a venue's district x hour pressure is unknown


@dataclass
class Counters:
    """How often venues and districts have been recommended (load-balancing state).

    This class is the one place that defines the key layouts:

    * ``recommended[location]`` — times the venue was recommended (any hour),
    * ``loc_hour[(location, hour)]`` — times it was recommended for that hour,
    * ``district_hour[(district, hour)]`` — recommendations into the district for that hour.

    The fields are plain dicts. ``recommend`` only reads them; :func:`record_recommendation`
    is the only function that updates them.
    """

    recommended: dict[str, int] = field(default_factory=dict)
    loc_hour: dict[tuple[str, int], int] = field(default_factory=dict)
    district_hour: dict[tuple[str, int], int] = field(default_factory=dict)

    def copy(self) -> Counters:
        return Counters(dict(self.recommended), dict(self.loc_hour), dict(self.district_hour))


def record_recommendation(counters: Counters, city: CityData, locations: Iterable[str], hour: int) -> None:
    """Register that ``locations`` were recommended for ``hour`` (updates ``counters`` in place).

    ``locations`` is typically ``recommend(...)["LOCATIE"]``.
    """
    hour = int(hour)
    for loc in locations:
        counters.recommended[loc] = counters.recommended.get(loc, 0) + 1
        counters.loc_hour[(loc, hour)] = counters.loc_hour.get((loc, hour), 0) + 1
        district = city.loc2dist.get(loc)
        if district is not None:
            counters.district_hour[(district, hour)] = counters.district_hour.get((district, hour), 0) + 1


def _empty_result() -> pd.DataFrame:
    columns = {}
    for name in RESULT_COLUMNS:
        dtype = object if name in _TEXT_COLUMNS else "int64" if name in _INT_COLUMNS else "float64"
        columns[name] = pd.Series(dtype=dtype)
    return pd.DataFrame(columns)


def _hour_column(table: np.ndarray, hour: int, default: float) -> np.ndarray:
    """Column ``hour`` of an ``(n, 24)`` table; ``default`` everywhere for an hour outside 0-23."""
    if 0 <= hour < table.shape[1]:
        return table[:, hour]
    return np.full(table.shape[0], default)


def _open_on_arrival(city: CityData, hour: int, dist_km: np.ndarray) -> np.ndarray:
    """Boolean per venue: open at the hour the visitor gets there.

    Venues more than ``config.NEXT_HOUR_ARRIVAL_KM`` away are reached one hour later; an arrival
    after 23:59 falls outside the day and counts as closed.
    """
    arrival = hour + (np.nan_to_num(dist_km, nan=0.0) > config.NEXT_HOUR_ARRIVAL_KM).astype(int)
    in_day = (arrival >= 0) & (arrival < city.open_by_hour.shape[1])
    is_open = np.zeros(arrival.shape, dtype=bool)
    is_open[in_day] = city.open_by_hour[np.flatnonzero(in_day), arrival[in_day]]
    return is_open


def recommend(
    city: CityData,
    start_loc: str,
    hour: int | None = None,
    month: int | None = None,
    *,
    # base weights
    w_rel: float = config.DEFAULT_WEIGHTS["w_rel"],
    w_nov: float = config.DEFAULT_WEIGHTS["w_nov"],
    w_time: float = config.DEFAULT_WEIGHTS["w_time"],
    w_weather: float = config.DEFAULT_WEIGHTS["w_weather"],
    # ranking / diversity
    k: int = config.DEFAULT_K,
    diversity_lambda: float = config.DEFAULT_DIVERSITY_LAMBDA,
    # practicality
    travel_mode: str = "walk",
    w_dist: float = config.DEFAULT_WEIGHTS["w_dist"],
    # popularity controls
    top_pct: float = config.DEFAULT_TOP_PCT,
    w_pop: float = config.DEFAULT_WEIGHTS["w_pop"],
    # load balancing
    w_load: float = config.DEFAULT_WEIGHTS["w_load"],
    w_pressure: float = config.DEFAULT_WEIGHTS["w_pressure"],
    cap_min: float = config.DEFAULT_CAP_MIN,
    cap_scale: float = config.DEFAULT_CAP_SCALE,
    w_cap: float = config.DEFAULT_WEIGHTS["w_cap"],
    w_dcap: float = config.DEFAULT_WEIGHTS["w_dcap"],
    counters: Counters | None = None,
    weather_override: Mapping | None = None,
    as_of: object | None = None,
) -> pd.DataFrame:
    """Recommend up to ``k`` next venues for a visitor currently at ``start_loc``.

    Parameters
    ----------
    city:
        Precomputed lookups from :func:`tourist_flow.data.build_city_data`.
    start_loc:
        Current venue (normalised name). An unknown venue gets recommendations without
        relevance and without a distance limit.
    hour, month:
        Hour of day (0-23) and month (1-12) to recommend for. ``None`` means "now" in
        ``config.TIMEZONE`` (Europe/Amsterdam), not the server's local time. Only venues open
        when the visitor arrives are offered, so the result is empty when everything is closed.
    w_rel, w_nov, w_time, w_weather:
        Weights of the base score: relevance (where visitors of ``start_loc`` usually go next),
        novelty (less-visited venues), time (quiet at ``hour``) and weather suitability.
    k, diversity_lambda:
        Number of recommendations and the MMR trade-off (1 = score only, lower = more diverse).
    travel_mode, w_dist:
        ``"walk"`` / ``"bike"`` / ``"transit"`` set a hard distance cap
        (``config.DISTANCE_CAPS_KM``); ``w_dist`` is an optional penalty per km.
    top_pct, w_pop:
        Drop the ``top_pct`` most visited venues outright and penalise popularity.
    w_pressure:
        Penalty for the relative crowd pressure of the venue's district at ``hour``.
    w_load, w_cap, cap_min, cap_scale, w_dcap, counters:
        Load balancing against earlier recommendations in ``counters`` (read only): repeated
        venues (``w_load``), venues filling their hourly capacity
        ``cap_min + cap_scale * time_score`` (``w_cap``) and busy district-hours (``w_dcap``).
        ``None`` means no earlier recommendations.
    weather_override:
        Weather dict (``Temperature_C``, ``Rain_mm``, ``Wind_kmh``, optionally ``Visibility_m``,
        ``Gust_kmh``, ``Is_Sunny``) — live weather from :mod:`tourist_flow.weather` or a manual
        scenario. ``None`` means neutral weather; this function never fetches anything.
    as_of:
        Date to recommend for. Venues without a scan in the 30 days up to this date are not on
        offer (see :meth:`tourist_flow.data.CityData.is_active`). ``None`` means the last date
        in the data.

    Returns
    -------
    DataFrame with :data:`RESULT_COLUMNS`, best recommendation first. Empty (same columns) when
    no venue passes the filters.
    """
    if hour is None or month is None:
        now = config.now_local()
        hour = now.hour if hour is None else hour
        month = now.month if month is None else month
    hour = int(hour)
    counters = counters if counters is not None else Counters()

    n = len(city.locations)
    start = city.index.get(start_loc)

    # --- component scores for every venue ---
    if start is not None:
        direct_prob = city.transition_matrix[start]
        relevance = scoring.hybrid_relevance(direct_prob, city.similarity_matrix[start], config.RELEVANCE_ALPHA)
    else:
        direct_prob = np.zeros(n)
        relevance = np.zeros(n)
    novelty = city.novelty
    time_score = _hour_column(city.time_score_by_hour, hour, 0.0)
    pop_norm = city.pop_norm

    weather = normalize_weather(weather_override)
    weather_score = np.empty(n)
    for venue_type in set(city.venue_types.values()):
        weather_score[city.venue_type == venue_type] = compute_weather_score(weather, venue_type.lower(), month)

    # --- hard filters: active, open on arrival, not the current venue, in reach, not top-popularity ---
    eligible = city.active_mask(city.date_max if as_of is None else as_of).copy()
    if start is not None:
        eligible[start] = False
        dist_km = haversine_km(city.lat[start], city.lon[start], city.lat, city.lon)
        max_km = config.DISTANCE_CAPS_KM.get(travel_mode, config.DEFAULT_DISTANCE_CAP_KM)
        eligible &= dist_km <= max_km  # unknown coordinates (NaN) are never within reach
    else:
        dist_km = np.full(n, np.nan)
    eligible &= _open_on_arrival(city, hour, dist_km)
    if top_pct and top_pct > 0:
        eligible &= pop_norm <= city.popularity["pop_norm"].quantile(1 - top_pct)

    # --- score ---
    score = w_rel * relevance + w_nov * novelty + w_time * time_score + w_weather * weather_score
    if w_pop:
        score = score - w_pop * pop_norm
    if w_dist:
        score = score - w_dist * np.nan_to_num(dist_km, nan=0.0)

    pressure = _hour_column(city.pressure_by_hour, hour, np.nan)
    pressure = np.where(np.isnan(pressure), NEUTRAL_PRESSURE, pressure)
    score = score - w_pressure * pressure

    # hourly capacity grows when the venue is quiet; the penalty grows as it fills up
    cap = np.clip(cap_min + cap_scale * time_score, 1, None).astype(float)
    assigned = np.array([counters.loc_hour.get((loc, hour), 0) for loc in city.locations], dtype="int64")
    score = score - w_cap * (assigned / cap) ** 2

    rec_count = np.array([counters.recommended.get(loc, 0) for loc in city.locations], dtype="int64")
    score = score - w_load * np.log1p(rec_count)

    if w_dcap:
        dist_hour_count = np.array(
            [counters.district_hour.get((city.loc2dist.get(loc), hour), 0) for loc in city.locations], dtype="int64"
        )
        score = score - w_dcap * np.log1p(dist_hour_count)
    else:
        dist_hour_count = np.zeros(n, dtype="int64")

    # --- rank (ties keep venue order) and diversify ---
    candidates = np.flatnonzero(eligible)
    candidates = candidates[np.argsort(-score[candidates], kind="stable")]
    picks = scoring.mmr_rerank(
        score[candidates], city.similarity_matrix[np.ix_(candidates, candidates)], k=k, lambda_div=diversity_lambda
    )
    chosen = candidates[picks]
    if chosen.size == 0:
        return _empty_result()

    # --- 0-100 score for display (does not change the ranking) ---
    final = score[chosen]
    lo, hi = final.min(), final.max()
    if hi > lo:
        normalized = np.clip(np.round((final - lo) / (hi - lo) * 100, 1), 0, 100)
    else:
        normalized = np.full(final.shape, 50.0)

    # --- directions links ---
    links: list[str | None] = [None] * chosen.size
    if start is not None:
        gm_mode = google_travel_mode(travel_mode)
        origin = (float(city.lat[start]), float(city.lon[start]))
        links = [
            gmaps_directions_link(*origin, float(city.lat[i]), float(city.lon[i]), mode=gm_mode)
            if not (np.isnan(city.lat[i]) or np.isnan(city.lon[i]))
            else None
            for i in chosen
        ]

    prob = direct_prob[chosen]
    return pd.DataFrame(
        {
            "LOCATIE": [city.locations[i] for i in chosen],
            "NormalizedScore": normalized,
            "FinalScore": final,
            "relevance": relevance[chosen],
            "novelty": novelty[chosen],
            "time_score": time_score[chosen],
            "weather_score": weather_score[chosen],
            "pop_norm": pop_norm[chosen],
            "dist_km": dist_km[chosen],
            "pressure_capped": pressure[chosen],
            "cap": cap[chosen],
            "assigned_so_far": assigned[chosen],
            "rec_count": rec_count[chosen],
            "dist_hour_count": dist_hour_count[chosen],
            "prob": np.where(prob > 0, prob, np.nan),  # NaN = no direct transition observed
            "Venue_Type": city.venue_type[chosen],
            "maps": [maps_anchor(link) for link in links],
        },
        columns=RESULT_COLUMNS,
    )
