import copy

import numpy as np
import pytest

from tourist_flow import config
from tourist_flow.geo import haversine_km
from tourist_flow.recommend import RESULT_COLUMNS, Counters, recommend, record_recommendation

START = "Rijksmuseum"
MODES = ["walk", "bike", "transit"]


def _rec(city, start=START, **kwargs):
    kwargs.setdefault("hour", 14)
    kwargs.setdefault("month", 7)
    return recommend(city, start, **kwargs)


def test_returns_the_documented_columns(city, calm_weather):
    result = _rec(city, weather_override=calm_weather)
    assert list(result.columns) == RESULT_COLUMNS
    assert 0 < len(result) <= config.DEFAULT_K


def test_never_fails_for_any_venue_or_mode(city, calm_weather):
    for start in city.locations:
        for mode in MODES:
            result = _rec(city, start, travel_mode=mode, weather_override=calm_weather)
            assert list(result.columns) == RESULT_COLUMNS
            assert start not in set(result["LOCATIE"])
            assert result["LOCATIE"].is_unique


@pytest.mark.parametrize("mode", MODES)
def test_distance_cap_is_respected(city, calm_weather, mode):
    lat0, lon0 = city.coords_of(START)
    result = _rec(city, travel_mode=mode, k=50, top_pct=0, weather_override=calm_weather)
    assert len(result) > 0
    for loc in result["LOCATIE"]:
        lat, lon = city.coords_of(loc)
        assert haversine_km(lat0, lon0, lat, lon) <= config.DISTANCE_CAPS_KM[mode] + 1e-9


def test_larger_radius_never_offers_fewer_venues(city, calm_weather):
    sizes = [len(_rec(city, travel_mode=m, k=200, top_pct=0, weather_override=calm_weather)) for m in MODES]
    assert sizes == sorted(sizes)


def test_most_popular_venues_are_filtered_out(city, calm_weather):
    cutoff = city.popularity["pop_norm"].quantile(0.90)
    blockbusters = set(city.popularity.loc[city.popularity["pop_norm"] > cutoff, "LOCATIE"])
    assert blockbusters, "the fixture should contain some very popular venues"
    filtered = _rec(city, "Stedelijk Museum", travel_mode="transit", k=200, weather_override=calm_weather)
    assert not blockbusters & set(filtered["LOCATIE"])
    unfiltered = _rec(city, "Stedelijk Museum", travel_mode="transit", k=200, top_pct=0, weather_override=calm_weather)
    assert blockbusters & set(unfiltered["LOCATIE"])


def test_k_limits_the_result(city, calm_weather):
    assert len(_rec(city, k=3, travel_mode="transit", weather_override=calm_weather)) == 3
    assert len(_rec(city, k=0, weather_override=calm_weather)) == 0


def test_empty_result_when_nothing_is_in_reach(city, calm_weather):
    # Enkhuizen is about 45 km from every other venue
    result = _rec(city, "Zuiderzeemuseum Enkhuizen", travel_mode="walk", weather_override=calm_weather)
    assert result.empty
    assert list(result.columns) == RESULT_COLUMNS


def test_unknown_start_still_recommends(city, calm_weather):
    result = _rec(city, "Somewhere Else", weather_override=calm_weather)
    assert len(result) == config.DEFAULT_K
    assert result["dist_km"].isna().all()


def test_is_deterministic_and_pure(city, calm_weather):
    counters = Counters({"Moco Museum": 2}, {("Moco Museum", 14): 2}, {("Zuid", 14): 2})
    before = copy.deepcopy(counters)
    weather_before = dict(calm_weather)
    first = _rec(city, counters=counters, weather_override=calm_weather)
    second = _rec(city, counters=counters, weather_override=calm_weather)
    assert first.equals(second)
    assert counters == before, "recommend must not change the counters"
    assert calm_weather == weather_before, "recommend must not change the weather dict"


def test_time_defaults_to_now(city):
    assert list(recommend(city, START).columns) == RESULT_COLUMNS


def test_scores_are_sorted_within_a_pure_ranking(city, calm_weather):
    result = _rec(city, travel_mode="transit", diversity_lambda=1.0, weather_override=calm_weather)
    scores = result["FinalScore"].to_numpy()
    assert (np.diff(scores) <= 1e-12).all(), "with lambda 1 the order is by score"
    assert result["NormalizedScore"].between(0, 100).all()


def test_recorded_recommendations_push_a_venue_down(city, calm_weather):
    base = _rec(city, travel_mode="transit", weather_override=calm_weather)
    top = base["LOCATIE"].iloc[0]
    counters = Counters()
    for _ in range(40):
        record_recommendation(counters, city, [top], hour=14)
    assert counters.recommended[top] == 40
    assert counters.loc_hour[(top, 14)] == 40
    assert counters.district_hour[(city.loc2dist[top], 14)] == 40
    after = _rec(city, travel_mode="transit", counters=counters, weather_override=calm_weather)
    assert after["LOCATIE"].iloc[0] != top


def test_rain_favours_indoor_venues(city):
    sunny = {"Temperature_C": 24.0, "Rain_mm": 0.0, "Wind_kmh": 5.0, "Is_Sunny": True}
    storm = {"Temperature_C": 6.0, "Rain_mm": 15.0, "Wind_kmh": 50.0, "Gust_kmh": 70.0}
    kwargs = dict(travel_mode="transit", k=15, w_weather=1.0, w_rel=0.0, w_nov=0.0, w_time=0.0, w_pop=0.0, w_pressure=0.0)
    outdoor_sunny = (_rec(city, weather_override=sunny, **kwargs)["Venue_Type"] == "Outdoor").mean()
    outdoor_storm = (_rec(city, weather_override=storm, **kwargs)["Venue_Type"] == "Outdoor").mean()
    assert outdoor_storm < outdoor_sunny


def test_priced_method_returns_probabilities_prices_and_only_open_feasible_venues(sample_city, fitted):
    from tourist_flow.recommend import PRICED_COLUMNS

    start = sample_city.locations[0]
    result = recommend(sample_city, start, hour=14, month=7, k=5, method="priced", fitted=fitted)
    assert list(result.columns) == RESULT_COLUMNS + PRICED_COLUMNS
    assert 0 < len(result) <= 5 and start not in set(result["LOCATIE"])
    assert (result["sampling_prob"] > 0).all() and result["sampling_prob"].sum() <= 1 + 1e-9
    assert (result["crowding_price"] >= 0).all()
    assert result["FinalScore"].is_monotonic_decreasing
    assert recommend(sample_city, start, hour=3, month=7, method="priced", fitted=fitted).empty


def test_priced_method_needs_a_fitted_model(city):
    with pytest.raises(ValueError):
        recommend(city, START, method="priced")
    with pytest.raises(ValueError):
        recommend(city, START, method="nope")
