import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from tourist_flow import config, weather
from tourist_flow.weather import Observations

NOW = datetime(2026, 7, 1, 12, 0, tzinfo=timezone.utc)
NAN = float("nan")


def _obs(observed_at=NOW - timedelta(minutes=10), **values):
    """Three stations: one 1 km away, one about 12 km away, one about 300 km away."""
    stations = dict(
        station_codes=("NEAR", "MID", "FAR"),
        station_names=("Near", "Mid", "Far"),
        lat=np.array([52.37, 52.30, 50.00]),
        lon=np.array([4.89, 4.76, 6.00]),
    )
    return Observations(observed_at=observed_at, filename="test.nc", values={k: np.array(v) for k, v in values.items()}, **stations)


@pytest.mark.parametrize(
    "value, expected",
    [(0, "No Rain"), (1.9, "Light Rain"), (2, "Moderate Rain"), (10, "Heavy Rain"), (NAN, "Unknown"), (None, "Unknown")],
)
def test_classify_rain(value, expected):
    assert weather.classify_rain(value) == expected


@pytest.mark.parametrize(
    "value, expected",
    [(-1, "Freezing Cold"), (0, "Cold"), (8, "Cool"), (16, "Comfortable"), (24, "Warm"), (30, "Hot"), (NAN, "Unknown")],
)
def test_classify_temperature(value, expected):
    assert weather.classify_temperature(value) == expected


def test_missing_values_are_never_classified_as_extreme():
    for classify in (weather.classify_wind, weather.classify_visibility, weather.classify_gusts):
        assert classify(NAN) == "Unknown"


def test_normalize_weather_fills_gaps_with_neutral_values():
    assert weather.normalize_weather(None)["Temperature_C"] == weather.NEUTRAL_WEATHER["Temperature_C"]
    filled = weather.normalize_weather({"Temperature_C": NAN, "Rain_mm": None, "Wind_kmh": 20})
    assert filled["Temperature_C"] == weather.NEUTRAL_WEATHER["Temperature_C"]
    assert filled["Rain_mm"] == 0.0
    assert filled["Gust_kmh"] == 20, "a missing gust defaults to the wind speed"
    assert filled["Is_Sunny"] is False
    assert not any(isinstance(v, float) and math.isnan(v) for v in filled.values())


@pytest.mark.parametrize("month", range(1, 13))
def test_weather_scores_stay_in_range_and_react_to_rain(month):
    dry = weather.normalize_weather({"Temperature_C": 20, "Rain_mm": 0, "Wind_kmh": 5, "Is_Sunny": True})
    wet = weather.normalize_weather({"Temperature_C": 8, "Rain_mm": 12, "Wind_kmh": 40})
    for conditions in (dry, wet):
        for kind in ("indoor", "outdoor", "other"):
            assert 0 <= weather.compute_weather_score(conditions, kind, month) <= 1
    assert weather.compute_weather_score(wet, "indoor", month) > weather.compute_weather_score(dry, "indoor", month)
    assert weather.compute_weather_score(wet, "outdoor", month) < weather.compute_weather_score(dry, "outdoor", month)
    assert sum(weather.get_seasonal_weights(month)) == pytest.approx(1.0)


def test_each_value_comes_from_the_nearest_station_that_reports_it():
    obs = _obs(ta=[NAN, 18.0, 5.0], R1H=[0.4, 0.0, 9.0], ff=[5.0, 2.0, 1.0], ss=[10.0, 0.0, 0.0])
    result = weather.weather_at(obs, 52.37, 4.90, now=NOW)
    assert result["source"] == weather.SOURCE_LIVE
    assert result["Temperature_C"] == 18.0, "the nearest station has no temperature, so the next one is used"
    assert result["Rain_mm"] == 0.4
    assert result["Wind_kmh"] == pytest.approx(18.0)  # 5 m/s
    assert result["Is_Sunny"] is True, "10 minutes of sun in a 10-minute interval is sunny"
    assert result["stations"]["Temperature_C"] == "MID"
    assert not any(isinstance(v, float) and math.isnan(v) for v in result.values())


def test_far_away_stations_are_ignored():
    obs = _obs(ta=[NAN, NAN, 30.0], R1H=[0.0, 0.0, 0.0], ff=[3.0, 3.0, 3.0])
    result = weather.weather_at(obs, 52.37, 4.90, now=NOW)
    assert result["Temperature_C"] == weather.NEUTRAL_WEATHER["Temperature_C"]
    assert "Temperature_C" in result["missing"]


def test_sunshine_needs_most_of_the_interval():
    obs = _obs(ta=[15.0, 15.0, 15.0], ss=[2.0, 10.0, 10.0])
    assert weather.weather_at(obs, 52.37, 4.90, now=NOW)["Is_Sunny"] is False


def test_stale_observation_falls_back():
    old = _obs(observed_at=NOW - timedelta(minutes=config.WEATHER_MAX_AGE_MINUTES + 30), ta=[15.0, 15.0, 15.0])
    result = weather.weather_at(old, 52.37, 4.90, now=NOW)
    assert result["source"] == weather.SOURCE_FALLBACK
    assert "old" in result["reason"]


def test_no_usable_station_falls_back():
    obs = _obs(ta=[NAN, NAN, NAN], R1H=[NAN, NAN, NAN], ff=[NAN, NAN, NAN])
    assert weather.weather_at(obs, 52.37, 4.90, now=NOW)["source"] == weather.SOURCE_FALLBACK


def test_without_a_key_live_weather_degrades_gracefully():
    with pytest.raises(weather.WeatherUnavailable):
        weather.fetch_latest_observations()
    result = weather.get_live_weather(*config.CITY_CENTER)
    assert result["source"] == weather.SOURCE_FALLBACK
    assert result["Temperature_C"] == weather.NEUTRAL_WEATHER["Temperature_C"]
