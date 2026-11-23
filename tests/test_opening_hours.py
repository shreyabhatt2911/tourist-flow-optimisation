"""Closed is a filter: a closed venue is never offered, whatever its score."""

import numpy as np
import pandas as pd
import pytest

from tourist_flow import config
from tourist_flow.data import build_city_data
from tourist_flow.geo import haversine_km
from tourist_flow.recommend import RESULT_COLUMNS, recommend
from tourist_flow.venues import location_info


def _offered(city, start, hour, weather, **kwargs):
    kwargs = {"month": 7, "k": 200, "top_pct": 0, "travel_mode": "transit", "as_of": "2024-07-15", **kwargs}
    return recommend(city, start, hour=hour, weather_override=weather, **kwargs)


def test_nothing_is_recommended_at_three_in_the_morning(city, calm_weather):
    for start in city.locations:
        result = _offered(city, start, 3, calm_weather)
        assert result.empty, start
        assert list(result.columns) == RESULT_COLUMNS


def test_the_venue_table_decides_opening_hours(city):
    assert location_info["Rijksmuseum"]["open_hour"] == 9 and location_info["Rijksmuseum"]["close_hour"] == 17
    assert not city.is_open("Rijksmuseum", 8)
    assert city.is_open("Rijksmuseum", 9)
    assert city.is_open("Rijksmuseum", 16)
    assert not city.is_open("Rijksmuseum", 17), "the closing hour is exclusive"
    assert not city.is_open("Rijksmuseum", 24)
    assert not city.is_open("Not A Venue", 12)


@pytest.mark.parametrize("hour", [8, 17, 20])
def test_a_venue_is_not_offered_outside_its_hours(city, calm_weather, hour):
    assert "Rijksmuseum" not in set(_offered(city, "Moco Museum", hour, calm_weather)["LOCATIE"])


def test_a_venue_is_offered_inside_its_hours(city, calm_weather):
    assert "Rijksmuseum" in set(_offered(city, "Moco Museum", 12, calm_weather)["LOCATIE"])


def test_every_offer_is_open_at_the_arrival_hour(city, calm_weather):
    start = "Rijksmuseum"
    lat0, lon0 = city.coords_of(start)
    for hour in range(8, 23):
        for venue in _offered(city, start, hour, calm_weather)["LOCATIE"]:
            km = haversine_km(lat0, lon0, *city.coords_of(venue))
            arrival = hour + 1 if km > config.NEXT_HOUR_ARRIVAL_KM else hour
            assert city.is_open(venue, arrival), (venue, hour)


def test_a_distant_venue_closing_next_hour_is_not_offered(city, calm_weather):
    start = "Rijksmuseum"
    lat0, lon0 = city.coords_of(start)
    far = [
        loc for loc in city.locations
        if haversine_km(lat0, lon0, *city.coords_of(loc)) > config.NEXT_HOUR_ARRIVAL_KM
        and location_info[loc]["close_hour"] == 17
    ]
    assert far, "the fixture should contain a distant venue closing at 17:00"
    offered = set(_offered(city, start, 16, calm_weather, travel_mode="transit")["LOCATIE"])
    assert not offered & set(far)


def _scans(venue, hours_and_counts):
    rows = [(f"c{hour}{i}", venue, 24, f"2023-05-01 {hour:02d}:30:00", "Centrum")
            for hour, count in hours_and_counts.items() for i in range(count)]
    frame = pd.DataFrame(rows, columns=["CCID_UPPER", "LOCATIE", "KAARTDUUR", "DATUM", "STADSDEEL"])
    frame["DATUM"] = pd.to_datetime(frame["DATUM"])
    return frame


def test_without_known_hours_stray_scans_do_not_open_a_venue():
    venue = "WIA Walking Tour"
    assert location_info[venue]["open_hour"] is None, "this venue relies on its scans for opening hours"
    city = build_city_data(_scans(venue, {3: 1, 10: 60, 11: 39}))  # 1% of scans at 03:00
    assert not city.is_open(venue, 3)
    assert city.is_open(venue, 10) and city.is_open(venue, 11)
    assert not city.is_open(venue, 12)


def test_without_known_hours_two_percent_of_scans_is_enough():
    venue = "WIA Walking Tour"
    city = build_city_data(_scans(venue, {9: 2, 10: 98}))
    assert city.is_open(venue, 9)


def test_scans_add_hours_to_the_table_but_stray_scans_do_not():
    # Rijksmuseum's table hours are 9-17; 5% of these scans are at 18:00 and 1% at 20:00.
    city = build_city_data(_scans("Rijksmuseum", {10: 60, 12: 34, 18: 5, 20: 1}))
    assert city.is_open("Rijksmuseum", 18), "an hour with real use is open even outside the table hours"
    assert not city.is_open("Rijksmuseum", 20), "1% of scans is not enough"
    assert city.is_open("Rijksmuseum", 9), "scans never remove an hour the table lists"


def test_an_open_hour_without_scans_counts_as_quiet_and_closed_hours_score_zero():
    city = build_city_data(_scans("Rijksmuseum", {10: 5, 11: 10}))
    i = city.index["Rijksmuseum"]
    assert city.time_score_by_hour[i, 9] == 1.0, "open, no scans recorded"
    assert city.time_score_by_hour[i, 11] == 0.0, "the busiest hour"
    assert city.time_score_by_hour[i, 20] == 0.0, "closed"
    assert np.array_equal(city.open_by_hour[i], [9 <= hour < 17 for hour in range(24)])
