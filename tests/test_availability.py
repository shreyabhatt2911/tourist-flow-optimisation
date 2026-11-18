"""A venue is on offer only while it is active in the data."""

import pandas as pd
import pytest

from tourist_flow.data import activity_table, build_city_data
from tourist_flow.recommend import recommend


def _visits(*rows):
    frame = pd.DataFrame(rows, columns=["LOCATIE", "DATUM"])
    frame["DATUM"] = pd.to_datetime(frame["DATUM"])
    frame["CCID_UPPER"] = [f"card{i}" for i in range(len(frame))]
    frame["KAARTDUUR"], frame["STADSDEEL"] = 24, "Centrum"
    return frame


@pytest.fixture(scope="module")
def small_city():
    return build_city_data(
        _visits(("Rijksmuseum", "2023-01-10 10:00:00"), ("Moco Museum", "2023-01-01 10:00:00"), ("Moco Museum", "2023-06-01 10:00:00"))
    )


@pytest.mark.parametrize(
    ("date", "active"),
    [
        ("2023-01-09", False),  # before the first scan
        ("2023-01-10", True),  # the day of the scan counts
        ("2023-02-08", True),  # day 30 of the window
        ("2023-02-09", False),  # day 31
    ],
)
def test_the_active_window_is_thirty_days(small_city, date, active):
    assert small_city.is_active("Rijksmuseum", date) is active


def test_a_venue_can_become_active_again(small_city):
    assert small_city.is_active("Moco Museum", "2023-01-15")
    assert not small_city.is_active("Moco Museum", "2023-04-01")
    assert small_city.is_active("Moco Museum", "2023-06-15")


def test_dates_outside_the_data_and_unknown_venues_are_inactive(small_city):
    assert not small_city.is_active("Moco Museum", "2022-01-01")
    assert not small_city.is_active("Moco Museum", "2030-01-01")
    assert not small_city.is_active("Not A Venue", "2023-01-15")


def test_activity_table_has_every_month_between_first_and_last_scan():
    table = activity_table(
        _visits(("Rijksmuseum", "2023-01-10 10:00:00"), ("Moco Museum", "2023-03-02 10:00:00"))
    )
    assert [str(month) for month in table.columns] == ["2023-01", "2023-02", "2023-03"]
    assert table.loc["Rijksmuseum"].tolist() == [True, False, False]
    assert table.loc["Moco Museum"].tolist() == [False, False, True]


def _offers(city, venue, as_of, calm_weather):
    """Whether any start venue is recommended ``venue`` on ``as_of``, with no popularity filter."""
    return any(
        venue in set(
            recommend(
                city, start, hour=14, month=6, k=200, top_pct=0, travel_mode="transit", as_of=as_of,
                weather_override=calm_weather,
            )["LOCATIE"]
        )
        for start in city.locations
        if start != venue
    )


def test_van_gogh_is_never_recommended_after_leaving_the_card(sample_city, calm_weather):
    assert not _offers(sample_city, "Van Gogh museum", "2024-06-01", calm_weather)


def test_lookout_follows_its_absence_from_the_card(sample_city, calm_weather):
    assert not _offers(sample_city, "Lookout", "2023-06-01", calm_weather)
    assert _offers(sample_city, "Lookout", "2024-06-01", calm_weather)


def test_as_of_defaults_to_the_last_date_in_the_data(city, calm_weather):
    implicit = recommend(city, "Rijksmuseum", hour=14, month=7, weather_override=calm_weather)
    explicit = recommend(city, "Rijksmuseum", hour=14, month=7, weather_override=calm_weather, as_of=city.date_max)
    assert implicit.equals(explicit)
