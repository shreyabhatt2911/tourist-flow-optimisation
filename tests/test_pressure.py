"""District pressure on the corrected areas."""

import pandas as pd
import pytest

from tourist_flow import config
from tourist_flow.data import build_city_data
from tourist_flow.venues import DISTRICT_NAMES, location_info, venue_area


def _visits(*rows):
    frame = pd.DataFrame(rows, columns=["LOCATIE", "DATUM"])
    frame["DATUM"] = pd.to_datetime(frame["DATUM"])
    frame["CCID_UPPER"] = [f"card{i}" for i in range(len(frame))]
    frame["KAARTDUUR"], frame["STADSDEEL"] = 24, "Algemeen"
    return frame


def test_venue_area_is_the_district_or_the_region():
    assert venue_area("Rijksmuseum") == "Zuid"
    assert venue_area("Zaans Museum") == "Zaanstreek"
    assert venue_area("Not A Venue") is None


def test_pressure_is_scans_per_day_relative_to_the_mean_over_open_hours():
    # Rijksmuseum is the only venue in the area and is open 9-17, so the mean runs over eight hours.
    rows = [("Rijksmuseum", f"2023-05-0{day} 10:{m:02d}:00") for day in (1, 2) for m in range(6)]
    rows += [("Rijksmuseum", f"2023-05-0{day} 12:{m:02d}:00") for day in (1, 2) for m in range(2)]
    city = build_city_data(_visits(*rows))
    # Scans per day: 6 at 10:00 and 2 at 12:00, so the mean over eight open hours is 1.
    assert city.pressure_lookup[("Zuid", 10)] == pytest.approx(min(6.0, config.PRESSURE_CAP))
    assert city.pressure_lookup[("Zuid", 12)] == pytest.approx(2.0)
    assert city.pressure_lookup[("Zuid", 9)] == 0.0, "an open hour without scans has no pressure"
    assert ("Zuid", 20) not in city.pressure_lookup, "closed hours have no pressure"


def test_the_number_of_days_does_not_change_relative_pressure():
    one_day = [("Rijksmuseum", "2023-05-01 10:00:00"), ("Rijksmuseum", "2023-05-01 12:00:00")]
    two_days = one_day + [("Rijksmuseum", "2023-05-02 10:00:00"), ("Rijksmuseum", "2023-05-02 12:00:00")]
    assert build_city_data(_visits(*one_day)).pressure_lookup == pytest.approx(
        build_city_data(_visits(*two_days)).pressure_lookup
    )


def test_venues_outside_amsterdam_are_grouped_by_region():
    city = build_city_data(_visits(("Zaans Museum", "2023-05-01 11:00:00"), ("De Kat Verfmolen", "2023-05-01 12:00:00")))
    assert city.districts == ("Zaanstreek",)
    assert set(city.locations_by_district["Zaanstreek"]) == {"Zaans Museum", "De Kat Verfmolen"}
    assert city.loc2dist["De Kat Verfmolen"] == "Zaanstreek"


def test_the_sample_shows_the_seven_districts_and_then_the_regions(sample_city):
    regions = {info["region"] for info in location_info.values()} - {"Amsterdam"}
    assert sample_city.districts[:7] == tuple(DISTRICT_NAMES)
    assert set(sample_city.districts[7:]) == regions
    assert "Algemeen" not in sample_city.districts
    assert "Outside Amsterdam" not in sample_city.districts
    assert set(sample_city.district_visits.index) == set(sample_city.districts)


def test_pressure_stays_within_its_cap(sample_city):
    assert all(0 <= value <= config.PRESSURE_CAP for value in sample_city.pressure_lookup.values())
