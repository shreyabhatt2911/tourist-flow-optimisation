import pandas as pd

from tests.conftest import SAMPLE_CSV
from tourist_flow.venues import (
    AMSTERDAM_REGION,
    CATEGORIES,
    DISTRICT_NAMES,
    HOURS_SOURCES,
    OUTSIDE_AMSTERDAM,
    VENUES_CSV,
    location_info,
    normalize_location_name,
)


def _table():
    return pd.read_csv(VENUES_CSV, keep_default_na=False)


def test_table_has_one_row_per_venue():
    table = _table()
    assert len(table) == 109
    assert table["name"].is_unique
    assert set(table["name"]) == set(location_info)


def test_every_sample_venue_is_in_the_table():
    raw = pd.read_csv(SAMPLE_CSV, encoding="utf-8-sig", usecols=["LOCATIE"])["LOCATIE"].unique()
    assert {normalize_location_name(name) for name in raw} <= set(location_info)


def test_coordinates_lie_inside_the_netherlands():
    for info in location_info.values():
        lat, lon = info["coords"]
        assert 50.7 <= lat <= 53.6 and 3.3 <= lon <= 7.3


def test_labels_come_from_the_allowed_lists():
    for name, info in location_info.items():
        assert info["district"] in [*DISTRICT_NAMES, OUTSIDE_AMSTERDAM], name
        assert info["category"] in CATEGORIES, name
        assert info["type"] in ("Indoor", "Outdoor"), name
        assert info["hours_source"] in HOURS_SOURCES, name
        assert (info["district"] == OUTSIDE_AMSTERDAM) == (info["region"] != AMSTERDAM_REGION), name


def test_opening_hours_are_consistent():
    for name, info in location_info.items():
        opens, closes = info["open_hour"], info["close_hour"]
        if info["hours_source"] == "data":
            assert opens is None and closes is None, name
        else:
            assert 0 <= opens < closes <= 24, name


def test_only_operators_without_a_fixed_site_are_unverified():
    unverified = {name for name, info in location_info.items() if not info["coord_verified"]}
    assert len(unverified) == 7
    assert all(location_info[name]["category"] in ("canal_cruise", "tour", "ferry") for name in unverified)


def test_departure_point_operators_are_not_fixed_locations():
    for name, info in location_info.items():
        assert info["fixed_location"] == (info["category"] not in ("canal_cruise", "tour", "ferry")), name
