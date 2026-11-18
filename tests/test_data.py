import numpy as np
import pandas as pd
import pytest

from tourist_flow.data import DataFormatError, DataNotFoundError, build_city_data, load_visits
from tourist_flow.venues import location_info, normalize_location_name


def test_normalize_location_name():
    assert normalize_location_name("Moco_Museum") == "Moco Museum"
    assert normalize_location_name(" Rijksmuseum_ ") == "Rijksmuseum"


def test_load_visits_cleans_the_raw_export(raw_frame, visits):
    assert raw_frame["LOCATIE"].str.contains("_").any(), "the raw export uses underscores"
    assert not visits["LOCATIE"].str.contains("_").any()
    assert pd.api.types.is_datetime64_any_dtype(visits["DATUM"])
    assert list(visits.columns)[0] == "CCID_UPPER", "the UTF-8 byte-order mark must not leak into the header"
    assert len(visits) == len(raw_frame.drop_duplicates())


def test_every_venue_in_the_data_is_known(visits):
    assert set(visits["LOCATIE"]) <= set(location_info)


def test_missing_file_gives_a_friendly_error(tmp_path):
    with pytest.raises(DataNotFoundError, match="TFO_DATA_PATH"):
        load_visits(tmp_path / "nope.csv")


def test_wrong_columns_give_a_friendly_error(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("a,b\n1,2\n")
    with pytest.raises(DataFormatError, match="missing the column"):
        load_visits(path)


def test_empty_table_is_rejected(visits):
    with pytest.raises(DataFormatError):
        build_city_data(visits.iloc[0:0])


def test_city_tables_are_consistent(city):
    n = len(city.locations)
    assert city.transition_matrix.shape == (n, n)
    assert city.similarity_matrix.shape == (n, n)
    assert city.time_score_by_hour.shape == (n, 24)

    row_sums = city.transition_matrix.sum(axis=1)
    has_outgoing = row_sums > 0
    assert np.allclose(row_sums[has_outgoing], 1.0), "P(next | current) must sum to 1"

    assert city.pop_norm.max() == pytest.approx(1.0)
    assert ((city.pop_norm > 0) & (city.pop_norm <= 1)).all()
    assert ((city.novelty >= 0) & (city.novelty < 1)).all()
    assert ((city.time_score_by_hour >= 0) & (city.time_score_by_hour <= 1)).all()
    assert np.allclose(np.diag(city.similarity_matrix)[has_outgoing], 1.0)


def test_most_popular_venue_is_least_novel(city):
    assert city.novelty[int(np.argmax(city.pop_norm))] == pytest.approx(0.0)


def test_every_venue_has_a_district_and_coordinates(city):
    for loc in city.locations:
        assert city.loc2dist[loc] in city.districts
        assert city.coords_of(loc) is not None
    assert city.coords_of("Not A Venue") is None
    listed = [loc for locs in city.locations_by_district.values() for loc in locs]
    assert sorted(listed) == sorted(city.locations)
