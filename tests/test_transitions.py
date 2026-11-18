"""Boundary cases of the one definition of a move between two venues."""

import pandas as pd
import pytest

from tourist_flow.data import build_city_data, build_transitions

COLUMNS = ["card", "date", "origin", "dest", "t_origin", "t_dest", "gap_h"]


def _visits(*rows):
    frame = pd.DataFrame(rows, columns=["CCID_UPPER", "LOCATIE", "DATUM"])
    frame["DATUM"] = pd.to_datetime(frame["DATUM"], format="ISO8601")
    frame["KAARTDUUR"], frame["STADSDEEL"] = 24, "Centrum"
    frame["time_unknown"] = frame["DATUM"] == frame["DATUM"].dt.normalize()
    return frame


def _pair(first, second, venue_b="B"):
    return _visits(("c", "A", first), ("c", venue_b, second))


def test_a_normal_move_is_returned_with_all_columns():
    result = build_transitions(_pair("2023-05-01 10:00:00", "2023-05-01 11:30:00"))
    assert list(result.columns) == COLUMNS
    row = result.iloc[0]
    assert (row["card"], row["origin"], row["dest"]) == ("c", "A", "B")
    assert row["date"] == pd.Timestamp("2023-05-01")
    assert row["gap_h"] == pytest.approx(1.5)


@pytest.mark.parametrize(
    ("second", "kept"),
    [
        ("2023-05-01 10:05:00", False),  # exactly 5 minutes is too short
        ("2023-05-01 10:05:01", True),
        ("2023-05-01 14:00:00", True),  # exactly 4 hours still counts
        ("2023-05-01 14:00:01", False),
    ],
)
def test_gap_limits(second, kept):
    assert len(build_transitions(_pair("2023-05-01 10:00:00", second))) == int(kept)


def test_scans_on_different_days_are_not_a_move():
    assert build_transitions(_pair("2023-05-01 23:30:00", "2023-05-02 00:30:00")).empty


def test_the_same_venue_twice_is_not_a_move():
    assert build_transitions(_pair("2023-05-01 10:00:00", "2023-05-01 11:00:00", venue_b="A")).empty


def test_different_cards_are_never_linked():
    assert build_transitions(_visits(("c", "A", "2023-05-01 10:00:00"), ("d", "B", "2023-05-01 11:00:00"))).empty


def test_an_unknown_time_breaks_the_chain_on_both_sides():
    visits = _visits(
        ("c", "A", "2023-05-01 00:00:00"),  # date only: sorts first, says nothing about the order
        ("c", "B", "2023-05-01 10:00:00"),
        ("c", "C", "2023-05-01 11:00:00"),
    )
    result = build_transitions(visits)
    assert list(zip(result["origin"], result["dest"])) == [("B", "C")]


def test_only_consecutive_scans_are_paired():
    visits = _visits(
        ("c", "A", "2023-05-01 10:00:00"),
        ("c", "B", "2023-05-01 11:00:00"),
        ("c", "C", "2023-05-01 12:00:00"),
    )
    result = build_transitions(visits)
    assert list(zip(result["origin"], result["dest"])) == [("A", "B"), ("B", "C")]


def test_input_order_does_not_matter():
    visits = _visits(("c", "B", "2023-05-01 11:00:00"), ("c", "A", "2023-05-01 10:00:00"))
    result = build_transitions(visits)
    assert list(zip(result["origin"], result["dest"])) == [("A", "B")]


def test_no_visits_gives_an_empty_frame_with_the_columns():
    assert list(build_transitions(_visits()).columns) == COLUMNS


def test_the_recommender_tables_use_these_transitions():
    visits = _visits(
        ("c", "Rijksmuseum", "2023-05-01 10:00:00"),
        ("c", "Moco Museum", "2023-05-01 11:00:00"),
        ("c", "Foam Fotografiemuseum", "2023-05-02 10:00:00"),  # next day: no move
    )
    city = build_city_data(visits)
    assert list(zip(city.transition_prob["LOCATIE"], city.transition_prob["Next_Location"])) == [
        ("Rijksmuseum", "Moco Museum")
    ]
