import pandas as pd
import pytest

from tourist_flow.eval.split import PERIODS, card_periods, period_bounds, period_days, split_visits


def _visits(*rows):
    frame = pd.DataFrame(rows, columns=["CCID_UPPER", "DATUM"])
    frame["DATUM"] = pd.to_datetime(frame["DATUM"])
    frame["LOCATIE"] = "Rijksmuseum"
    return frame


def test_periods_are_contiguous_and_ordered():
    bounds = [period_bounds(name) for name in ("train", "validation", "test")]
    for (_, end), (start, _) in zip(bounds, bounds[1:]):
        assert start == end + pd.Timedelta(days=1)
    assert len(period_days("test")) == 366  # 2024 is a leap year


def test_a_card_belongs_to_the_period_of_its_first_scan():
    visits = _visits(
        ("a", "2023-06-30 16:00"), ("a", "2023-07-01 10:00"),  # starts in train, ends in validation
        ("b", "2023-07-01 00:00"),  # first day of validation, date-only time
        ("c", "2022-03-31 12:00"),  # before every period
        ("d", "2024-12-31 23:00"),
    )
    labels = card_periods(visits)
    assert labels.to_dict() == {"a": "train", "b": "validation", "c": None, "d": "test"}


def test_split_keeps_each_card_whole_and_on_one_side():
    visits = _visits(("a", "2023-06-30 16:00"), ("a", "2023-07-01 10:00"), ("b", "2023-07-02 10:00"))
    parts = split_visits(visits)
    assert set(parts) == set(PERIODS)
    assert list(parts["train"]["CCID_UPPER"]) == ["a", "a"]
    assert list(parts["validation"]["CCID_UPPER"]) == ["b"]
    assert parts["test"].empty
    cards = [set(part["CCID_UPPER"]) for part in parts.values()]
    assert not (cards[0] & cards[1]) and not (cards[0] & cards[2]) and not (cards[1] & cards[2])


def test_unknown_period_is_rejected():
    with pytest.raises(ValueError, match="unknown period"):
        period_bounds("holdout")
