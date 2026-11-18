"""Each cleaning rule of ``clean_visits`` on a small hand-built frame."""

import pandas as pd

from scripts.make_synthetic_data import write_csv
from tourist_flow.data import UNKNOWN_DISTRICT, CleaningReport, build_city_data, clean_visits, load_visits


def _frame(rows):
    frame = pd.DataFrame(rows, columns=["CCID_UPPER", "LOCATIE", "KAARTDUUR", "DATUM", "DIGITALCARD", "STADSDEEL"])
    frame["DATUM"] = pd.to_datetime(frame["DATUM"], format="ISO8601")
    return frame


def _row(card="A", venue="Rijksmuseum", when="2023-05-01 10:00:00.000", hours=24, label="Zuid"):
    return (card, venue, hours, when, 0, label)


def test_exact_duplicates_are_dropped_but_near_duplicates_stay():
    cleaned, report = clean_visits(_frame([_row(), _row(), _row(when="2023-05-01 10:00:01.000")]))
    assert len(cleaned) == 2
    assert report.duplicates_removed == 1


def test_rows_before_the_first_valid_date_are_dropped():
    rows = [_row(when="2022-03-31 23:59:59.000"), _row(when="2022-04-01 00:00:01.000")]
    cleaned, report = clean_visits(_frame(rows))
    assert list(cleaned["DATUM"]) == [pd.Timestamp("2022-04-01 00:00:01")]
    assert report.early_rows_removed == 1


def test_only_exact_midnight_is_marked_as_unknown_time():
    rows = [_row(when="2023-05-01 00:00:00.000"), _row(when="2023-05-02 00:00:00.001"), _row(when="2023-05-03 09:00:00")]
    cleaned, report = clean_visits(_frame(rows))
    assert list(cleaned["time_unknown"]) == [True, False, False]
    assert report.time_unknown_marked == 1
    assert len(cleaned) == 3, "unknown times stay in the data for daily counts"


def test_unknown_times_do_not_enter_hourly_tables():
    rows = [_row(when="2023-05-01 00:00:00.000"), _row(when="2023-05-01 10:00:00.000", card="B")]
    cleaned, _ = clean_visits(_frame(rows))
    city = build_city_data(cleaned)
    assert set(city.time_profile["HOUR"]) == {10}
    assert {hour for (_, hour), value in city.pressure_lookup.items() if value > 0} == {10}


def test_a_gap_beyond_validity_plus_a_day_starts_a_new_card():
    rows = [
        _row(when="2023-05-01 10:00:00"),
        _row(when="2023-05-03 10:00:00", venue="Moco Museum"),  # exactly 24 + 24 h: same card
        _row(when="2023-05-05 10:00:01", venue="Stedelijk Museum"),  # just over: second use
        _row(when="2023-05-20 10:00:00", venue="Foam Fotografiemuseum"),  # third use
    ]
    cleaned, report = clean_visits(_frame(rows))
    assert list(cleaned["CCID_UPPER"]) == ["A", "A", "A#2", "A#3"]
    assert report.card_ids_split == 2


def test_card_splitting_does_not_depend_on_row_order():
    rows = [_row(when="2023-05-20 10:00:00", venue="Moco Museum"), _row(when="2023-05-01 10:00:00")]
    cleaned, _ = clean_visits(_frame(rows))
    assert dict(zip(cleaned["LOCATIE"], cleaned["CCID_UPPER"])) == {"Rijksmuseum": "A", "Moco Museum": "A#2"}


def test_districts_come_from_the_venue_table():
    rows = [_row(venue="Stromma", label="Algemeen"), _row(venue="Zaans Museum", label="Zaandam", card="B")]
    cleaned, report = clean_visits(_frame(rows))
    assert list(cleaned["STADSDEEL"]) == ["Centrum", "Outside Amsterdam"]
    assert list(cleaned["STADSDEEL_RAW"]) == ["Algemeen", "Zaandam"]
    assert report.rows_relabelled == 2


def test_a_venue_missing_from_the_table_is_reported():
    cleaned, report = clean_visits(_frame([_row(venue="Brand New Venue", label="Algemeen")]))
    assert list(cleaned["STADSDEEL"]) == [UNKNOWN_DISTRICT]
    assert report.rows_unknown_venue == 1


def test_load_visits_can_return_the_report(tmp_path):
    raw = _frame([_row(), _row(), _row(when="2021-01-01 10:00:00.000", card="B")])
    raw["DATUM"] = raw["DATUM"].dt.strftime("%Y-%m-%d %H:%M:%S.000")
    path = write_csv(raw, tmp_path / "visits.csv")

    visits, report = load_visits(path, return_report=True)
    assert isinstance(report, CleaningReport)
    assert report.rows_read == 3
    assert report.rows_kept == len(visits) == 1
    assert len(load_visits(path)) == 1
