import pandas as pd

from scripts.make_synthetic_data import generate

COLUMNS = ["CCID_UPPER", "LOCATIE", "KAARTDUUR", "DATUM", "DIGITALCARD", "STADSDEEL"]


def test_schema_matches_the_real_export(raw_frame):
    assert list(raw_frame.columns) == COLUMNS
    assert set(raw_frame["KAARTDUUR"]) <= {24, 48, 72, 96, 120}
    assert set(raw_frame["DIGITALCARD"]) <= {0, 1}
    assert raw_frame["DATUM"].str.match(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{3}$").all()
    assert raw_frame["CCID_UPPER"].nunique() == 3000


def test_ids_are_marked_as_synthetic(raw_frame):
    assert raw_frame["CCID_UPPER"].str.startswith(("FA", "SYN")).all()


def test_same_seed_gives_the_same_data():
    first = generate(n_cards=150, seed=3, start="2024-05-01", end="2024-05-31")
    again = generate(n_cards=150, seed=3, start="2024-05-01", end="2024-05-31")
    other = generate(n_cards=150, seed=4, start="2024-05-01", end="2024-05-31")
    assert first.equals(again)
    assert not first.equals(other)


def test_partner_changes_from_the_brief_are_reproduced():
    frame = generate(n_cards=4000, seed=11, start="2022-01-01", end="2024-12-31")
    when = pd.to_datetime(frame["DATUM"])
    van_gogh = when[frame["LOCATIE"].str.contains("Van_Gogh")]
    lookout = when[frame["LOCATIE"] == "Lookout"]
    assert len(van_gogh) > 0 and van_gogh.max() < pd.Timestamp("2022-07-15")
    assert len(lookout) > 0
    assert not ((lookout >= "2023-02-01") & (lookout < "2024-02-01")).any()
    assert (lookout >= "2024-03-01").any()
