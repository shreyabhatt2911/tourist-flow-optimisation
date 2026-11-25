"""The committed results load, and the published real-data file holds aggregates only."""

import json

import pytest

from tourist_flow import results


def test_both_committed_sources_are_available():
    assert results.available() == ["real_test_2024", "sample"]


@pytest.mark.parametrize("source", ["real_test_2024", "sample"])
def test_results_load_with_all_policies_and_scenarios(source):
    r = results.load(source)
    assert r.policies == results.POLICY_ORDER
    assert r.scenarios == results.SCENARIO_ORDER
    table = r.comparison("central")
    assert list(table["policy"]) == results.POLICY_ORDER
    assert (table["NOR_low"] <= table["NOR"]).all() and (table["NOR"] <= table["NOR_high"]).all()
    curve = r.follow_rate_curve()
    assert sorted(curve["follow_rate"].unique()) == [0.05, 0.10, 0.20]
    assert not r.top_receivers("priced").empty


def test_published_real_results_are_the_test_year_and_aggregate_only():
    r = results.load("real_test_2024")
    assert r.meta["data"] == "real" and r.meta["period"] == "test"
    assert "approved" in r.meta["note"]
    assert set(r.records.columns) == {"policy", "scenario", "metric", "value", "ci_low", "ci_high"}
    assert (r.receivers["redirects"] >= 10).all()
    text = json.dumps(r.meta)
    assert "/Users" not in text and "TFO_DATA_PATH" not in text


def test_the_headline_quoted_in_the_docs_matches_the_published_file():
    r = results.load("real_test_2024")
    assert r.value("priced", "NOR") == pytest.approx(0.203, abs=5e-4)
    assert r.value("priced", "NOR_minus_legacy") == pytest.approx(0.077, abs=5e-4)
    assert r.value("random", "NOR") == pytest.approx(0.062, abs=5e-4)
