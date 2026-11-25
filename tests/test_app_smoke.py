"""The dashboard must render end to end on the sample data without any exception."""

import pytest
from streamlit.testing.v1 import AppTest

from tests.conftest import REPO_ROOT, SAMPLE_CSV
from tourist_flow.data import load_visits


@pytest.fixture(scope="module")
def app():
    assert SAMPLE_CSV.is_file(), "run scripts/make_synthetic_data.py first"
    return AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=120).run()


def test_app_renders_without_errors(app):
    assert not app.exception, [e.value for e in app.exception]
    assert not app.error, [e.value for e in app.error]
    assert len(app.tabs) == 4


def test_app_offers_every_venue(app):
    location_pickers = [box for box in app.selectbox if len(box.options) > 50]
    assert location_pickers, "expected a venue selector"
    n_venues = load_visits(SAMPLE_CSV)["LOCATIE"].nunique()  # venues with scans in the valid date window
    assert all(len(box.options) == n_venues for box in location_pickers)


def test_app_survives_a_manual_weather_scenario(app):
    toggle = next(t for t in app.toggle if "KNMI" in t.label)
    toggle.set_value(False).run()
    assert not app.exception, [e.value for e in app.exception]
    toggle.set_value(True).run()
    assert not app.exception, [e.value for e in app.exception]


def test_missing_data_shows_a_message_instead_of_crashing(monkeypatch, tmp_path):
    monkeypatch.setenv("TFO_DATA_PATH", str(tmp_path / "missing.csv"))
    import streamlit as st

    st.cache_resource.clear()
    broken = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=120).run()
    st.cache_resource.clear()
    assert not broken.exception, [e.value for e in broken.exception]
    assert any("could not be loaded" in e.value for e in broken.error)


def test_app_defaults_to_the_priced_method_and_can_switch_to_legacy(app):
    # Pin the hour: with the current time the test would see no open venue at night.
    next(t for t in app.toggle if t.label == "Use Current Time").set_value(False).run()
    next(s for s in app.slider if s.label == "Select hour").set_value(14).run()
    radio = next(r for r in app.radio if r.label == "Recommendation method")
    assert radio.value.startswith("Priced")
    assert any(m.label == "Sampling probability" for m in app.metric)
    radio.set_value("Legacy (weighted score)").run()
    assert not app.exception, [e.value for e in app.exception]
    assert not any(m.label == "Sampling probability" for m in app.metric)
    radio.set_value("Priced (crowding prices)").run()
    next(t for t in app.toggle if t.label == "Use Current Time").set_value(True).run()
