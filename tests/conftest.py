"""Shared fixtures. Tests never touch the private data or the network.

Everything runs on a small synthetic dataset produced by the project's own generator.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_CSV = REPO_ROOT / "data" / "sample" / "citycard_sample.csv"

# Make sure nothing picks up a developer's private data path from a local .env file.
os.environ["TFO_DATA_PATH"] = str(SAMPLE_CSV)

from scripts.make_synthetic_data import generate, write_csv  # noqa: E402
from tourist_flow import config  # noqa: E402
from tourist_flow.data import build_city_data, load_visits  # noqa: E402

CALM_WEATHER = {"Temperature_C": 15.0, "Rain_mm": 0.0, "Wind_kmh": 10.0}


@pytest.fixture(autouse=True)
def _no_api_keys(monkeypatch):
    """No test may use a real API key (so no test can reach KNMI or Google)."""
    monkeypatch.setattr(config, "get_knmi_api_key", lambda: None)
    monkeypatch.setattr(config, "get_google_maps_api_key", lambda: None)


@pytest.fixture(scope="session")
def raw_frame():
    """About 3,000 synthetic cards over one year, in the raw export layout."""
    return generate(n_cards=3000, seed=7, start="2024-01-01", end="2024-12-31")


@pytest.fixture(scope="session")
def csv_path(raw_frame, tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "visits.csv"
    write_csv(raw_frame, path)
    return path


@pytest.fixture(scope="session")
def visits(csv_path):
    return load_visits(csv_path)


@pytest.fixture(scope="session")
def city(visits):
    return build_city_data(visits)


@pytest.fixture(scope="session")
def sample_city():
    """The committed sample dataset, for checks that depend on its three-year span."""
    return build_city_data(load_visits(SAMPLE_CSV))


@pytest.fixture(scope="session")
def eval_visits(tmp_path_factory):
    """Synthetic cards spanning the train, validation and test periods, cleaned like the real data."""
    path = tmp_path_factory.mktemp("eval") / "visits.csv"
    write_csv(generate(n_cards=2500, seed=21, start="2022-04-01", end="2024-12-31"), path)
    return load_visits(path)


@pytest.fixture(scope="session")
def fitted(eval_visits):
    from tourist_flow.eval.fit import fit

    return fit(eval_visits)


@pytest.fixture
def calm_weather():
    return dict(CALM_WEATHER)
