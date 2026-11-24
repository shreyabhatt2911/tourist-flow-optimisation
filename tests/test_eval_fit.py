import numpy as np

from tourist_flow.eval.choice import SCENARIOS
from tourist_flow.eval.crowding import MIN_CAPACITY
from tourist_flow.eval.fit import calibrate_scenarios, tune_alpha
from tourist_flow.eval.opportunities import build_opportunities


def test_fit_produces_aligned_tables(fitted):
    n = len(fitted.space.venues)
    assert fitted.space.dist_km.shape == (n, n)
    assert fitted.dwell.kernel.shape[0] == n
    assert fitted.capacity.shape == (n,) and (fitted.capacity >= MIN_CAPACITY).all()
    assert fitted.forecast.shape == (7, 12, n, 24)
    assert fitted.choice.counts.shape == (n, n)
    assert np.isclose(fitted.choice.pop.sum(), 1.0)


def test_the_legacy_recommender_sees_past_only_activity(fitted):
    city, space = fitted.legacy_city, fitted.space
    day = space.first_day + np.timedelta64(800, "D")  # in the test period, after the training data ends
    for venue in ("Rijksmuseum", "Moco Museum"):
        assert city.is_active(venue, day) == bool(space.active_on(day)[space.index[venue]])


def test_validation_opportunities_and_alpha_tuning(eval_visits, fitted):
    opps = build_opportunities(eval_visits, "validation", fitted.space, max_km=2.0)
    assert len(opps) > 1000
    assert opps.support[np.arange(len(opps)), opps.actual].all(), "the actual venue is always possible"
    assert not (opps.feasible & ~opps.support).any()
    assert opps.forced.mean() < 0.05
    alpha, table = tune_alpha(fitted.choice, opps)
    assert alpha in set(table["alpha"]) and len(table) == 4
    model = table.set_index("alpha").loc[alpha]
    assert model["top5"] > 0.2


def test_scenarios_are_calibrated_in_order(eval_visits, fitted):
    opps = build_opportunities(eval_visits, "validation", fitted.space, max_km=2.0)
    deltas = calibrate_scenarios(fitted.choice, opps)
    assert list(deltas) == list(SCENARIOS)
    assert 0 < deltas["pessimistic"] < deltas["central"] < deltas["optimistic"]
    assert calibrate_scenarios(fitted.choice, opps) == deltas, "calibration is seeded"
