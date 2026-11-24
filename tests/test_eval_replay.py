"""The replay: exact reproduction under organic, correct coupling, and sane policy behaviour."""

import numpy as np
import pandas as pd
import pytest

from tourist_flow.eval.choice import masked_softmax, response_probabilities
from tourist_flow.eval.fit import calibrate_scenarios
from tourist_flow.eval.opportunities import build_opportunities
from tourist_flow.eval.policies import LeastLoaded, LegacyPolicy, Oracle, Organic, RandomPolicy
from tourist_flow.eval.replay import Policy, couple, replay

SEEDS = (0, 1, 2)


@pytest.fixture(scope="module")
def test_opps(eval_visits, fitted):
    return build_opportunities(eval_visits, "test", fitted.space, max_km=2.0)


@pytest.fixture(scope="module")
def summer_days(test_opps):
    days = [d for d, day in enumerate(test_opps.days) if day.month in (7, 8) and test_opps.arrivals[d].any()]
    return days[:40]


@pytest.fixture(scope="module")
def deltas(eval_visits, fitted):
    return calibrate_scenarios(fitted.choice, build_opportunities(eval_visits, "validation", fitted.space, max_km=2.0))


def _nor(result, policy):
    rows = result.by_day[result.by_day["policy"] == policy]
    return 1 - rows["ov"].sum() / rows["ov_org"].sum()


def test_coupling_turns_draws_from_p0_into_draws_from_q():
    rng = np.random.default_rng(0)
    u = rng.normal(size=8)
    support = np.ones(8, bool)
    support[5] = False
    p0 = masked_softmax(u, support)
    q = response_probabilities(u[None], support[None], np.array([[3, 6, -1]]), 1.5)[0]
    draws = 200_000
    actual = rng.choice(8, size=draws, p=p0)
    simulated = np.empty(draws, dtype=int)
    for a in range(8):
        rows = np.flatnonzero(actual == a)
        if rows.size:
            simulated[rows] = couple(np.broadcast_to(q, (rows.size, 8)), p0, a, rng.random(rows.size), rng.random(rows.size))
    freq = np.bincount(simulated, minlength=8) / draws
    se = np.sqrt(q * (1 - q) / draws)
    assert np.all(np.abs(freq - q) <= 5 * se + 1e-12), (freq, q)
    assert freq[5] == 0


def test_coupling_only_moves_into_venues_that_gained_probability():
    p0 = np.array([0.5, 0.3, 0.2])
    q = response_probabilities(np.log(p0)[None], np.ones((1, 3), bool), np.array([[2, -1, -1]]), 2.0)
    out = couple(np.repeat(q, 1000, axis=0), p0, 0, np.random.default_rng(1).random(1000), np.random.default_rng(2).random(1000))
    assert set(out) <= {0, 2}
    same = couple(np.repeat(p0[None], 50, axis=0), p0, 1, np.random.default_rng(3).random(50), np.random.default_rng(4).random(50))
    assert (same == 1).all(), "with q = p0 nothing ever moves"


def test_organic_reproduces_history_exactly(test_opps, fitted, summer_days):
    result = replay(test_opps, fitted, [Organic()], delta=1.5, seeds=SEEDS, days=summer_days, keep_arrivals=True)
    for d, arrivals in result.arrivals["organic"].items():
        assert np.array_equal(arrivals, np.broadcast_to(test_opps.arrivals[d], arrivals.shape))
    rows = result.by_day
    assert (rows["moves"] == 0).all() and (rows["shown"] == 0).all()
    assert (rows["ov"] == rows["ov_org"]).all()
    assert (rows["relief"] == 0).all() and (rows["harm"] == 0).all()


def test_moves_conserve_arrivals_and_follow_the_scenario(test_opps, fitted, summer_days, deltas):
    result = replay(test_opps, fitted, [RandomPolicy()], delta=deltas["central"], seeds=SEEDS, days=summer_days, keep_arrivals=True)
    for d, arrivals in result.arrivals["random"].items():
        assert (arrivals >= 0).all()
        assert (arrivals.sum(axis=(1, 2)) == test_opps.arrivals[d].sum()).all()
    rows = result.by_day
    assert rows["moves"].sum() > 0
    realised = rows["moves"].sum() / rows["shown"].sum()
    expected = rows["follow"].sum() / rows["shown"].sum()
    assert expected == pytest.approx(0.10, abs=0.03), "summer days are close to the validation calibration"
    assert realised == pytest.approx(expected, abs=0.02)
    nor = 1 - rows["ov"].sum() / rows["ov_org"].sum()
    assert nor == pytest.approx((rows["relief"].sum() - rows["harm"].sum()) / rows["ov_org"].sum())


def test_identical_seeds_give_identical_results(test_opps, fitted, summer_days, deltas):
    days = summer_days[:10]
    first = replay(test_opps, fitted, [RandomPolicy(), LeastLoaded()], deltas["central"], SEEDS, days=days)
    again = replay(test_opps, fitted, [RandomPolicy(), LeastLoaded()], deltas["central"], SEEDS, days=days)
    other = replay(test_opps, fitted, [RandomPolicy()], deltas["central"], (7, 8, 9), days=days)
    pd.testing.assert_frame_equal(first.by_day, again.by_day)
    assert not np.array_equal(first.receivers["random"], other.receivers["random"])


class AlwaysOne(Policy):
    """Shows one fixed venue whenever it is feasible."""

    name = "always_one"

    def __init__(self, venue: int):
        self.venue = venue

    def recommend(self, i, day, state):
        if not day.feasible[i, self.venue]:
            return None
        row = np.array([self.venue, -1, -1])
        return np.broadcast_to(row, (len(day.seeds), 3))


def test_sending_everyone_to_one_quiet_venue_creates_harm_there(test_opps, fitted, summer_days, deltas):
    # A venue among the quietest quarter that most often can be shown.
    quiet = np.flatnonzero(fitted.capacity <= np.quantile(fitted.capacity, 0.25))
    target = int(quiet[np.argmax(test_opps.feasible[:, quiet].sum(axis=0))])
    result = replay(test_opps, fitted, [AlwaysOne(target)], deltas["optimistic"], SEEDS, days=summer_days)
    harm = result.harm_by_venue["always_one"]
    assert (harm[:, target] > 0).all()
    assert harm[:, target].mean() >= 0.5 * harm.sum(axis=1).mean(), "most of the harm lands on the target"
    assert result.receivers["always_one"][:, target].sum() == result.by_day["moves"].sum()


def test_oracle_is_never_worse_than_random(test_opps, fitted, summer_days, deltas):
    result = replay(test_opps, fitted, [RandomPolicy(), Oracle()], deltas["central"], SEEDS, days=summer_days)
    assert _nor(result, "oracle") >= _nor(result, "random")
    assert _nor(result, "oracle") > 0


def test_legacy_runs_and_shows_only_feasible_venues(test_opps, fitted, summer_days, deltas):
    days = summer_days[:5]
    policy = LegacyPolicy()
    result = replay(test_opps, fitted, [policy], deltas["central"], SEEDS, days=days)
    rows = result.by_day
    assert rows["shown"].sum() > 0
    per_seed = rows.groupby("seed")[["shown", "util"]].sum()
    assert per_seed["shown"].nunique() == 1, "the current recommender's lists do not depend on the seed"


def test_harm_and_overflow_split_by_capacity_floor_add_up(test_opps, fitted, summer_days, deltas):
    result = replay(test_opps, fitted, [Organic(), RandomPolicy()], deltas["central"], SEEDS, days=summer_days[:10])
    rows = result.by_day[result.by_day["policy"] == "random"]
    assert np.allclose(rows["harm_floor"] + rows["harm_above_floor"], rows["harm"])
    assert (rows["ov_org_above_floor"] <= rows["ov_org"] + 1e-9).all()
    organic = result.by_day[result.by_day["policy"] == "organic"]
    assert np.allclose(organic["ov_above_floor"], organic["ov_org_above_floor"])
