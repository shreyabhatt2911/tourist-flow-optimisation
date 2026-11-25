"""The capacity-priced allocation (Phase 4): sampling, prices, projection, guard and the replay policy."""

import dataclasses

import numpy as np
import pytest

from tourist_flow.allocate import (
    ComplianceEstimate,
    DayProjection,
    PriceParams,
    gumbel_noise,
    gumbel_top_k,
    nowcast_ratio,
    sampling_probabilities,
    scores,
    slot_shares,
    visit_price,
)
from tourist_flow.eval.choice import calibrate_delta, masked_softmax, random_lists
from tourist_flow.eval.crowding import occupancy
from tourist_flow.eval.opportunities import build_opportunities
from tourist_flow.eval.policies import Organic, Priced, make_policy
from tourist_flow.eval.replay import DayState, day_context, replay

SEEDS = (0, 1, 2)


@pytest.fixture(scope="module")
def test_opps(eval_visits, fitted):
    return build_opportunities(eval_visits, "test", fitted.space, max_km=2.0)


@pytest.fixture(scope="module")
def summer_days(test_opps):
    return [d for d, day in enumerate(test_opps.days) if day.month in (7, 8) and test_opps.arrivals[d].any()][:40]


def test_with_no_price_the_first_slot_is_drawn_from_organic_choice():
    rng = np.random.default_rng(0)
    u = rng.normal(size=12)
    feasible = np.ones(12, bool)
    feasible[[2, 7]] = False
    score = scores(u, np.zeros(12), feasible, dataclasses.replace(PriceParams(), lam=0.0, eps=1.0))
    draws = 100_000
    lists = gumbel_top_k(np.broadcast_to(score, (draws, 12)), 3, gumbel_noise(rng, (draws, 12)))
    freq = np.bincount(lists[:, 0], minlength=12) / draws
    p0 = masked_softmax(u, feasible)
    assert np.all(np.abs(freq - p0) <= 5 * np.sqrt(p0 * (1 - p0) / draws) + 1e-12)
    assert np.allclose(sampling_probabilities(score), p0)
    assert len(set(lists[0])) == 3 and not np.isin(lists, [2, 7]).any()


def test_sampling_probabilities_sum_to_one_and_vanish_outside_the_mask():
    score = np.array([[0.5, -np.inf, 2.0, 1.0], [-np.inf] * 4])
    p = sampling_probabilities(score)
    assert p[0].sum() == pytest.approx(1.0) and p[0, 1] == 0
    assert (p[1] == 0).all()
    assert (gumbel_top_k(score, 3, np.zeros_like(score))[1] == -1).all()
    assert list(gumbel_top_k(score, 3, np.zeros_like(score))[0]) == [2, 3, 0]


def test_price_starts_at_theta_and_covers_the_hours_of_the_visit():
    cap = np.array([10.0, 10.0])
    kernel = np.array([[1.0, 0.5], [1.0, 0.0]])
    load = np.zeros((2, 24))
    load[0, 11] = 20.0  # twice capacity in the hour after arrival
    load[1, 10] = 8.0  # below theta * C
    price = visit_price(load, cap, np.ones((2, 24), bool), kernel, 10, lam=2.0, theta=0.9)
    assert price[0] == pytest.approx(0.5 * 2.0 * (2.0 - 0.9))
    assert price[1] == 0.0


def test_slot_shares_follow_the_geometric_assumption():
    assert slot_shares(3) == pytest.approx(np.array([1, 0.6, 0.36]) / 1.96)
    assert slot_shares(1) == pytest.approx([1.0])


def _projection(n=3, copies=2, **kw):
    kernel = np.tile([1.0, 0.5, 0.1], (n, 1))
    forecast = np.zeros((n, 24))
    forecast[:, 9:18] = 2.0
    return DayProjection.start(forecast, kernel, np.full(n, 10.0), np.ones((n, 24), bool),
                               dataclasses.replace(PriceParams(), **kw), copies=copies)


def test_commit_moves_expected_load_without_creating_any():
    proj = _projection()
    before = proj.lhat.copy()
    proj.commit(np.array([[0, 1, -1], [2, -1, -1]]), np.array([0.2, 0.3, 0.5]), hour=12)
    assert np.allclose(proj.induced.sum(axis=(1, 2)), 0.0), "redirected arrivals are moved, not added"
    assert proj.lhat[1, 2, 12] - before[1, 2, 12] == pytest.approx(0.2 * (1 - 0.5))
    assert (proj.planned >= 0).all()


def test_observed_hours_replace_the_forecast_and_drop_expected_induced_load():
    proj = _projection(nowcast=False)
    proj.commit(np.array([[0, -1, -1]] * 2), np.array([0.0, 1.0, 0.0]), hour=10)
    actual = np.zeros((2, 3, 24))
    actual[:, 1, 9] = 7.0
    proj.observe_hours(24, actual)
    assert np.allclose(proj.lhat, occupancy(actual, proj.kernel))


def test_nowcast_scales_the_rest_of_a_busy_day():
    forecast = np.full((2, 4), 5.0)
    busy = np.full((1, 2, 4), 10.0)
    ratio = nowcast_ratio(busy, forecast, day_forecast=200.0)
    assert (ratio > 1.5).all() and (ratio <= 2.0).all()
    assert np.allclose(nowcast_ratio(np.zeros((1, 2, 0)), np.zeros((2, 0)), 200.0), 1.0), "nothing seen yet: the forecast"


def test_compliance_estimate_is_at_least_the_prior_and_follows_the_data():
    est = ComplianceEstimate.start(0.2, copies=2)
    prior = est.planning_value()
    assert (prior > 0.2).all() and prior == pytest.approx([0.224, 0.224], abs=1e-3), "the prior's 80th percentile"
    est.add(np.array([1000.0, 1000.0]), np.array([500.0, 50.0]))
    value = est.planning_value()
    assert 0.40 < value[0] < 0.50
    assert value[1] == pytest.approx(0.2), "lower observed compliance does not lower the plan below the prior"


def test_guard_stops_planned_redirects_at_kappa_of_headroom():
    proj = _projection(copies=1, kappa=0.5, a=0.2)
    p0 = np.array([0.0, 0.0, 1.0])
    for _ in range(500):
        ok = proj.allowed(12, 3)[0]
        if not ok[0]:
            break
        proj.commit(np.array([[0, -1, -1]]), p0, hour=12)
    headroom = 0.9 * 10.0 - proj.forecast_load[0]
    assert not proj.allowed(12, 3)[0, 0]
    assert (proj.planned[0, 0] <= 0.5 * headroom + 1e-9).all()


def _run_day(fitted, opps, d, policy):
    day = day_context(opps, d, fitted, SEEDS, 3, fitted.choice.log_relevance())
    load = occupancy(day.arrivals, fitted.dwell.kernel)
    state = DayState(arrivals=np.broadcast_to(day.arrivals, (3,) + day.arrivals.shape).copy(),
                     load=np.broadcast_to(load, (3,) + load.shape).copy())
    policy.start_day(day, state)
    lists = [policy.recommend(i, day, state) for i in range(day.m)]
    return day, policy, lists


def test_with_the_guard_no_quiet_venue_hour_is_planned_above_threshold(fitted, test_opps, summer_days):
    params = PriceParams()
    for d in summer_days[:5]:
        _, policy, _ = _run_day(fitted, test_opps, d, Priced(params))
        proj = policy.projection
        threshold = params.theta * fitted.capacity[:, None]
        quiet = (proj.forecast_load < threshold) & fitted.space.open_by_hour
        planned_total = proj.forecast_load[None] + proj.planned
        assert (planned_total[:, quiet] <= threshold.repeat(24, 1)[quiet][None] + 1e-6).all()


def test_priced_uses_only_the_past(fitted, test_opps, summer_days):
    d = summer_days[3]
    day, _, lists = _run_day(fitted, test_opps, d, Priced())
    i = day.m // 2
    now = int(day.now_hour[i])
    changed = dataclasses.replace(day, arrivals=day.arrivals.copy())
    changed.arrivals[:, now:] += 50  # a very different future
    load = occupancy(changed.arrivals, fitted.dwell.kernel)
    state = DayState(arrivals=np.broadcast_to(changed.arrivals, (3,) + changed.arrivals.shape).copy(),
                     load=np.broadcast_to(load, (3,) + load.shape).copy())
    policy = Priced()
    policy.start_day(changed, state)
    for j in range(i + 1):
        out = policy.recommend(j, changed, state)
    assert np.array_equal(out, lists[i])


def test_priced_is_registered_and_reproducible(fitted, test_opps, summer_days, eval_visits):
    assert isinstance(make_policy("priced"), Priced)
    days = summer_days[:5]
    a = replay(test_opps, fitted, [Organic(), make_policy("priced")], 1.5, SEEDS, days=days)
    b = replay(test_opps, fitted, [Organic(), make_policy("priced")], 1.5, SEEDS, days=days)
    assert a.by_day.equals(b.by_day)
    rows = a.by_day[a.by_day["policy"] == "priced"]
    assert rows["shown"].sum() > 0 and rows["moves"].sum() > 0


def test_nor_does_not_fall_as_the_follow_rate_rises_when_the_projection_is_right(eval_visits, fitted, test_opps, summer_days):
    """The mechanism property of the research note (section 1.5): prices see the load the plan creates.

    It is tested with an exact forecast, because on the synthetic sample crowding is close to
    unpredictable noise; the property on the real data is a result, reported in Phase 4.4. Tolerance:
    one percentage point, for 3 seeds and 40 days. The parameters are fixed here (the plan's starting
    values with ``lam = 8``) so the test does not move with the tuned defaults.
    """

    class ExactForecast(Priced):
        def start_day(self, day, state):
            exact = np.broadcast_to(day.arrivals.astype(float), (7, 12) + day.arrivals.shape)
            super().start_day(dataclasses.replace(day, fitted=dataclasses.replace(day.fitted, forecast_arrivals=exact)), state)

    validation = build_opportunities(eval_visits, "validation", fitted.space, max_km=2.0)
    rows = np.flatnonzero(validation.feasible.any(axis=1))[:5000]
    u = fitted.choice.utilities(validation.origin[rows], validation.hour[rows])
    lists = random_lists(validation.feasible[rows], 3, np.random.default_rng(0))
    nors = []
    for rate in (0.05, 0.10, 0.20, 0.50):
        delta = calibrate_delta(rate, u, validation.support[rows], lists)
        result = replay(test_opps, fitted, [Organic(), ExactForecast(PriceParams(lam=8.0, eps=1.0, theta=0.9, nowcast=False))], delta, SEEDS,
                        days=summer_days)
        rows_p = result.by_day[result.by_day["policy"] == "priced"]
        nors.append(1 - rows_p["ov"].sum() / rows_p["ov_org"].sum())
    assert all(b >= a - 0.01 for a, b in zip(nors, nors[1:])), nors
    assert nors[-1] > nors[0]


def test_only_venues_cheaper_than_the_organic_choice_are_offered():
    from tourist_flow.allocate import cheaper_than_organic

    price = np.array([[0.0, 2.0, 1.0, 5.0]])
    p0 = np.array([0.1, 0.2, 0.3, 0.4])  # expected organic price 2.7
    assert list(cheaper_than_organic(price, p0)[0]) == [True, True, True, False]
    assert cheaper_than_organic(np.zeros((1, 4)), p0).all(), "no prices: everything may be offered"
