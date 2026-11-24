import numpy as np
import pandas as pd
import pytest

from tourist_flow.eval.crowding import occupancy, overflow
from tourist_flow.eval.metrics import receiver_concentration, receivers_table, summarize
from tourist_flow.eval.replay import ReplayResult


def _value(records, policy, metric):
    return next(r for r in records if r["policy"] == policy and r["metric"] == metric)


def test_nor_on_a_hand_built_two_venue_day():
    # Venue 0 is crowded at 10:00 (30 arrivals against capacity 20); venue 1 is quiet (capacity 10).
    kernel = np.array([[1.0, 0.0], [1.0, 0.0]])
    cap = np.array([20.0, 10.0])
    open_mask = np.ones((2, 24), bool)
    before = np.zeros((2, 24))
    before[0, 10] = 30
    after = before.copy()
    after[0, 10], after[1, 10] = 18, 12  # 12 redirected: 10 of overflow relieved, 2 created
    ov_org = overflow(occupancy(before, kernel), cap, open_mask)
    ov_pol = overflow(occupancy(after, kernel), cap, open_mask)
    change = ov_pol - ov_org
    relief, harm = np.clip(-change, 0, None).sum(), np.clip(change, 0, None).sum()
    assert (ov_org.sum(), ov_pol.sum(), relief, harm) == (10, 2, 10, 2)
    assert 1 - ov_pol.sum() / ov_org.sum() == pytest.approx((relief - harm) / ov_org.sum()) == pytest.approx(0.8)


def _result(rows, receivers):
    by_day = pd.DataFrame(rows, columns=["policy", "seed", "date", "n_opp", "shown", "moves", "ov_org", "ov", "relief", "harm",
                                         "newly_over", "util", "follow", "extra_km",
                                         "ov_org_above_floor", "ov_above_floor", "harm_floor", "harm_above_floor"])
    return ReplayResult(by_day=by_day, receivers=receivers, extra_km={p: [np.array([0.5, 1.5])] for p in receivers})


def _rows(policy, ovs, ov_org=10.0):
    return [(policy, 0, pd.Timestamp("2024-01-01") + pd.Timedelta(days=d), 100, 50, 5, ov_org, ov, ov_org - ov, 0.0, 0, -1.0, 4.0, 2.0,
             ov_org / 2, ov / 2, 0.0, 0.0)
            for d, ov in enumerate(ovs)]


def test_summary_point_values_intervals_and_paired_differences():
    ovs = [8.0, 9.0, 7.0, 8.5, 9.5, 6.0]
    rows = _rows("random", ovs) + _rows("same_as_random", ovs) + _rows("oracle", [o - 2 for o in ovs])
    receivers = {p: np.array([[10.0, 5.0, 5.0, 0.0]]) for p in ("random", "same_as_random", "oracle")}
    records = summarize(_result(rows, receivers), "central", resamples=500)
    nor = _value(records, "random", "NOR")
    assert nor["value"] == pytest.approx(1 - sum(ovs) / 60)
    assert nor["ci_low"] <= nor["value"] <= nor["ci_high"]
    diff = _value(records, "same_as_random", "NOR_minus_random")
    assert diff["value"] == diff["ci_low"] == diff["ci_high"] == 0, "identical policies differ by exactly zero"
    assert _value(records, "oracle", "NOR_minus_random")["ci_low"] > 0
    assert _value(records, "oracle", "oracle_gap_closed")["value"] == pytest.approx(1.0)
    assert _value(records, "random", "overflow_removed_per_100_redirects")["value"] == pytest.approx(100 * (60 - sum(ovs)) / 30)
    assert _value(records, "random", "follow_rate")["value"] == pytest.approx(4 / 50)
    assert _value(records, "random", "NOR_above_floor")["value"] == pytest.approx(nor["value"])
    assert summarize(_result(rows, receivers), "central", resamples=500) == records, "the bootstrap is seeded"


def test_receiver_concentration():
    top3, effective = receiver_concentration(np.array([[1.0, 1.0, 1.0, 1.0], [4.0, 0.0, 0.0, 0.0]]))
    assert top3 == pytest.approx((0.75 + 1.0) / 2)
    assert effective == pytest.approx((4 + 1) / 2)


def test_receivers_table_lists_shares():
    result = ReplayResult(by_day=pd.DataFrame(), receivers={"random": np.array([[3.0, 1.0, 0.0], [1.0, 3.0, 0.0]])})
    frame = receivers_table(result, ["A", "B", "C"], "central")
    assert list(frame["venue"]) == ["A", "B"]
    assert frame["share"].sum() == pytest.approx(1.0)
