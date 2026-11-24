import numpy as np
import pandas as pd
import pytest

from tourist_flow.eval.choice import (
    SLOT_WEIGHTS,
    calibrate_delta,
    fit_choice,
    follow_rate,
    masked_softmax,
    prediction_scores,
    random_lists,
    response_probabilities,
    salience,
)
from tourist_flow.eval.opportunities import build_opportunities, causal_activity, venue_space

VENUES = ["Rijksmuseum", "Moco Museum", "Stedelijk Museum", "Zaans Museum"]
OPEN = {v: np.array([9 <= h < 17 for h in range(24)]) for v in VENUES}


def _visits(*rows):
    frame = pd.DataFrame(rows, columns=["CCID_UPPER", "LOCATIE", "DATUM"])
    frame["DATUM"] = pd.to_datetime(frame["DATUM"])
    frame["time_unknown"] = frame["DATUM"] == frame["DATUM"].dt.normalize()
    return frame


def test_fit_choice_counts_shares_and_hour_terms():
    visits = _visits(("a", "Rijksmuseum", "2023-01-01 10:00"), ("a", "Moco Museum", "2023-01-01 12:00"),
                     ("b", "Rijksmuseum", "2023-01-02 10:30"), ("c", "Moco Museum", "2023-01-02 00:00"))
    moves = pd.DataFrame({"origin": ["Rijksmuseum"], "dest": ["Moco Museum"]})
    model = fit_choice(visits, moves, VENUES, alpha=20)
    assert model.counts[0, 1] == 1 and model.counts.sum() == 1
    assert model.pop == pytest.approx(np.array([3, 3, 1, 1]) / 8), "add-one smoothed visit shares"
    assert model.beta[0, 10] == pytest.approx(2.0), "all of Rijksmuseum's timed scans at 10: clipped to +2"
    assert model.beta[0, 11] == -2.0
    assert (model.beta[2] == 0).all(), "a venue with no scans has no hour effect"
    u = model.utilities(np.array([0]), np.array([10]))
    expected = np.log((model.counts[0] + 20 * model.pop) / (1 + 20)) + model.beta[:, 10]
    assert u[0] == pytest.approx(expected)


def test_masked_softmax_ignores_venues_outside_the_mask():
    p = masked_softmax(np.array([[0.0, 0.0, 5.0], [1.0, 2.0, 3.0]]), np.array([[True, True, False], [False] * 3]))
    assert p[0] == pytest.approx([0.5, 0.5, 0.0])
    assert p[1].sum() == 0


def test_a_shown_list_raises_the_listed_venues_by_slot():
    lists = np.array([[2, 0, -1]])
    bonus = salience(lists, 4, delta=2.0)
    assert bonus[0].tolist() == [2.0 * SLOT_WEIGHTS[1], 0.0, 2.0 * SLOT_WEIGHTS[0], 0.0]
    u, support = np.zeros((1, 4)), np.ones((1, 4), bool)
    p0, q = masked_softmax(u, support), response_probabilities(u, support, lists, 2.0)
    assert q[0, 2] > q[0, 0] > q[0, 1] == q[0, 3]
    assert follow_rate(p0, q, lists)[0] == pytest.approx(q[0, 0] + q[0, 2] - 0.5)
    assert np.allclose(response_probabilities(u, support, np.full((1, 3), -1), 2.0), p0), "no list, no change"


def test_random_lists_draw_distinct_feasible_venues():
    feasible = np.array([[True, False, True, True, False], [False, True, False, False, False]])
    lists = random_lists(feasible, 3, np.random.default_rng(0))
    assert sorted(lists[0]) == [0, 2, 3]
    assert lists[1].tolist() == [1, -1, -1]


def test_calibration_hits_the_target_follow_rate():
    rng = np.random.default_rng(1)
    u = rng.normal(size=(400, 30))
    support = rng.random((400, 30)) < 0.8
    lists = random_lists(support, 3, rng)
    delta = calibrate_delta(0.10, u, support, lists)
    q = response_probabilities(u, support, lists, delta)
    assert follow_rate(masked_softmax(u, support), q, lists).mean() == pytest.approx(0.10, abs=1e-3)
    assert calibrate_delta(0.20, u, support, lists) > delta
    with pytest.raises(ValueError, match="cannot be reached"):
        calibrate_delta(1.01, u, support, lists)


def test_prediction_scores_break_ties_fairly():
    u = np.array([[3.0, 1.0, 1.0, 1.0]])
    support = np.ones((1, 4), bool)
    assert prediction_scores(u, support, np.array([0]))["top1"] == 1.0
    assert prediction_scores(u, support, np.array([1]))["top1"] == 0.0
    tie = prediction_scores(np.zeros((1, 4)), support, np.array([2]))
    assert tie["top1"] == pytest.approx(0.25) and tie["top5"] == 1.0
    assert tie["log_loss"] == pytest.approx(np.log(4))


def test_causal_activity_leaves_out_the_day_itself():
    first, active = causal_activity(_visits(("a", "Rijksmuseum", "2023-01-10 10:00")), ["Rijksmuseum"])
    assert first == pd.Timestamp("2023-01-10")
    assert not active[0, 0], "not active on the day of its own scan"
    assert active[1, 0] and active[30, 0]
    assert len(active) == 31, "day 31 lies past the table, which VenueSpace treats as inactive"


def _space(visits):
    return venue_space(visits, OPEN)


def test_opportunities_record_support_feasibility_and_forced_actuals():
    visits = _visits(
        # history so that every venue is active in July 2024
        *[(f"h{i}", v, f"2024-07-0{1 + i % 3} 11:00") for i, v in enumerate(VENUES * 3)],
        # the card to replay: Rijksmuseum -> Moco -> Rijksmuseum again -> Stedelijk at 18:00 (closed)
        ("x", "Rijksmuseum", "2024-07-10 10:00"),
        ("x", "Moco Museum", "2024-07-10 11:00"),
        ("x", "Rijksmuseum", "2024-07-10 12:00"),
        ("x", "Stedelijk Museum", "2024-07-10 18:00"),
    )
    space = _space(visits)
    opps = build_opportunities(visits, "test", space, max_km=2.0)
    x = [i for i in range(len(opps)) if opps.days[opps.day[i]] == pd.Timestamp("2024-07-10")]
    assert len(x) == 2, "the 12:00 -> 18:00 pair is a 6 h gap, so not a move"
    first, second = x
    i = space.index
    assert opps.actual[first] == i["Moco Museum"] and not opps.forced[first]
    assert not opps.support[first, i["Rijksmuseum"]], "never the origin"
    assert opps.feasible[first, i["Stedelijk Museum"]]
    assert not opps.feasible[first, i["Zaans Museum"]], "beyond the 2 km walking cap"
    assert opps.support[first, i["Zaans Museum"]], "the organic model has no distance cap"
    assert opps.actual[second] == i["Rijksmuseum"] and opps.forced[second], "a revisit had to be added"
    assert not opps.feasible[second, i["Rijksmuseum"]], "policies never show a venue already visited"
    assert opps.arrivals[opps.day[first]].sum() == 4, "every timed scan of the day, any card"
