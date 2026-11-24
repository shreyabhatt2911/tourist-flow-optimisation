"""Hand-built two-venue examples for occupancy, capacity and overflow."""

import numpy as np
import pandas as pd
import pytest

from tourist_flow.eval.crowding import arrivals_by_day, capacity, occupancy, overflow

# Venue 0 empties fast (half the arrivals still there in the next hour); venue 1 keeps everyone 2 h.
KERNEL = np.array([[1.0, 0.5, 0.0], [1.0, 1.0, 0.0]])
OPEN = np.zeros((2, 24), dtype=bool)
OPEN[:, 9:17] = True


def test_arrivals_are_counted_per_day_venue_and_hour():
    visits = pd.DataFrame(
        {
            "LOCATIE": ["A", "A", "B", "A", "B", "Elsewhere"],
            "DATUM": pd.to_datetime(
                ["2024-05-01 10:05", "2024-05-01 10:55", "2024-05-02 14:00", "2024-05-01 00:00", "2024-05-09 10:00", "2024-05-01 10:00"]
            ),
            "time_unknown": [False, False, False, True, False, False],
        }
    )
    days = pd.date_range("2024-05-01", "2024-05-02")
    arrivals = arrivals_by_day(visits, ["A", "B"], days)
    assert arrivals.shape == (2, 2, 24)
    assert arrivals[0, 0, 10] == 2
    assert arrivals[1, 1, 14] == 1
    assert arrivals.sum() == 3, "unknown times, other days and unknown venues are left out"


def test_occupancy_convolves_arrivals_with_the_kernel():
    arrivals = np.zeros((2, 24))
    arrivals[0, 10] = 10
    arrivals[1, 10] = 10
    arrivals[1, 11] = 4
    load = occupancy(arrivals, KERNEL)
    assert load[0, 10:13].tolist() == [10, 5, 0]
    assert load[1, 10:13].tolist() == [10, 14, 4]
    assert load[:, :10].sum() == 0


def test_occupancy_does_not_spill_past_midnight():
    arrivals = np.zeros((1, 2, 24))
    arrivals[0, 1, 23] = 3
    load = occupancy(arrivals, KERNEL)
    assert load.shape == (1, 2, 24)
    assert load[0, 1, 23] == 3


def test_capacity_is_a_quantile_over_open_hours_of_active_days_with_a_floor():
    load = np.zeros((3, 2, 24))
    load[:, 0, 9:17] = np.arange(8) * 10  # 0, 10, ..., 70 in each open hour, every day
    load[:, 0, 20] = 1000  # closed hour: ignored
    load[2, 1, 9:17] = 500  # venue 1 is busy only on a day it was not active
    active = np.array([[True, True], [True, True], [True, False]])
    cap = capacity(load, OPEN, active, quantile=0.5)
    assert cap[0] == pytest.approx(35.0)
    assert cap[1] == 10.0, "the 10 card-holder floor applies"


def test_overflow_counts_only_the_excess_in_open_hours():
    load = np.zeros((2, 24))
    load[0, 10], load[0, 20], load[1, 12] = 50, 50, 8
    cell = overflow(load, np.array([30.0, 10.0]), OPEN)
    assert cell[0, 10] == 20
    assert cell[0, 20] == 0, "closed hours never overflow"
    assert cell[1].sum() == 0
