import numpy as np
import pandas as pd
import pytest

from tourist_flow.eval.dwell import (
    DETOUR_FACTOR,
    DWELL_CLAMP_H,
    KERNEL_HOURS,
    MIN_PAIRS,
    WALK_KMH,
    estimate_dwell,
    nearby_residuals,
    survival_kernel,
)
from tourist_flow.geo import haversine_km

# Two venues 0.5 km apart (same latitude) and one 20 km away.
COORDS = {"A": (52.37, 4.90), "B": (52.37, 4.90 + 0.5 / 68.0), "Far": (52.55, 4.90)}
CATEGORIES = {"A": "museum", "B": "museum", "Far": "museum", "C": "tour"}
WALK_AB = DETOUR_FACTOR * haversine_km(*COORDS["A"], *COORDS["B"]) / WALK_KMH  # about 0.14 h


def _transitions(rows):
    return pd.DataFrame(rows, columns=["origin", "dest", "gap_h"])


def test_kernel_is_a_lognormal_survival_function():
    kernel = survival_kernel(np.array([0.5, 2.0]))
    assert kernel.shape == (2, KERNEL_HOURS)
    assert kernel[0, 0] == pytest.approx(0.5), "half of the visits with median 0.5 h last longer than 0.5 h"
    assert kernel[1, 1] == pytest.approx(0.5 * (1 + __import__("math").erf(np.log(2 / 1.5) / 0.5 / np.sqrt(2))))
    assert (np.diff(kernel, axis=1) <= 0).all(), "survival can only fall"
    assert kernel[1].sum() > kernel[0].sum(), "longer visits stay longer"


def test_walking_time_is_subtracted_and_far_destinations_ignored():
    residuals = nearby_residuals(_transitions([("A", "B", 1.0), ("A", "Far", 1.0)]), COORDS)
    assert list(residuals["venue"]) == ["A"]
    assert residuals["residual_h"].iloc[0] == pytest.approx(1.0 - WALK_AB)


def test_a_venue_with_enough_pairs_uses_its_own_low_quantile():
    gaps = np.linspace(0.5, 3.0, MIN_PAIRS)
    model = estimate_dwell(_transitions([("A", "B", g) for g in gaps]), ["A"], COORDS, CATEGORIES)
    residual = gaps - WALK_AB
    assert model.source == ("venue",)
    assert model.median_h[0] == pytest.approx(np.quantile(residual, 0.3), rel=0.01)


def test_few_pairs_are_shrunk_toward_the_category_and_none_use_it():
    rows = [("A", "B", 3.0)] * 50 + [("B", "A", 1.0)] * 400
    model = estimate_dwell(_transitions(rows), ["A", "B", "C"], COORDS, CATEGORIES)
    m_cat = model.median_h[1]  # B dominates the museum category; its own estimate is about 1 h
    assert model.source == ("shrunk", "venue", "category")
    assert m_cat < model.median_h[0] < 3.0
    walk = WALK_AB
    pooled = np.quantile([3.0 - walk] * 50 + [1.0 - walk] * 400, 0.3)
    expected = (50 * (3.0 - walk) + 200 * pooled) / 250
    assert model.median_h[0] == pytest.approx(expected, rel=0.01)
    assert model.median_h[2] == pytest.approx(np.quantile([3.0 - walk] * 50 + [1.0 - walk] * 400, 0.3), rel=0.01)


def test_estimates_are_clamped_before_the_multiplier():
    rows = [("A", "B", 0.06)] * 300
    plain = estimate_dwell(_transitions(rows), ["A"], COORDS, CATEGORIES)
    halved = estimate_dwell(_transitions(rows), ["A"], COORDS, CATEGORIES, multiplier=0.5)
    assert plain.median_h[0] == DWELL_CLAMP_H[0]
    assert halved.median_h[0] == pytest.approx(DWELL_CLAMP_H[0] * 0.5)


def test_no_nearby_pairs_is_an_error():
    with pytest.raises(ValueError, match="nearby"):
        estimate_dwell(_transitions([("A", "Far", 1.0)]), ["A"], COORDS, CATEGORIES)
