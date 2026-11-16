import numpy as np
import pytest

from tourist_flow.geo import haversine_km
from tourist_flow.scoring import hybrid_relevance, mmr_rerank


def test_haversine_known_distance():
    # Rijksmuseum to Amsterdam Centraal is about 2.2 km as the crow flies
    assert haversine_km(52.3600, 4.8852, 52.3791, 4.9003) == pytest.approx(2.36, abs=0.15)
    assert haversine_km(52.36, 4.88, 52.36, 4.88) == 0


def test_haversine_is_symmetric_and_vectorised():
    lats = np.array([52.37, 52.47])
    lons = np.array([4.90, 4.82])
    out = haversine_km(52.36, 4.88, lats, lons)
    back = haversine_km(lats, lons, 52.36, 4.88)
    assert out.shape == (2,)
    assert np.allclose(out, back)
    assert out[1] > out[0]


def test_hybrid_relevance_blends_and_scales():
    direct = np.array([0.0, 0.5, 0.25])
    sim = np.array([1.0, 0.0, 0.5])
    assert np.allclose(hybrid_relevance(direct, sim, alpha=0.6), [0.4, 0.6, 0.5])
    assert np.allclose(hybrid_relevance(np.zeros(3), np.zeros(3)), 0.0)


def test_mmr_picks_the_best_first_and_then_diversifies():
    scores = np.array([1.0, 0.99, 0.5])
    # item 1 is a near-duplicate of item 0; item 2 is unrelated
    sim = np.array([[1.0, 0.95, 0.0], [0.95, 1.0, 0.0], [0.0, 0.0, 1.0]])
    assert list(mmr_rerank(scores, sim, k=2, lambda_div=0.5)) == [0, 2]
    assert list(mmr_rerank(scores, sim, k=2, lambda_div=1.0)) == [0, 1], "lambda 1 ignores similarity"


def test_mmr_handles_edge_sizes():
    sim = np.eye(3)
    scores = np.array([3.0, 2.0, 1.0])
    assert len(mmr_rerank(scores, sim, k=0)) == 0
    assert list(mmr_rerank(scores, sim, k=10)) == [0, 1, 2]
    assert len(mmr_rerank(np.array([]), np.empty((0, 0)), k=5)) == 0
