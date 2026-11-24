"""Where a card goes next: organic choice, and the response to a shown list.

Organic utility of going from ``o`` to ``j`` with arrival in hour ``h``::

    u[o, j, h] = log((n[o, j] + alpha * pop[j]) / (n[o] + alpha)) + beta[j, h]

with train transition counts ``n``, train visit shares ``pop`` and an hour-of-day term
``beta[j, h] = log(share of j's scans in hour h / mean share)`` clipped to +-2. The organic
probabilities ``p0`` are the softmax of ``u`` over the opportunity's support.

A shown list adds a salience bonus ``delta * slot_weight[r]`` to the listed venues. ``delta`` is set
so that a random list changes the next venue in a chosen share of cases (the *follow rate*). The
follow rates are assumptions: the data contain no recommendations, so nothing in them identifies
how often a tourist would follow one.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .crowding import HOURS

BETA_CLIP = 2.0
DEFAULT_ALPHA = 20.0
ALPHA_GRID = (5.0, 20.0, 50.0, 100.0)
SLOT_WEIGHTS = np.array([1.0, 0.6, 0.36])
SCENARIOS = {"pessimistic": 0.05, "central": 0.10, "optimistic": 0.20}
LOG_LOSS_FLOOR = 1e-6  # only reached by the unsmoothed Markov baseline


@dataclass(frozen=True)
class ChoiceModel:
    counts: np.ndarray
    """``(n, n)`` train transition counts, origin x destination."""
    pop: np.ndarray
    """``(n,)`` share of train visits (add-one smoothed, so a venue missing from train is not impossible)."""
    beta: np.ndarray
    """``(n, 24)`` hour-of-day term."""
    alpha: float = DEFAULT_ALPHA

    def with_alpha(self, alpha: float) -> ChoiceModel:
        return ChoiceModel(self.counts, self.pop, self.beta, float(alpha))

    def log_relevance(self) -> np.ndarray:
        row = self.counts.sum(axis=1, keepdims=True)
        return np.log((self.counts + self.alpha * self.pop[None, :]) / (row + self.alpha))

    def utilities(self, origin: np.ndarray, hour: np.ndarray, relevance: np.ndarray | None = None) -> np.ndarray:
        """``(m, n)`` organic utilities for opportunities at ``origin`` arriving in ``hour``."""
        relevance = self.log_relevance() if relevance is None else relevance
        return relevance[origin] + self.beta[:, hour].T


def fit_choice(
    train_visits: pd.DataFrame, train_transitions: pd.DataFrame, venues: Sequence[str], alpha: float = DEFAULT_ALPHA
) -> ChoiceModel:
    """Fit counts, popularity and the hour term on the training period."""
    index = {v: i for i, v in enumerate(venues)}
    n = len(venues)
    counts = np.zeros((n, n))
    moves = train_transitions[train_transitions["origin"].isin(index) & train_transitions["dest"].isin(index)]
    np.add.at(counts, (moves["origin"].map(index).to_numpy(), moves["dest"].map(index).to_numpy()), 1)

    visits_per_venue = train_visits["LOCATIE"].map(index).dropna().astype(int).value_counts().reindex(range(n), fill_value=0)
    pop = (visits_per_venue.to_numpy() + 1.0) / (visits_per_venue.sum() + n)

    timed = train_visits[~train_visits["time_unknown"]] if "time_unknown" in train_visits.columns else train_visits
    by_hour = np.zeros((n, HOURS))
    venue = timed["LOCATIE"].map(index)
    ok = venue.notna().to_numpy()
    np.add.at(by_hour, (venue[ok].astype(int).to_numpy(), timed["DATUM"].dt.hour.to_numpy()[ok]), 1)
    totals = by_hour.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        beta = np.log(by_hour / totals * HOURS)
    beta = np.clip(np.nan_to_num(beta, nan=0.0, neginf=-BETA_CLIP), -BETA_CLIP, BETA_CLIP)
    beta[totals[:, 0] == 0] = 0.0
    return ChoiceModel(counts, pop, beta, float(alpha))


def masked_softmax(u: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Softmax over the last axis restricted to ``mask`` (rows with an empty mask give zeros)."""
    z = np.where(mask, u, -np.inf)
    top = z.max(axis=-1, keepdims=True)
    top = np.where(np.isfinite(top), top, 0.0)
    e = np.where(mask, np.exp(z - top), 0.0)
    total = e.sum(axis=-1, keepdims=True)
    return np.divide(e, total, out=np.zeros_like(e), where=total > 0)


def salience(lists: np.ndarray, n: int, delta: float) -> np.ndarray:
    """``(..., n)`` bonus ``delta * slot_weight[r]`` for venues in ``lists`` (``(..., k)``, -1 = empty slot)."""
    bonus = np.zeros(lists.shape[:-1] + (n,))
    for r in range(lists.shape[-1]):
        slot = lists[..., r]
        rows = np.nonzero(slot >= 0)
        bonus[rows + (slot[rows],)] += delta * SLOT_WEIGHTS[r]
    return bonus


def response_probabilities(u: np.ndarray, support: np.ndarray, lists: np.ndarray, delta: float) -> np.ndarray:
    """``q``: next-venue probabilities when ``lists`` are shown (``p0`` for empty lists)."""
    return masked_softmax(u + salience(lists, u.shape[-1], delta), support)


def follow_rate(p0: np.ndarray, q: np.ndarray, lists: np.ndarray) -> np.ndarray:
    """Per opportunity: P(next venue is on the list | shown) - P(it would have been anyway)."""
    on_list = salience(lists, p0.shape[-1], 1.0) > 0
    return ((q - p0) * on_list).sum(axis=-1)


def random_lists(feasible: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """``(m, k)`` uniformly random distinct feasible venues per row, -1 where fewer than ``k`` exist."""
    keys = np.where(feasible, rng.random(feasible.shape), -1.0)
    order = np.argsort(-keys, axis=1, kind="stable")[:, :k]
    picked = np.take_along_axis(keys, order, axis=1) >= 0
    return np.where(picked, order, -1)


def calibrate_delta(
    target: float, u: np.ndarray, support: np.ndarray, lists: np.ndarray, tol: float = 1e-4, hi: float = 50.0
) -> float:
    """Bisection for the ``delta`` whose mean follow rate of ``lists`` equals ``target``."""
    p0 = masked_softmax(u, support)

    def mean_follow(delta: float) -> float:
        return float(follow_rate(p0, response_probabilities(u, support, lists, delta), lists).mean())

    if mean_follow(hi) < target:
        raise ValueError(f"a follow rate of {target:.0%} cannot be reached (at most {mean_follow(hi):.1%})")
    lo = 0.0
    while hi - lo > tol:
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if mean_follow(mid) < target else (lo, mid)
    return (lo + hi) / 2


def prediction_scores(u: np.ndarray, support: np.ndarray, actual: np.ndarray) -> dict[str, float]:
    """Top-1 and top-5 hit rates (ties broken at random, in expectation) and log-loss of the actual venue."""
    rows = np.arange(len(actual))
    p = masked_softmax(u, support)
    ua = u[rows, actual][:, None]
    above = ((u > ua) & support).sum(axis=1)
    tied = ((u == ua) & support).sum(axis=1)  # includes the actual venue
    hit = {k: np.clip((k - above) / tied, 0.0, 1.0) for k in (1, 5)}
    log_loss = -np.log(np.maximum(p[rows, actual], LOG_LOSS_FLOOR))
    return {"top1": float(hit[1].mean()), "top5": float(hit[5].mean()), "log_loss": float(log_loss.mean())}


def evaluate_choice(model: ChoiceModel, origin, hour, support, actual, chunk: int = 50_000) -> dict[str, dict[str, float]]:
    """Scores of the model and of two baselines (popularity only, unsmoothed Markov) on the same rows."""
    relevance = model.log_relevance()
    with np.errstate(divide="ignore"):
        markov = np.log(model.counts / np.maximum(model.counts.sum(axis=1, keepdims=True), 1))
    markov = np.where(np.isfinite(markov), markov, np.log(LOG_LOSS_FLOOR) * 10)
    log_pop = np.log(model.pop)
    totals: dict[str, dict[str, float]] = {}
    m = len(actual)
    for start in range(0, m, chunk):
        rows = slice(start, min(start + chunk, m))
        weight = (rows.stop - rows.start) / m
        candidates = {
            "model": model.utilities(origin[rows], hour[rows], relevance),
            "popularity": np.broadcast_to(log_pop, (rows.stop - rows.start, len(log_pop))),
            "markov": markov[origin[rows]],
        }
        for name, u in candidates.items():
            scores = prediction_scores(u, support[rows], actual[rows])
            for key, value in scores.items():
                totals.setdefault(name, {}).setdefault(key, 0.0)
                totals[name][key] += value * weight
    return totals
