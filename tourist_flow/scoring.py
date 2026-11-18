"""Score definitions used by the recommender.

Every function here is pure and works on small per-venue tables or NumPy arrays; nothing
touches the visits frame. ``tourist_flow.data.build_city_data`` uses the ``*_table`` /
``build_*`` functions once to precompute lookups, and ``tourist_flow.recommend`` combines the
per-call pieces (:func:`hybrid_relevance`, :func:`mmr_rerank`).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

HOURS_PER_DAY = 24


def build_similarity(transition_prob: pd.DataFrame) -> pd.DataFrame:
    """Cosine similarity between venues' outgoing transition-probability vectors.

    Two venues are similar when visitors leaving them go on to the same places. Only venues
    with at least one outgoing transition appear in the result.
    """
    mat = transition_prob.pivot(index="LOCATIE", columns="Next_Location", values="prob").fillna(0)
    rows = mat.to_numpy(dtype=float)
    norms = np.sqrt(np.einsum("ij,ij->i", rows, rows))
    norms[norms == 0.0] = 1.0
    unit = rows / norms[:, np.newaxis]
    return pd.DataFrame(unit @ unit.T, index=mat.index, columns=mat.index)


def novelty_scores(popularity: pd.DataFrame) -> pd.Series:
    """Inverse popularity as a percentile: 0 = most visited venue, close to 1 = least visited.

    ``popularity`` has columns ``LOCATIE`` and ``pop_norm``; the result is indexed by venue.
    """
    novelty = 1 - popularity["pop_norm"].rank(pct=True)
    return pd.Series(novelty.to_numpy(), index=popularity["LOCATIE"].to_numpy(), name="novelty")


def time_score_table(time_profile: pd.DataFrame, locations: Sequence[str], open_by_hour: np.ndarray) -> np.ndarray:
    """``(n_venues, 24)`` table of quietness: ``1 - traffic / venue's busiest-hour traffic``.

    An open hour without any recorded visit is fully quiet (1). Closed hours score 0, but being
    closed is decided by ``open_by_hour`` and enforced as a filter in ``recommend``, not here.
    """
    position = {loc: i for i, loc in enumerate(locations)}
    table = np.ones((len(locations), HOURS_PER_DAY), dtype=float)
    rows = time_profile["LOCATIE"].map(position).to_numpy()
    hours = time_profile["HOUR"].to_numpy()
    table[rows, hours] = 1.0 - time_profile["traffic_norm"].to_numpy()
    table[~open_by_hour] = 0.0
    return table


def hybrid_relevance(direct_prob: np.ndarray, similarity: np.ndarray, alpha: float = 0.6) -> np.ndarray:
    """Blend direct transition probabilities with similarity-based relevance.

    ``direct_prob[j]`` is P(next = j | current venue) and ``similarity[j]`` the cosine similarity
    of venue ``j`` to the current venue. Each component is scaled by its maximum over *all*
    venues (including the current one) and combined as
    ``alpha * direct + (1 - alpha) * similarity``. The similarity part keeps relevance from
    collapsing to zero for venues that are rarely visited directly after the current one.
    """
    max_direct = direct_prob.max() if direct_prob.size else 0.0
    direct_norm = direct_prob / max_direct if max_direct > 0 else np.zeros_like(direct_prob)
    max_sim = similarity.max() if similarity.size else 0.0
    sim_norm = similarity / max_sim if max_sim > 0 else np.zeros_like(similarity)
    return alpha * direct_norm + (1 - alpha) * sim_norm


def mmr_rerank(scores: np.ndarray, similarity: np.ndarray, k: int = 5, lambda_div: float = 0.7) -> np.ndarray:
    """Maximal Marginal Relevance selection.

    ``scores`` must already be sorted in descending order (position 0 is always picked first);
    ``similarity`` is the matching ``(m, m)`` matrix. Each further pick maximises
    ``lambda_div * score - (1 - lambda_div) * max similarity to the items picked so far``;
    ties go to the earlier position. Returns the selected positions in pick order (at most ``k``).
    """
    scores = np.asarray(scores, dtype=float)
    n_pick = min(int(k), scores.size)
    if n_pick <= 0:
        return np.empty(0, dtype=int)

    selected = [0]
    remaining = np.ones(scores.size, dtype=bool)
    remaining[0] = False
    max_sim = np.array(similarity[:, 0], dtype=float)

    while len(selected) < n_pick:
        open_positions = np.flatnonzero(remaining)
        mmr = lambda_div * scores[open_positions] - (1 - lambda_div) * max_sim[open_positions]
        mmr[np.isnan(mmr)] = -np.inf
        best = int(open_positions[np.argmax(mmr)])
        selected.append(best)
        remaining[best] = False
        np.maximum(max_sim, similarity[:, best], out=max_sim)

    return np.array(selected, dtype=int)
