"""Replay a period under a policy, one day at a time, all seeds at once.

For each opportunity, in time order within the day:

1. The policy returns a list of up to ``k`` venues per seed (or nothing).
2. The simulated next venue is drawn from ``q``, the response to that list, coupled to history so that
   showing nothing reproduces the data exactly: keep the actual venue with probability
   ``min(1, q[actual] / p0[actual])``, otherwise draw from the positive part of ``q - p0``. If the
   actual venue follows ``p0``, the simulated venue follows ``q`` (see :func:`couple`).
3. If the venue changes, one arrival moves from the actual venue to the new one at the same hour, and
   the policy is told, so load-aware policies see it.

Only the next visit moves; the rest of the card's day is unchanged. Occupancy is recomputed from the
moved arrivals at the end of the day.

Random numbers: the response draws for (seed, day) are the same for every policy (common random
numbers, so comparisons between policies are paired). Each policy has its own stream for its choices.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .choice import follow_rate, masked_softmax, response_probabilities
from .crowding import HOURS, occupancy, overflow
from .fit import Fitted
from .opportunities import Opportunities

RESPONSE_STREAM = 1
POLICY_STREAM = 2


def couple(q: np.ndarray, p0: np.ndarray, actual: int, u_keep: np.ndarray, u_draw: np.ndarray) -> np.ndarray:
    """Simulated next venue per row of ``q`` (``(S, n)``), given the actual venue and two uniforms per row."""
    keep = np.minimum(1.0, q[:, actual] / p0[actual])
    excess = np.clip(q - p0[None, :], 0.0, None)
    total = excess.sum(axis=1)
    cdf = np.cumsum(excess, axis=1)
    drawn = np.minimum((cdf < (u_draw * total)[:, None]).sum(axis=1), q.shape[1] - 1)
    return np.where((u_keep < keep) | (total <= 0), actual, drawn)


@dataclass
class DayContext:
    """What every policy may look at for one day (shared by all policies and seeds)."""

    d: int
    date: pd.Timestamp
    origin: np.ndarray
    actual: np.ndarray
    hour: np.ndarray
    now_hour: np.ndarray
    """Hour of the origin scan: every arrival in an earlier hour has already happened."""
    u: np.ndarray
    p0: np.ndarray
    support: np.ndarray
    feasible: np.ndarray
    arrivals: np.ndarray
    fitted: Fitted
    seeds: tuple[int, ...]
    k: int

    @property
    def m(self) -> int:
        return len(self.origin)


@dataclass
class DayState:
    """The simulated day so far, per seed."""

    arrivals: np.ndarray
    """``(S, n, 24)`` arrivals after the moves so far (the future still as in history)."""
    load: np.ndarray
    """``(S, n, 24)`` occupancy implied by :attr:`arrivals`, updated with every move."""


def apply_move(load: np.ndarray, seeds: np.ndarray, src: np.ndarray, dst: np.ndarray, hour: int, kernel: np.ndarray) -> None:
    """Move one arrival per seed in ``seeds`` from ``src`` to ``dst`` at ``hour`` in an occupancy array."""
    width = min(kernel.shape[1], HOURS - hour)
    hours = np.arange(hour, hour + width)
    load[seeds[:, None], src[:, None], hours[None, :]] -= kernel[src, :width]
    load[seeds[:, None], dst[:, None], hours[None, :]] += kernel[dst, :width]


class Policy:
    """A recommendation policy. ``recommend`` returns ``(S, k)`` venue indices (-1 = empty slot) or ``None``."""

    name = "policy"

    def start_day(self, day: DayContext, state: DayState) -> None:  # noqa: B027 - optional hook
        pass

    def recommend(self, i: int, day: DayContext, state: DayState) -> np.ndarray | None:
        raise NotImplementedError

    def observe(self, i: int, new: np.ndarray, day: DayContext, state: DayState) -> None:  # noqa: B027
        pass


@dataclass
class DayResult:
    stats: dict[str, np.ndarray]
    """Per seed: ``n_opp, shown, moves, ov_org, ov, relief, harm, newly_over, util, follow, extra_km``, and the
    overflow and harm split into venues at the capacity floor and above it."""
    receivers: np.ndarray
    """``(S, n)`` accepted redirects received by each venue."""
    harm_by_venue: np.ndarray
    """``(S, n)`` overflow created at each venue, card-holder-hours."""
    extra_km: list[np.ndarray]
    arrivals: np.ndarray | None = None


def replay_day(day: DayContext, policy: Policy, delta: float, uniforms: np.ndarray, keep_arrivals: bool = False) -> DayResult:
    """Run one policy through one day for all seeds (``uniforms`` is ``(S, m, 2)``)."""
    fitted = day.fitted
    kernel, cap, open_mask = fitted.dwell.kernel, fitted.capacity, fitted.space.open_by_hour
    dist = fitted.space.dist_km
    n_seeds, n = len(day.seeds), len(fitted.space.venues)

    load_org = occupancy(day.arrivals, kernel)
    state = DayState(
        arrivals=np.broadcast_to(day.arrivals, (n_seeds,) + day.arrivals.shape).copy(),
        load=np.broadcast_to(load_org, (n_seeds,) + load_org.shape).copy(),
    )
    policy.start_day(day, state)

    shown = np.zeros(n_seeds)
    util = np.zeros(n_seeds)
    follow = np.zeros(n_seeds)
    receivers = np.zeros((n_seeds, n))
    extra: list[list[float]] = [[] for _ in range(n_seeds)]

    for i in range(day.m):
        lists = policy.recommend(i, day, state)
        if lists is None or not (lists >= 0).any():
            continue
        support = day.support[i]
        u = np.where(support, day.u[i], 0.0)
        p0 = day.p0[i]
        q = response_probabilities(np.broadcast_to(day.u[i], (n_seeds, n)), np.broadcast_to(support, (n_seeds, n)), lists, delta)
        actual, hour = int(day.actual[i]), int(day.hour[i])
        new = couple(q, p0, actual, uniforms[:, i, 0], uniforms[:, i, 1])

        any_shown = (lists >= 0).any(axis=1)
        shown += any_shown
        util += q @ u - p0 @ u
        follow += follow_rate(np.broadcast_to(p0, q.shape), q, lists)

        moved = np.flatnonzero(new != actual)
        if moved.size:
            dst = new[moved]
            src = np.full(moved.size, actual)
            state.arrivals[moved, src, hour] -= 1
            state.arrivals[moved, dst, hour] += 1
            apply_move(state.load, moved, src, dst, hour, kernel)
            receivers[moved, dst] += 1
            origin = int(day.origin[i])
            for s, j in zip(moved, dst):
                extra[s].append(float(dist[origin, j] - dist[origin, actual]))
        policy.observe(i, new, day, state)

    load_pol = occupancy(state.arrivals, kernel)
    ov_org_cell = overflow(load_org, cap, open_mask)
    ov_pol_cell = overflow(load_pol, cap, open_mask)
    change = ov_pol_cell - ov_org_cell[None]
    floor = cap <= fitted.min_capacity
    harm_cell = np.clip(change, 0, None)
    newly = ((load_org <= cap[:, None])[None] & (load_pol > cap[None, :, None]) & open_mask[None]).sum(axis=(1, 2))
    stats = {
        "n_opp": np.full(n_seeds, day.m),
        "shown": shown,
        "moves": receivers.sum(axis=1),
        "ov_org": np.full(n_seeds, ov_org_cell.sum()),
        "ov": ov_pol_cell.sum(axis=(1, 2)),
        "relief": np.clip(-change, 0, None).sum(axis=(1, 2)),
        "harm": np.clip(change, 0, None).sum(axis=(1, 2)),
        "newly_over": newly.astype(float),
        "util": util,
        "follow": follow,
        "extra_km": np.array([sum(e) for e in extra]),
        "ov_org_above_floor": np.full(n_seeds, ov_org_cell[~floor].sum()),
        "ov_above_floor": ov_pol_cell[:, ~floor].sum(axis=(1, 2)),
        "harm_floor": harm_cell[:, floor].sum(axis=(1, 2)),
        "harm_above_floor": harm_cell[:, ~floor].sum(axis=(1, 2)),
    }
    return DayResult(
        stats=stats,
        receivers=receivers,
        harm_by_venue=harm_cell.sum(axis=2),
        extra_km=[np.array(e) for e in extra],
        arrivals=state.arrivals if keep_arrivals else None,
    )


def day_context(opps: Opportunities, d: int, fitted: Fitted, seeds: Sequence[int], k: int, relevance: np.ndarray) -> DayContext:
    rows = opps.rows_of_day(d)
    origin, hour = opps.origin[rows], opps.hour[rows]
    u = relevance[origin] + fitted.choice.beta[:, hour].T
    support = opps.support[rows]
    return DayContext(
        d=d,
        date=opps.days[d],
        origin=origin,
        actual=opps.actual[rows],
        hour=hour,
        now_hour=pd.DatetimeIndex(opps.t_origin[rows]).hour.to_numpy(dtype=int),
        u=u,
        p0=masked_softmax(u, support),
        support=support,
        feasible=opps.feasible[rows],
        arrivals=opps.arrivals[d],
        fitted=fitted,
        seeds=tuple(seeds),
        k=k,
    )


def response_uniforms(seeds: Sequence[int], d: int, m: int) -> np.ndarray:
    """``(S, m, 2)`` response draws for day ``d``: identical for every policy."""
    return np.stack([np.random.default_rng([RESPONSE_STREAM, int(s), int(d)]).random((m, 2)) for s in seeds])


@dataclass
class ReplayResult:
    by_day: pd.DataFrame
    """One row per policy, seed and day with the :class:`DayResult` stats."""
    receivers: dict[str, np.ndarray] = field(default_factory=dict)
    harm_by_venue: dict[str, np.ndarray] = field(default_factory=dict)
    extra_km: dict[str, list[np.ndarray]] = field(default_factory=dict)
    arrivals: dict[str, dict[int, np.ndarray]] = field(default_factory=dict)


def replay(
    opps: Opportunities,
    fitted: Fitted,
    policies: Sequence[Policy],
    delta: float,
    seeds: Sequence[int],
    *,
    k: int = 3,
    days: Iterable[int] | None = None,
    keep_arrivals: bool = False,
) -> ReplayResult:
    """Replay ``policies`` over the days of ``opps`` (all days with a scan, unless ``days`` is given)."""
    relevance = fitted.choice.log_relevance()
    n = len(fitted.space.venues)
    if days is None:
        days = [d for d in range(len(opps.days)) if opps.arrivals[d].any()]
    result = ReplayResult(by_day=pd.DataFrame())
    for p in policies:
        result.receivers[p.name] = np.zeros((len(seeds), n))
        result.harm_by_venue[p.name] = np.zeros((len(seeds), n))
        result.extra_km[p.name] = [[] for _ in seeds]
        result.arrivals[p.name] = {}
    records = []
    for d in days:
        day = day_context(opps, d, fitted, seeds, k, relevance)
        uniforms = response_uniforms(seeds, d, day.m)
        for p in policies:
            out = replay_day(day, p, delta, uniforms, keep_arrivals=keep_arrivals)
            result.receivers[p.name] += out.receivers
            result.harm_by_venue[p.name] += out.harm_by_venue
            for s in range(len(seeds)):
                result.extra_km[p.name][s].append(out.extra_km[s])
            if keep_arrivals:
                result.arrivals[p.name][d] = out.arrivals
            frame = pd.DataFrame(out.stats)
            frame.insert(0, "date", day.date)
            frame.insert(0, "seed", list(seeds))
            frame.insert(0, "policy", p.name)
            records.append(frame)
    for p in policies:
        result.extra_km[p.name] = [np.concatenate(parts) if parts else np.empty(0) for parts in result.extra_km[p.name]]
    result.by_day = pd.concat(records, ignore_index=True) if records else pd.DataFrame()
    return result
