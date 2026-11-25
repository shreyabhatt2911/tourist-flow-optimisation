"""Capacity-priced allocation: one crowding price per venue-hour, randomised top-k lists.

Derivation: ``docs/research/method_design.md`` section 1. In short, every venue-hour carries a price
that rises once projected occupancy passes a share ``theta`` of the venue's capacity::

    mu[j, h]  = lam * max(0, Lhat[j, h] / C[j] - theta)              (open hours only)
    price[j]  = sum_k S_j(k) * mu[j, h + k]                          (for an arrival in hour h)
    score[j]  = (u[j] - a * price[j]) / eps
    list      = Gumbel-top-k sample from score

The list is a sample without replacement from the Plackett-Luce distribution with these scores
(add Gumbel(0, 1) noise, take the ``k`` largest), so users in the same state get different lists.
That is what keeps the method from sending everyone to the same quiet venue.

``Lhat`` is the projection for the day (:class:`DayProjection`). It starts from forecast arrivals,
the hours that have passed are replaced by what actually arrived, and every list shown adds its
expected induced load: ``+a * e_r * S_j`` at the listed venues and ``-a * p0 * S`` at the venues
the user would otherwise have gone to. A *headroom guard* keeps planned redirects from filling more
than ``kappa`` of a below-threshold venue-hour's headroom ``theta * C - forecast``; beyond that the
venue is not offered for that hour.

Everything is card-holder occupancy relative to each venue's own busy level, as in the evaluation.
The module is plain numpy and has no dependency on the evaluation code.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

HOURS = 24
SLOT_SHARES = np.array([1.0, 0.6, 0.36]) / 1.96
"""``e_r``: assumed share of followed recommendations that go to slot ``r`` (geometric, ratio 0.6)."""


@dataclass(frozen=True)
class PriceParams:
    """Settings of the priced allocation.

    ``eps``, ``lam`` and ``theta`` were chosen by the Phase 4.3 sweep on the validation period
    (``scripts/tune_priced.py``; the plan's starting values were 1.0, 2.0 and 0.9). ``a`` and
    ``kappa`` are the plan's values.
    """

    eps: float = 0.5
    """Temperature, in logit-utility units. ``eps = 1`` with ``lam = 0`` samples from organic choice."""
    lam: float = 128.0
    """Steering strength: price per unit of load / capacity above ``theta``."""
    theta: float = 0.5
    """Prices start at this share of capacity."""
    a: float = 0.20
    """Planned compliance (the optimistic follow rate: underestimating it causes overshoot)."""
    kappa: float = 0.5
    """Share of a below-threshold venue-hour's headroom that planned redirects may fill."""
    guard: bool = True
    only_if_cheaper: bool = True
    """Offer a venue only if its price is at most the expected price of where the user would go anyway
    (``sum p0 * price``): redirecting there does not raise the expected crowding cost. Lists can then be
    shorter than ``k``, or empty. Not in the plan's text; see ``docs/dev/phase4_notes.md``."""
    learn_compliance: bool = True
    """Plan with the 80th percentile of a Beta posterior of compliance learnt from earlier days, with
    ``a`` as prior mean (:class:`ComplianceEstimate`; research note section 1.5, item 4)."""
    nowcast: bool = True
    """Scale the forecast of the hours to come by how the day compares with its forecast so far.
    Not in the plan's text (task 4.1); see ``docs/dev/phase4_notes.md``."""

    def as_dict(self) -> dict:
        return asdict(self)


NOWCAST_CITY_PRIOR_SHARE = 1 / 12
"""Pseudo-count of the city-wide ratio, as a share of the day's forecast arrivals (one to two busy hours)."""
NOWCAST_VENUE_PRIOR = 5.0
"""Pseudo-count, in forecast arrivals, that shrinks each venue's ratio toward the city-wide ratio."""
NOWCAST_CLIP = (0.25, 4.0)


def nowcast_ratio(observed: np.ndarray, forecast: np.ndarray, day_forecast: float) -> np.ndarray:
    """``(S, n)`` actual / forecast arrivals so far, shrunk toward 1 for the city and toward the city per venue.

    ``observed`` is ``(S, n, h)`` and ``forecast`` ``(n, h)`` for the ``h`` hours already past;
    ``day_forecast`` is the whole day's forecast arrivals (it sets the city-wide pseudo-count).
    """
    obs_v = observed.sum(axis=-1)
    fc_v = forecast.sum(axis=-1)
    prior = NOWCAST_CITY_PRIOR_SHARE * max(day_forecast, 1.0)
    city = (obs_v.sum(axis=-1, keepdims=True) + prior) / (fc_v.sum() + prior)
    venue = (obs_v + NOWCAST_VENUE_PRIOR * city) / (fc_v[None, :] + NOWCAST_VENUE_PRIOR)
    return np.clip(venue, *NOWCAST_CLIP)


COMPLIANCE_PRIOR_LISTS = 200.0
Z_80 = 0.8416  # standard normal 80th percentile


@dataclass
class ComplianceEstimate:
    """Beta posterior of "a shown list changes the next venue", per parallel copy, from past outcomes only."""

    prior_mean: float
    shown: np.ndarray
    moved: np.ndarray

    @classmethod
    def start(cls, prior_mean: float, copies: int) -> ComplianceEstimate:
        return cls(prior_mean, np.zeros(copies), np.zeros(copies))

    def add(self, shown: np.ndarray, moved: np.ndarray) -> None:
        self.shown = self.shown + shown
        self.moved = self.moved + moved

    def planning_value(self) -> np.ndarray:
        """``(S,)`` the posterior 80th percentile, never below the prior mean.

        Normal approximation to the Beta quantile, accurate at the hundreds of lists involved.
        """
        a = self.prior_mean * COMPLIANCE_PRIOR_LISTS + self.moved
        b = (1 - self.prior_mean) * COMPLIANCE_PRIOR_LISTS + self.shown - self.moved
        mean = a / (a + b)
        sd = np.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))
        return np.clip(np.maximum(mean + Z_80 * sd, self.prior_mean), 0.0, 1.0)


def slot_shares(k: int) -> np.ndarray:
    if k <= len(SLOT_SHARES):
        shares = SLOT_SHARES[:k]
    else:
        shares = 0.6 ** np.arange(k)
    return shares / shares.sum()


def _window(kernel: np.ndarray, hour: int) -> tuple[slice, int]:
    width = min(kernel.shape[1], HOURS - hour)
    return slice(hour, hour + width), width


def crowding_price(lhat: np.ndarray, cap: np.ndarray, open_mask: np.ndarray, lam: float, theta: float) -> np.ndarray:
    """``mu[..., j, h] = lam * max(0, Lhat / C - theta)`` in open hours, 0 in closed hours."""
    return lam * np.maximum(lhat / cap[:, None] - theta, 0.0) * open_mask


def visit_price(lhat: np.ndarray, cap: np.ndarray, open_mask: np.ndarray, kernel: np.ndarray, hour: int,
                lam: float, theta: float) -> np.ndarray:
    """``(..., n)`` price of arriving in ``hour``: the prices of the hours the visit would occupy."""
    hours, width = _window(kernel, hour)
    mu = crowding_price(lhat[..., hours], cap, open_mask[:, hours], lam, theta)
    return (mu * kernel[:, :width]).sum(axis=-1)


def scores(u: np.ndarray, price: np.ndarray, mask: np.ndarray, params: PriceParams, a: np.ndarray | float | None = None) -> np.ndarray:
    """``(u - a * price) / eps``, ``-inf`` outside ``mask`` (``a`` defaults to ``params.a``; ``(S,)`` per copy)."""
    a = params.a if a is None else np.asarray(a, dtype=float)
    if np.ndim(a) == 1:
        a = a[:, None]
    return np.where(mask, (u - a * price) / params.eps, -np.inf)


def sampling_probabilities(score: np.ndarray) -> np.ndarray:
    """Probability of each venue being drawn first (softmax of the scores; zeros if nothing is allowed)."""
    finite = np.isfinite(score)
    top = np.where(finite, score, -np.inf).max(axis=-1, keepdims=True)
    top = np.where(np.isfinite(top), top, 0.0)
    e = np.where(finite, np.exp(np.where(finite, score, 0.0) - top), 0.0)
    total = e.sum(axis=-1, keepdims=True)
    return np.divide(e, total, out=np.zeros_like(e), where=total > 0)


def cheaper_than_organic(price: np.ndarray, p0: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    """``price[..., j] <= sum_j p0[j] * price[..., j]``: moving the visitor to ``j`` does not add expected cost."""
    expected = (price * p0).sum(axis=-1, keepdims=True)
    return price <= expected + tol


def gumbel_top_k(score: np.ndarray, k: int, gumbel: np.ndarray) -> np.ndarray:
    """``(..., k)`` sample without replacement from Plackett-Luce(``score``); -1 where fewer than ``k`` are allowed.

    ``gumbel`` holds standard Gumbel draws of the same shape as ``score``.
    """
    noisy = score + gumbel
    order = np.argsort(-noisy, axis=-1, kind="stable")[..., :k]
    ok = np.isfinite(np.take_along_axis(score, order, axis=-1))
    return np.where(ok, order, -1)


def gumbel_noise(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    return -np.log(-np.log(rng.uniform(np.finfo(float).tiny, 1.0, size=shape)))


@dataclass
class DayProjection:
    """The planner's view of one day, for ``S`` parallel copies (seeds in the replay, 1 in the app).

    ``forecast_arrivals`` is ``(n, 24)``; ``lhat`` and ``planned`` are ``(S, n, 24)`` occupancies.
    """

    forecast_arrivals: np.ndarray
    forecast_load: np.ndarray
    kernel: np.ndarray
    cap: np.ndarray
    open_mask: np.ndarray
    params: PriceParams
    lhat: np.ndarray
    planned: np.ndarray
    """Occupancy the plan has added through recommendations (positive part only), for the guard."""
    induced: np.ndarray
    """``(S, n, 24)`` expected induced *arrivals* by arrival hour, until that hour is observed."""
    a: np.ndarray | None = None
    """``(S,)`` planned compliance per copy (``params.a`` unless set, e.g. by :class:`ComplianceEstimate`)."""
    observed_through: int = -1
    """Hours ``<= observed_through`` hold actual arrivals instead of the forecast."""

    def __post_init__(self) -> None:
        if self.a is None:
            self.a = np.full(self.lhat.shape[0], self.params.a)

    @classmethod
    def start(cls, forecast_arrivals: np.ndarray, kernel: np.ndarray, cap: np.ndarray, open_mask: np.ndarray,
              params: PriceParams, copies: int = 1, a: np.ndarray | None = None) -> DayProjection:
        load = _occupancy(forecast_arrivals, kernel)
        n = len(cap)
        return cls(
            forecast_arrivals=forecast_arrivals,
            forecast_load=load,
            kernel=kernel,
            cap=cap,
            open_mask=open_mask,
            params=params,
            lhat=np.broadcast_to(load, (copies, n, HOURS)).copy(),
            planned=np.zeros((copies, n, HOURS)),
            induced=np.zeros((copies, n, HOURS)),
            a=None if a is None else np.asarray(a, dtype=float),
        )

    def observe_hours(self, now_hour: int, arrivals: np.ndarray) -> None:
        """Use the actual ``arrivals`` (``(S, n, 24)``) for every hour before ``now_hour``.

        Expected induced arrivals of those hours are dropped (what happened replaces them). With
        ``params.nowcast`` the forecast of the hours still to come is scaled by how the day compares
        with its forecast so far (:func:`nowcast_ratio`).
        """
        now = min(now_hour, HOURS)
        if now <= self.observed_through + 1:
            return
        self.induced[:, :, :now] = 0.0
        past = np.zeros(self.lhat.shape)
        past[:, :, :now] = arrivals[:, :, :now]
        ratio = (nowcast_ratio(arrivals[:, :, :now], self.forecast_arrivals[:, :now],
                               float(self.forecast_arrivals.sum())) if self.params.nowcast
                 else np.ones(self.lhat.shape[:2]))
        future = np.zeros(self.lhat.shape)
        future[:, :, now:] = ratio[:, :, None] * self.forecast_arrivals[None, :, now:] + self.induced[:, :, now:]
        self.lhat = _occupancy(past + future, self.kernel)
        self.observed_through = now - 1

    def price(self, hour: int) -> np.ndarray:
        p = self.params
        return visit_price(self.lhat, self.cap, self.open_mask, self.kernel, hour, p.lam, p.theta)

    def allowed(self, hour: int, k: int) -> np.ndarray:
        """``(S, n)``: venues the headroom guard still lets the plan send one more slot-1 share to."""
        if not self.params.guard:
            return np.ones(self.lhat.shape[:2], dtype=bool)
        p = self.params
        hours, width = _window(self.kernel, hour)
        threshold = p.theta * self.cap[:, None]
        forecast = self.forecast_load[:, hours]
        guarded = (forecast < threshold) & self.open_mask[:, hours]
        limit = p.kappa * (threshold - forecast)
        step = self.a[:, None, None] * slot_shares(k)[0] * self.kernel[None, :, :width]
        over = (self.planned[:, :, hours] + step > limit[None] + 1e-12) & guarded[None]
        return ~over.any(axis=-1)

    def commit(self, lists: np.ndarray, p0: np.ndarray, hour: int) -> None:
        """Add the expected load of showing ``lists`` (``(S, k)``) to a user with organic choice ``p0``."""
        hours, width = _window(self.kernel, hour)
        k = lists.shape[1]
        shares = slot_shares(k)
        filled = lists >= 0
        total = (filled * shares).sum(axis=1)
        rows = np.flatnonzero(total > 0)
        if rows.size == 0:
            return
        weights = np.where(filled[rows], shares, 0.0) / total[rows, None]
        added = np.zeros((rows.size, len(self.cap)))
        np.add.at(added, (np.repeat(np.arange(rows.size), k), np.where(filled[rows], lists[rows], 0).ravel()), weights.ravel())
        a = self.a[rows, None]
        change = a * (added - p0[None, :])
        if hour < HOURS:
            self.induced[rows, :, hour] += change
        self.lhat[rows, :, hours] += change[:, :, None] * self.kernel[None, :, :width]
        self.planned[rows, :, hours] += (a * added)[:, :, None] * self.kernel[None, :, :width]


def _occupancy(arrivals: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    load = np.zeros(arrivals.shape, dtype=float)
    for k in range(min(kernel.shape[1], HOURS)):
        load[..., k:] += arrivals[..., : HOURS - k] * kernel[:, k][:, None]
    return load
