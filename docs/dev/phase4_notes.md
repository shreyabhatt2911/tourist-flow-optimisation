# Phase 4 notes: the capacity-priced allocation

Numbers marked "real data" are aggregates from the private City Card export; outputs are in
`results/real/` (git-ignored). Nothing here comes from the test period unless the section says so.

## Decisions of 2026-11-24

Decided on 2026-11-24:

1. `priced` must beat `legacy` as well as `random` (95% interval excluding zero, central, test).
2. The 25% top-three receiver share is a stated target, reported as a trade-off, not a hard filter.
3. The capacity floor stays at 10. Every run now also reports harm at floor venues
   (`harm_floor_share_of_organic`), harm above the floor, and NOR over venues above the floor
   (`NOR_above_floor`).

The 4.3 pick rule in the plan ("utility loss at most half of random's") does not work as written
because random's utility change on validation is positive (+0.024). It was restated before any
tuning as: the highest NOR among points with utility change per opportunity at least
`min(0, 0.5 x random's)`.

## 4.1 What was built

`tourist_flow/allocate.py` (plain numpy, used by the replay and later by the dashboard):

- `crowding_price`, `visit_price`, `scores`, `sampling_probabilities`, `gumbel_top_k`: the formulas
  of plan 4.1.
- `DayProjection`: the planner's `Lhat` for one day, with `observe_hours`, `price`, `allowed`
  (headroom guard) and `commit` (expected induced load `+a e_r S` at listed venues and `-a p0 S`
  where the user would otherwise have gone). Slot shares `e_r` are 0.51, 0.31, 0.18 (geometric 0.6,
  the research note's assumption).
- `ComplianceEstimate` and `nowcast_ratio`: see the two deviations below.

`tourist_flow/eval/policies.py` gains `Priced` (stream id 5). It is causal: at an opportunity whose
origin scan is in hour `c`, hours before `c` hold the actual arrivals of that seed (including the
moves the policy caused); hours from `c` on hold the forecast plus the policy's own expected load.
A test changes the future and checks the list does not change.

### Two additions beyond the plan's text

Both were found necessary on diagnostics before the sweep, and both use only the past.

**1. Same-day nowcast.** With the plan's forecast alone (weekday x month mean of train occupancy),
only 22% of the validation period's organic overflow lies in venue-hours the forecast puts above
`0.9 C` (real data; 8% on the sample). Overflow happens on days busier than their average, and
the forecast cannot see that. A policy given the true day load (diagnostic only, never evaluated)
showed the price mechanism itself works. The nowcast scales the forecast of the hours still to
come by how the day compares with its forecast so far: city ratio `(observed + P) / (forecast + P)`
with `P` one twelfth of the day's forecast arrivals, each venue's ratio shrunk toward the city
ratio with 5 pseudo-arrivals, clipped to [0.25, 4]. These constants were set by reasoning, not
tuned. On 30 validation days with 5 seeds (`lam = 8`), NOR rose from 10.9% to 12.9%.
`--no-nowcast` gives the plan's version.

**2. Planned compliance learnt from earlier days** (research note 1.5, item 4). With a fixed
`a = 0.20`, NOR fell between follow rates of 20% and 50% even with an exact forecast. The plan
underestimates its own effect at high compliance and overshoots within the hour. `Priced` now
keeps, per seed, a Beta posterior of "a shown list changes the next venue" (prior mean 0.20,
weight 200 lists), updated at the start of each day from earlier days only, and plans with its
80th percentile (never below 0.20). On the sample with an exact forecast at `lam = 32`, NOR at
follow rates 5 / 10 / 20 / 50% went from 5.6 / 8.9 / 12.9 / 9.0% to 5.6 / 9.0 / 16.3 / 19.4%.

### Grid extended before the sweep

The score is `(u - a * price) / eps` with `a` near 0.2, so the effective steering strength is about
`0.2 * lam`. On 30 validation days NOR was still rising at `lam = 32` and levelled off near 128, and
pricing from 0.7 of capacity did better than from 0.9 (a margin for forecast error). The grid was
therefore set, before the full sweep, to `lam` in 0, 2, 8, 32, 128; `eps` in 0.5, 1, 2; `theta` in
0.5, 0.7, 0.9 (45 points), all on validation.

## 4.2 Tests

`tests/test_allocate.py`: with `lam = 0, eps = 1` the first slot is drawn from organic choice over
the feasible venues; probabilities sum to one; prices start at `theta` and cover the visit's
hours; `commit` moves expected load without creating any; observed hours replace forecast and
expected load; the nowcast; the compliance estimate; the guard keeps planned load at quiet
venue-hours below threshold; causality; reproducibility; NOR does not fall with the follow rate
(5, 10, 20, 50%) when the projection is right. The last one uses an exact forecast on purpose: on
the synthetic sample crowding is close to noise, and the property on the real data is a result
(4.4), not something a unit test can promise.

## 4.3 Tuning (real data, validation, central, 5 seeds, all 184 days)

Pending.
