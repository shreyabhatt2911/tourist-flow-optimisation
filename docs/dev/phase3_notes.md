# Phase 3 notes: evaluation harness

Numbers marked "real data" are aggregates from the private City Card export. Nothing row-level
is stored in the repository. Results from the real data go to `results/real/`, which is ignored
by git until publication is approved.

## 3.1 Split (real data, after Phase 2 cleaning)

| period | dates | cards | scans |
|---|---|---:|---:|
| train | 2022-04-01 to 2023-06-30 | 158,029 | 809,974 |
| validation | 2023-07-01 to 2023-12-31 | 65,514 | 326,751 |
| test | 2024-01-01 to 2024-12-31 | 135,921 | 695,573 |

A card belongs to the period of its first scan. A train card's last days can therefore fall in early
July 2023: those scans count toward that day's occupancy, but they are not replay opportunities.

## 3.2 Dwell (real data, train period)

- **Sources:** 61 venues have at least 200 nearby pairs and use their own estimate, 24 are shrunk
  toward their category, and 23 have no pairs and use the category value. Two estimates sit at the
  0.25 h floor.
- **Category medians:** canal cruise 1.41 h, museum 0.89 h, attraction 0.42 h, bike rental 0.36 h,
  tour 2.15 h.
- **Examples:** Rijksmuseum 1.73 h, Stedelijk 1.04 h, ARTIS 1.50 h, NEMO 1.40 h, Stromma 1.64 h.

**Known bias, as the research note predicted.** Cards that scan again soon after are the visitors
with short visits, so the estimates run low. Large museums come out under the 2-3 h expected, ARTIS
under 3-4 h, and bike rentals at about 20 minutes, which cannot be right for a bike rental. Rederij
Lovers (0.61 h) is also short for a cruise. The estimates are left as measured. The dwell
sensitivity (multipliers 0.5, 1, 1.5) is what guards the conclusions, and the ranking of policies
must hold across it.

## 3.3 Occupancy and capacity

Capacity is the 90th percentile of train occupancy over each venue's open hours, counting only
days on which the venue was active. A long absence (Lookout in 2023) therefore does not make the
venue look quiet. On the real data the median capacity across venues is the 10 card-holder floor:
more than half the venues never reach that many card holders at once in a typical busy hour, so
overflow is concentrated in the large venues. This is the weighting the research note intends.

## 3.4 Choice model (real data, validation period)

- **Opportunities:** 140,678 validation transitions. The actual next venue had to be added to the
  model's support in 0.9% of them: a revisit, or a venue closed by the train opening table.
- **Venues per opportunity:** the model considers 77 on average, and 34 lie within the 2 km
  walking cap. In 0.9% of opportunities no venue is within reach, so nothing can be shown.
- **Smoothing:** alpha was tuned over 5, 20, 50 and 100. Log-loss falls only slightly with alpha
  (2.770 to 2.752), and 100, the edge of the grid, wins. Following the plan's grid, alpha = 100 is
  used.

| model | top-1 | top-5 | log-loss |
|---|---:|---:|---:|
| choice model (alpha 100) | 28.8% | 63.4% | 2.75 |
| popularity only | 14.4% | 33.8% | 3.63 |
| unsmoothed Markov (log-loss with p floored at 1e-6) | 28.7% | 62.6% | 2.83 |

The top-5 rate is higher than the audit's 48% against 36% because the definitions differ.
Transitions are now same-day and at most 4 hours apart, the model has an hour-of-day term, and the
candidates are restricted to venues active, open at the arrival hour and not yet visited. The
arrival hour is the hour of the actual next scan, information a live system would only
approximate. The gain over the unsmoothed Markov model is small in hit rate and clearer in log-loss.

## 3.5 Response to a recommendation

A shown list adds `delta * (1.0, 0.6, 0.36)` to the utilities of the venues in slots 1-3. For each
scenario, `delta` is found by bisection so that random 3-venue lists, on a seeded sample of 20,000
validation opportunities, change the next venue in that share of cases.

| scenario | follow rate | delta, real data | delta, sample |
|---|---:|---:|---:|
| pessimistic | 5% | 0.86 | 0.93 |
| central | 10% | 1.52 | 1.56 |
| optimistic | 20% | 2.54 | 2.46 |

**These follow rates are assumptions.** The data contain no recommendations, so nothing in them
identifies how often a tourist follows one. Published field evidence suggests small effects. In the
randomised trial of Chiang et al. (2026) on school-choice recommendations, 16.4% of treated
applicants ranked a recommended programme against 10.5% of controls, about +6 percentage points.
The three scenarios bracket that figure. Every result is reported for all three.

## 3.6 Replay

**Design choices beyond the plan** (each is also in the code's docstrings):

- **Opportunities and load:** opportunities are the transitions of the period's own cards.
  Occupancy on each day uses every scan with a known time, of any card, because that is the real
  load.
- **Activity:** "active" uses only the past: a scan in the 30 days *before* the day. A replayed day
  never learns from its own scans. The current recommender (`legacy`) gets the same activity table.
- **Arrival hour:** policies are told the hour of the actual next arrival, and moved arrivals keep
  that hour.
- **Common random numbers:** the response draws for each (seed, day) are shared by all policies, so
  differences between policies are paired. Each policy draws its own choices from a separate stream.
- **The oracle:** it knows the day's arrivals and the actual next venue, and shows the venues where
  one more arrival removes the most overflow (nothing when none helps). Visitors still respond
  through the choice model, so it is a hindsight reference under the same response, not a proven
  upper bound. The plan's test (`oracle` never worse than `random`) holds on the sample.
- **`least_loaded`:** adds its own redirects to its weekday-month forecast, so it sees what it
  caused.
- **`legacy`:** uses default weights, neutral weather and fresh counters each day. It is asked for
  extra venues and filtered to the feasible ones, because it does not know what the card visited.
  Its lists do not depend on the seed.

**Capacity floor and the sample.** On the real data, 96 of 108 venues sit at the 10 card-holder
floor. The validation period has 19,923 card-holder-hours of overflow over 3,390 venue-hours at 41
venues, and the five largest carry 60.5% of it. The sample has about a tenth of the real scans per
day, so with the same floor it has 8 card-holder-hours of overflow at a single venue, and sample
results would show nothing. `fit(min_capacity=...)` is therefore a parameter. The tests and the
committed sample results use a floor of 1, scaled to the sample's volume and recorded in every
`summary.json`. Real-data runs use the plan's 10. Because most venues sit at the floor, redirecting
visitors into a small venue only counts as harm once more than 10 card holders are there at once.
Read the harm figures with that in mind.

**Speed (real data):** 10 validation days with 20 seeds took 0.0-1.7 s per policy, and 6.8 s for
`legacy`, whose recommender call is the slowest step. A full validation run projects to about
2-3 minutes for all five policies.

## 3.7-3.9 Metrics, intervals and runner

`python -m tourist_flow.eval.run` writes `summary.json`, `by_day.csv` and `receivers.csv`. Intervals
are 95% percentile intervals from 1,000 paired resamples of days, using seed-averaged daily values.
The test period runs only with `--confirm-test-run`.

Sample run (validation, central, 20 seeds, all five policies): 20 s. Real-data run: 136 s,
inside the 10-minute budget.

## Phase 3 result (real data, validation, central scenario, 20 seeds)

Command:

```bash
uv run python -m tourist_flow.eval.run --period validation --scenario central --seeds 20 \
    --out results/real/validation_central
```

There are 184 days and 140,678 opportunities. Overflow without any policy (organic) is 19,923
card-holder-hours.

| policy | NOR [95% CI] | minus random [95% CI] | harm / relief | top-3 receiver share | effective receivers | overflow removed per 100 redirects | follow rate | accepted per shown list |
|---|---|---|---:|---:|---:|---|---:|---:|
| random | 6.6% [6.0, 7.3] | 0 | 0.32 | 14% | 36.6 | 9.4 [8.4, 10.4] | 10.0% | 10.0% |
| legacy | 12.2% [11.3, 13.2] | +5.6 pp [+5.0, +6.1] | 0.20 | 19% | 26.7 | 13.7 [12.0, 15.3] | 12.9% | 12.7% |
| least_loaded | 3.0% [2.7, 3.3] | -3.6 pp [-4.1, -3.2] | 0.07 | 34% | 18.0 | 14.0 [12.0, 15.9] | 3.3% | 3.0% |
| oracle | 26.0% [23.8, 28.4] | +19.4 pp [+17.7, +21.2] | 0.00 | 47% | 9.8 | 71.9 [68.8, 74.8] | 15.1% | 19.8% |

Legacy closes 29% [26, 32] of the gap between random and the oracle.

*Follow rate* is the share of opportunities whose next venue is on the shown list, minus the share
that would have gone there anyway (the quantity the scenarios calibrate for random lists). *Accepted
per shown list* is the share of shown lists that changed the next venue. The oracle shows a list in
only 26% of opportunities, so the two differ most for it.

**This does not confirm the audit's hypothesis.** The audit expected legacy below random and heavy
herding. Here legacy beats random by 5.6 points, with an interval that excludes zero, and sends 19%
of redirects to its top three receivers, not 57-59%. The lost prototype cannot be compared directly.
These are the differences that are known:

1. **Acceptance.** Legacy lists venues the choice model rates as attractive, and a salience bonus
   moves more people toward attractive venues, so legacy's follow rate is 12.9% against random's
   calibrated 10%. This is a property of the assumed response model. Under a response in which
   acceptance does not depend on attractiveness, the gap would be smaller.
2. **Targeting.** Per accepted redirect, legacy removes more overflow (13.7 against 9.4 per 100,
   intervals not overlapping) and creates less harm (harm/relief 0.20 against 0.32). A likely reason
   is its filter that drops the 10% most visited venues, so it rarely sends anyone into an already
   crowded venue.
3. **Load counters.** They are live here (the audit found them never active), and loads are per
   day, not pooled by hour of day over three years.

**Other findings:**

- **`least_loaded` is the weakest active policy.** The emptiest venues are unattractive under the
  choice model, so its follow rate is only 3.3%. It sends a third of its redirects to three Zaanse
  Schans venues: two oil mills (De Bonte Hen, De Zoeker) and a cooperage (Kuiperij Tiemstra).
- **The oracle herds** (47% to Rembrandthuis, Moco and Rijksmuseum), because the venues with spare
  room at busy hours are the large ones. The plan's 25% herding target therefore conflicts with pure
  overflow reduction, and Phase 4 has to trade the two.
- **Extra distance comes out negative** (mean -1.2 km for random, -1.7 km for legacy). Redirects are capped
  at 2 km walking, while many actual next trips are longer (day trips, cross-city moves). The p90 is
  +0.3 km (legacy) to +0.8 km (oracle).
- **Utility change is positive for random** (+0.024 per opportunity). The salience bonus moves
  probability mostly onto listed venues that were already likely, and low-utility venues on a list
  are rarely taken. The metric therefore does not capture any cost of being nudged; treat it as a
  model-based quantity, not a welfare measure.
- **Newly over-threshold venue-hours:** random 144, legacy 186, least_loaded 14, oracle 1, out of
  184 days x about 1,000 open venue-hours.

## Sensitivity (real data, validation, 20 seeds)

Each row changes one setting from the central run (`results/real/<run>/`, same command with the
flag shown). NOR in percent.

| run | flag | organic OV | random | legacy | least_loaded | oracle | legacy minus random [95% CI] | legacy top-3 share |
|---|---|---:|---:|---:|---:|---:|---|---:|
| central | | 19,923 | 6.6 | 12.2 | 3.0 | 26.0 | +5.6 [+5.0, +6.1] | 19% |
| follow rate 5% | `--scenario pessimistic` | 19,923 | 3.3 | 6.6 | 1.6 | 14.9 | +3.4 [+3.0, +3.7] | 21% |
| follow rate 20% | `--scenario optimistic` | 19,923 | 13.6 | 21.3 | 5.4 | 40.9 | +7.7 [+6.9, +8.4] | 19% |
| dwell x 0.5 | `--dwell-multiplier 0.5` | 8,288 | 6.0 | 11.9 | 1.9 | 22.4 | +5.8 [+5.2, +6.4] | 19% |
| dwell x 1.5 | `--dwell-multiplier 1.5` | 30,317 | 6.5 | 11.0 | 3.3 | 26.9 | +4.6 [+4.0, +5.2] | 19% |
| capacity quantile 0.80 | `--capacity-quantile 0.80` | 35,180 | 5.4 | 10.8 | 2.4 | 20.1 | +5.5 [+5.0, +5.9] | 19% |
| capacity quantile 0.95 | `--capacity-quantile 0.95` | 11,421 | 7.7 | 13.2 | 3.5 | 30.7 | +5.4 [+4.8, +6.2] | 19% |
| bike, 5 km | `--travel-mode bike` | 19,923 | 5.7 | 13.1 | 2.5 | 26.4 | +7.4 [+6.7, +8.1] | 18% |

**The ranking oracle > legacy > random > least_loaded does not change in any run.** NOR rises
with the follow rate for every policy, including legacy. The audit's prototype found the opposite
(legacy worse at higher adoption), and this harness does not reproduce that.

## Code map (for Phase 4)

Everything lives in `tourist_flow/eval/`. Venue arrays are indexed by `Fitted.space.venues`
(`n` venues); `S` = seeds, `m` = opportunities in a day, hours 0-23.

| module | key contents |
|---|---|
| `split.py` | `PERIODS`, `period_bounds`, `period_days`, `card_periods` (period of each card's first scan, `None` outside), `split_visits` |
| `dwell.py` | constants `WALK_KMH 4.8`, `DETOUR_FACTOR 1.3`, `NEAR_KM 1.0`, `DWELL_QUANTILE 0.30`, `MIN_PAIRS 200`, `PRIOR_WEIGHT 200`, `DWELL_CLAMP_H (0.25, 4)`, `SIGMA 0.5`, `KERNEL_HOURS 6`; `DwellModel(venues, median_h, n_pairs, source, kernel)`; `survival_kernel`, `nearby_residuals`, `estimate_dwell(..., multiplier)` |
| `crowding.py` | `MIN_CAPACITY 10`, `CAPACITY_QUANTILE 0.90`; `arrivals_by_day -> (D, n, 24)`, `occupancy(arrivals, kernel)`, `capacity(load, open_by_hour, active, quantile, min_capacity)`, `overflow(load, cap, open_by_hour)` |
| `opportunities.py` | `ACTIVE_WINDOW_DAYS 30`; `VenueSpace` (lat, lon, `dist_km`, category, `open_by_hour`, causal `active`, `active_on(day)`); `causal_activity`; `Opportunities` (per row: day, `t_origin`, origin, actual, hour, `support`, `forced`, `feasible`; `rows_of_day(d)`); `build_opportunities(visits, period, space, max_km)` |
| `choice.py` | `BETA_CLIP 2`, `ALPHA_GRID (5, 20, 50, 100)`, `SLOT_WEIGHTS (1, 0.6, 0.36)`, `SCENARIOS`; `ChoiceModel(counts, pop, beta, alpha)` with `utilities(origin, hour)`; `masked_softmax`, `salience`, `response_probabilities`, `follow_rate`, `random_lists`, `calibrate_delta` (bisection), `prediction_scores`, `evaluate_choice` |
| `fit.py` | `Fitted(space, dwell, capacity (n,), forecast (7, 12, n, 24) weekday x month mean train occupancy, choice, legacy_city, dwell_multiplier, capacity_quantile, min_capacity)`; `fit(train visits, ...)`, `tune_alpha`, `calibrate_scenarios` (20,000 rows, seed 20231231) |
| `replay.py` | `couple(q, p0, actual, u_keep, u_draw)`; `DayContext(d, date, origin, actual, hour, u, p0, support, feasible, arrivals, fitted, seeds, k)`; `DayState(arrivals (S, n, 24), load (S, n, 24))`; `apply_move`; `Policy` with `start_day(day, state)`, `recommend(i, day, state) -> (S, k)` indices with -1 for empty slots or `None`, `observe(i, new, day, state)`; `replay_day`, `day_context`, `response_uniforms` (stream `[1, seed, day]`), `replay(opps, fitted, policies, delta, seeds, k=3, days=None)` |
| `policies.py` | `POLICY_IDS` (`priced` reserved as 5); `Organic`, `RandomPolicy` (stream `[2, policy id, seed, day]`), `LegacyPolicy`, `LeastLoaded`, `Oracle`; `make_policy(name, travel_mode)`. New policies must be added here |
| `metrics.py` | `BOOTSTRAP_RESAMPLES 1000`, `BOOTSTRAP_SEED 20240101`; `summarize(result, scenario)` -> records `{policy, scenario, metric, value, ci_low, ci_high}`; `receivers_table`, `table` |
| `run.py` | the CLI (`--help` lists flags); `SAMPLE_MIN_CAPACITY 1`; writes `summary.json` (meta + results), `by_day.csv`, `receivers.csv`; test period needs `--confirm-test-run` |

Test fixtures in `tests/conftest.py`: `eval_visits` (the bundled sample) and `fitted`
(`fit(eval_visits, min_capacity=1.0)`). Phase 4 tests should reuse them.

**What Phase 4's `priced` policy can use directly:** `day.u` (utilities), `day.p0`, `day.feasible`,
`fitted.dwell.kernel` (the `S_j(k)` of 4.1), `fitted.capacity` (`C`), `fitted.forecast` (the
starting `Lhat`), `state.load` (actual arrivals so far, including moves), and `observe` for
updating its own projection. The plan's `theta`, `lam`, `eps`, `a`, `kappa` are not implemented yet.
