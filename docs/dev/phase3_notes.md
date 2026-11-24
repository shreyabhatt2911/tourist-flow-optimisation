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
