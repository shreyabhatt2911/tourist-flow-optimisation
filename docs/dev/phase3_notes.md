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
