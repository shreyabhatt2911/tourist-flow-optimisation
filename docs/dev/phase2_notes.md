# Phase 2 notes: data foundation

All counts labelled "real data" are aggregates from the private City Card export, produced by
`load_visits(return_report=True)` and the functions named in each section.

## 2.1 Venue table

`tourist_flow/venues.csv` holds 109 venues and replaces the hand-typed dict.

- **Coordinates:** 102 verified from `docs/research/venue_facts.csv`. The seven operators without
  a fixed address keep their earlier coordinates with `coord_verified = false`.
- **Opening hours:** 30 `official`, 69 `category_default`, 10 `data` (tours, ferries, gardens and
  other venues with no default; their hours are inferred from scans in task 2.5).
- **How official hours were read:** the hours that apply on most days of the week, with half hours
  rounded outward (10:30-19:30 becomes 10-20). One-off late evenings are ignored. `close_hour` is
  exclusive.
- **Known limit:** hours were looked up in November 2026 and applied to 2022-2024 scans, so a venue
  whose hours changed is misdescribed for part of the period.
- **Left at the category default on purpose:** The Amsterdam Dungeon, Fabrique des Lumieres and
  STRAAT, because their official pages disagree or have no single schedule.

## 2.2 Cleaning (real data)

| rule | rows affected |
|---|---:|
| rows read | 1,887,942 |
| 1. exact duplicates removed | 1,540 |
| 2. rows before 2022-04-01 removed | 54,104 |
| 3. date-only times marked `time_unknown` (kept) | 970 |
| 4. new card ids from reused ids | 288 |
| 5. rows whose district label changed | 552,324 |
| rows kept | 1,832,298 |

After cleaning: 359,464 cards and 108 venues. No row is labelled `Algemeen` and no venue is missing
from the table. One venue has scans only before the cutoff, so it drops out of the data.

## 2.3 Transitions (real data)

`build_transitions` keeps 800,587 of 1,472,834 consecutive scan pairs (54.4%), slightly under the
55-65% the plan expected. The median gap of a kept pair is 1.65 hours. The recommender's transition
table now uses these moves only, so overnight and long-gap pairs no longer count as "next venue".
