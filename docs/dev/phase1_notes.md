# Phase 1 notes — "make it correct, fast, and cleanly structured"

Working notes for the Phase 1 foundation work. Updated step by step; each step is one commit.

## Step 0 — Characterisation of the original `recommend`

Before any behavioural change, the original `algorithm_service.recommend` (commit `df3d8ea`,
together with the original `settings.py`) was run on the real data from a scratch directory
outside the repo (a symlink provided the hard-coded CSV name). Nothing derived from the real
data is stored in the repo; the golden outputs live in a private scratch directory.

Grid (543 calls, fresh counters passed explicitly, `datetime.now()` patched to a fixed month,
fixed `weather_override`):

| group | calls | what it covers |
|---|---|---|
| A_all | 327 | all 109 venues x 3 travel modes, hour 14 |
| B_hours | 72 | 12 venues x hours {10, 19} x 3 modes |
| C_weather | 24 | 12 venues, storm (January) and sunny (April) overrides |
| D_params | 72 | 6 venues x 12 parameter variants (k, top_pct, w_dist, lambda, weights, empty/partial weather) |
| E_seq | 24 | 6 venues x 4 consecutive calls sharing (mutated) counters |
| E_seeded | 12 | pre-seeded counters |
| F_* | 12 | hour 3 / 23, unknown start venue, `k=0`, unknown travel mode |

Also pickled: the original module-level lookup tables (transition probabilities, popularity,
time profile, pressure lookup, similarity matrix, venue types) for a table-by-table comparison.

Findings from the original code on this grid:

* 17 of 543 calls crash with `KeyError: 'FinalScore'` — every case in which no candidate
  survives the distance / popularity filters (e.g. Zuiderzeemuseum Enkhuizen in all three
  modes, Singer Laren walk + bike, Naarden Vestingmuseum walk + bike, Amsterdam ArenA walk)
  and both `k=0` cases.
* One call takes roughly 9-12 s on an idle machine (mean 28 s while 7 capture processes ran
  in parallel); importing the module takes about 30 s.
* Real data facts the restructure relies on: 109 venues, 16 `STADSDEEL` values, every venue
  maps to exactly one district, every venue has coordinates in `location_info`, every venue
  has outgoing transitions (so it appears in the similarity matrix).

The comparison of the new package against these golden outputs is reported in the
"Golden comparison" section below (filled in after the restructure).
