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

## Golden comparison

The new `tourist_flow.recommend.recommend` was run on the same 543 cases:

| outcome | cases |
|---|---|
| identical venues, order and scores (to 1e-9) | 526 |
| original crashed with `KeyError`, new code returns an empty result | 17 |
| different | 0 |

So the restructure and the speed-up change no recommendation. The only behaviour
changes are the intentional ones listed below.

## What changed

**Structure.** `algorithm_service.py` (1,741 lines, work at import time, notebook widgets)
is replaced by the `tourist_flow` package: `config`, `venues`, `data`, `scoring`,
`recommend`, `weather`, `routing`, `geo`. `algorithm.py` (stale notebook export),
`settings.py` (duplicate venue list) and `test_weather.py` (a live-call script) are gone.
Notebooks moved to `notebooks/`; they still reference the old module and are kept as a
historical record.

**Intentional behaviour changes.**

1. *No crash when nothing qualifies.* An empty frame with the usual columns is returned.
2. *`recommend` is pure.* It no longer fetches weather, reads the clock at import time or
   changes shared counters. `hour` and `month` are parameters; `None` means now in
   Europe/Amsterdam. Load-balancing counters are an explicit `Counters` object that only
   `record_recommendation` updates. The dashboard passes no counters, so the same settings
   always give the same recommendations for every user.
3. *`weather_override=None` means neutral weather.* The dashboard passes the live weather
   in explicitly.
4. *Live weather is live.* The newest KNMI file is requested (the original took the first
   files of the day, so it showed the 00:20 UTC observation). Each value comes from the
   nearest station that actually reports it, missing values are never classified as rain
   or heat, the sunshine flag uses minutes of sun in the 10-minute interval, requests have
   timeouts, nothing is written to disk, and results carry `source: live | fallback`.
5. *Settings and keys.* `tourist_flow/config.py` reads `TFO_DATA_PATH`, `KNMI_API_KEY(_FILE)`
   and `GOOGLE_MAPS_API_KEY(_FILE)` from the environment, a `.env` file or Streamlit
   secrets. Without `TFO_DATA_PATH` the synthetic sample is used. A missing data file gives
   a clear message in the dashboard; missing keys degrade to neutral weather / no Google map.
6. *Dashboard.* Data is loaded once per server (`st.cache_resource`), weather is cached for
   10 minutes, helper functions use precomputed lookups, progress bars are clamped to 0-1
   (the Impact tab used to blank above about 67% adoption), weather presets no longer
   overwrite the sliders on every rerun, and the Impact tab is labelled as illustrative.

## Timings (real data, 1.89M rows, laptop)

| | before | after |
|---|---|---|
| import of the recommender module | about 30 s | about 0 s (no work at import) |
| load + precompute | part of import | 1.4 s + 1.6 s |
| one `recommend` call | 9-12 s | 0.4 ms |
| dashboard first run | - | about 4 s |
| dashboard rerun | 20-30 s | about 0.2 s |

## Not done here (later phases)

- Data-cleaning semantics: date window, same-day transitions, district fixes, the
  "no visits at this hour means closed" rule, inactive partners.
- The replay simulation. The original `simulation.py` was removed with the old module; it
  is rewritten in the evaluation phase (the original is in git history at `df3d8ea`).
- The Impact tab still shows fixed formulas; it is replaced once the evaluation exists.
- The Google Maps view embeds the API key in client-side HTML (unchanged). Restrict the key
  by HTTP referrer in the Google Cloud console before using it on a public deployment.
