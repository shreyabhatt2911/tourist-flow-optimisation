# Data schema and the synthetic sample

## The real data is not in this repository

The project was built on Amsterdam City Card scan data provided by
Amsterdam & Partners: about 1.9 million scans from 2022 to 2024. That data is
private and is **not published here**. Each row links a card identifier to a
venue and a timestamp, which makes it personal data even though the
identifiers are pseudonymous.

To make the repository runnable by anyone, it ships a **synthetic** sample,
`data/sample/citycard_sample.csv`, produced by
`scripts/make_synthetic_data.py`.

## Columns

Both the real export and the synthetic sample use the same layout: a UTF-8 CSV
with a byte-order mark, one row per scan, sorted by card and then by time.

| Column | Meaning | Values |
|---|---|---|
| `CCID_UPPER` | Card identifier (one per card) | Text. Synthetic ids start with `FA` (physical) or `SYN` (digital) so they can never be mistaken for real ones. |
| `LOCATIE` | Venue that was visited | Venue name with underscores instead of spaces, e.g. `Moco_Museum`. The loader turns these into spaces. |
| `KAARTDUUR` | Card validity in hours | `24`, `48`, `72`, `96`, `120` |
| `DATUM` | Date and time of the scan (local Amsterdam time) | `YYYY-MM-DD HH:MM:SS.mmm` |
| `DIGITALCARD` | Card type | `1` = digital, `0` = physical |
| `STADSDEEL` | Area label of the venue as given in the export | 16 labels, including the catch-all `Algemeen` |

## Known facts about the partner list

These come from the public assignment brief and are reproduced in the
synthetic sample:

- **Van Gogh Museum** was part of the City Card until mid-2022 and not since.
- **Lookout** was part of the card until mid-January 2023, left, and rejoined
  in mid-February 2024.
- Other venues joined or left over time, with a smaller effect.
- **COVID-19** depressed visits in January and February 2022, with tourism
  still recovering in March 2022.

## How the synthetic sample is made

The generator simulates card holders, not independent rows. Each simulated
visitor buys a card on a seasonally weighted day and then moves through the
city for as long as the card is valid. Each next venue is drawn from
popularity, opening hours, time of day, distance from the previous venue and
personal taste.

Every behavioural parameter (popularity tiers, opening hours, seasonality,
card mix, pace of visiting) was set **by hand from public knowledge** about
Amsterdam tourism. The generator never opens or is fitted to the real data.
Only the file format mirrors the real export.

The sample also contains a few deliberate data-quality problems at low rates,
so the cleaning code is exercised: about 0.1% exact duplicate rows, a few
date-only `00:00:00` timestamps, and a handful of scans outside opening hours.

The default sample is reproducible:

```bash
uv run python scripts/make_synthetic_data.py --cards 20000 --seed 42
```

This writes about 167,000 scans from 20,000 cards across all 109 venues
(roughly 12 MB). The same seed always produces the identical file.

## What the sample is good for

- Running the dashboard, the tests and the evaluation pipeline end to end.
- Showing how the method behaves.

It is **not** evidence about real tourists. Any number computed on the
synthetic sample is illustrative only. Results quoted from the real data are
labelled as such wherever they appear.
