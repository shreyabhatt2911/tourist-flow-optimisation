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

## 2.4 Availability

A venue is active on a date when it has a scan in the 30 days up to and including that date.
`recommend` takes `as_of` (default: the last date in the data). On the real data 89 of 108 venues
are active on 2024-07-15 and 78 on the last date, 2024-12-31. Seasonal venues therefore drop out of
the default winter view.

## 2.5 Open or closed

`recommend` offers only venues open at the arrival hour: the request hour, or one hour later for
venues more than 3 km away. On the real data no venue is offered at 03:00 from any start venue.

**Table hours against real scans.** The table's hours do not always match when scans happen.
Real data, scans with a known time at venues that have table hours:

| measure | table hours only | table hours plus scan hours (adopted) |
|---|---:|---:|
| scans outside open hours | 6.2% | 0.8% |
| venues over 10% (of 77 with at least 1,000 scans) | 15 | 0 |

With table hours only, the worst venues were Red Light Secrets (62% of scans outside), Mokumboot
(30%), Rederij Lovers, Lookout and Body Worlds (26% each). Nearly all of those scans were after the
table's closing hour, so the venues were filtered out in evening hours when they were in use.

**Decision (2026-11-23).** An hour is open when the table lists it, or when it holds at least
2% of the venue's own scans. The scans can only add hours; they never close an hour the table lists.
The rule was chosen for these reasons:

- It uses the plan's existing 2% threshold. No new cutoff was tuned on the real data, and no venue
  was picked by hand.
- It applies the same way to every venue and every dataset.
- No hours derived from the private data are written to the committed venue table.

On the real data it adds 69 venue-hours at 41 venues, for example Red Light Secrets 18-22,
Lookout 10 and 19-20, and Body Worlds 18-20. Heineken Experience gains 9:00 and 20-23 and still has
5.4% of scans outside, mostly before 9:00. Its 23:00 hour holds more than 2% of its scans, later
than any published hours. This is recorded as found, not corrected.

**For Phase 3:** opening hours are computed from the visits passed to `build_city_data`, so a fit on
the training period must build its tables from training visits only.

## 2.6 District pressure

Pressure is the mean number of scans per day in an hour, divided by the area's mean over its open
hours (the opening rule above, so added evening hours lower the mean and raise daytime
pressure). The real data shows 14 areas and no `Algemeen`: Centrum, Noord, West, Zuid, Oost, Nieuw-West,
Zuidoost, Amstelveen, Enkhuizen, Gooi, Haarlem, Muiden-Pampus, Volendam-Marken and Zaanstreek.

## Phase 2 acceptance

- No venue is offered at 03:00 from any start venue, real data, with the adopted rule.
- The dashboard renders with no exception or error on the real data and on the sample (API keys
  disabled for the check).
- Effect on recommendations, real data. Top five for 14:00 in July, walking, calm weather, comparing
  commit `b417764` with this phase (`as_of = 2024-07-15`):

| start venue | before | after | kept |
|---|---|---|---:|
| Rijksmuseum | WIA Walking Tour, DIY Foodie Tour Jordaan, Hollandsche Schouwburg, Tony Chocolonely Super Store, Our House | MacBike Vondelpark, WIA Walking Tour, Yellowbike Noord Tour, De Dageraad, De Drie Fleschjes | 1 |
| Rembrandt Huis | WIA Walking Tour, Zaanferry, Yellowbike Noord Tour, Amsterbike, DIY Foodie Tour Jordaan | Amsterbike, WIA Walking Tour, Yellowbike Noord Tour, Hortus Botanicus, De Oude Kerk | 3 |
| Heineken Experience | WIA Walking Tour, Mokumboot, DIY Foodie Tour, De Dageraad, MacBike Waterlooplein | MacBike Vondelpark, WIA Walking Tour, Mokumboot, De Dageraad, De Drie Fleschjes | 3 |
| NEMO Science Museum | Amsterbike, Zaanferry, Yellowbike Noord Tour, WIA Walking Tour, Tony Chocolonely Super Store | Amsterbike, Yellowbike Noord Tour, WIA Walking Tour, Het Scheepvaart museum, Wereldmuseum Tropenmuseum | 3 |
| Zaans Museum | De Kat Verfmolen, Wevershuis, De Schoolmeester Molen, De Bonte Hen Oliemolen, De Zaansche Molen Molenmuseum | De Kat Verfmolen, Wevershuis, De Bonte Hen Oliemolen, Oliemolen de Zoeker, De Zaansche Molen Molenmuseum | 4 |

## Sources for official opening hours (checked November 2026)

- [Rijksmuseum](https://www.rijksmuseum.nl/en/visit), [Van Gogh Museum](https://www.vangoghmuseum.nl/en/visit/address-and-opening-hours), [Stedelijk](https://www.stedelijk.nl/en/faq/opening-hours), [Moco](https://www.mocomuseum.com/amsterdam/visit-tickets-amsterdam/), [Foam](https://www.foam.org/visit/faq)
- [Heineken Experience](https://www.heinekenexperience.com/en/faqs), [A'DAM Lookout](https://www.adamlookout.com/opening-hours/), [This is Holland](https://www.thisisholland.com/en/plan-your-visit), [Madame Tussauds](https://www.madametussauds.com/amsterdam/en/plan-your-visit/opening-hours-location-directions/opening-hours/)
- [NEMO](https://www.nemosciencemuseum.nl/en/plan-your-visit/frequently-asked-questions), [ARTIS](https://www.artis.nl/en/plan-your-visit/opening-hours), [Hortus](https://www.dehortus.nl/en/plan-your-visit/), [Het Scheepvaartmuseum](https://www.hetscheepvaartmuseum.com/visit/opening-hours-and-admission), [Eye](https://www.eyefilm.nl/en/visit)
- [Rembrandthuis](https://www.rembrandthuis.nl/en/visit/opening-hours/), [Verzetsmuseum](https://www.verzetsmuseum.org/en/address-and-opening-hours), [Jewish Cultural Quarter](https://jck.nl/en/plan-your-visit), [Portuguese Synagogue](https://jck.nl/en/location/portuguese-synagogue)
- [Oude Kerk](https://www.oudekerk.nl/en/visit/), [Nieuwe Kerk](https://www.nieuwekerk.nl/en/plan-your-visit/), [Ons' Lieve Heer op Solder](https://opsolder.nl/en/opening-hours/), [H'ART Museum](https://hartmuseum.nl/en/plan-your-visit)
- [Amsterdam Museum aan de Amstel](https://www.amsterdammuseum.nl/en/tickets-and-visit/locations/amsterdam-museum-at-the-amstel/1495), [Huis Willet-Holthuysen](https://www.amsterdammuseum.nl/en/tickets-and-visit/locations/huis-willet-holthuysen/3632), [Wereldmuseum](https://amsterdam.wereldmuseum.nl/en/plan-your-visit/hours-and-admission), [Nxt Museum](https://nxtmuseum.com/planyourvisit)
- [Frans Hals Museum](https://www.franshalsmuseum.nl/en/visit/), [Teylers Museum](https://teylersmuseum.nl/en/plan-your-visit), [Muiderslot](https://muiderslot.nl/en/visit/opening-hours-prices/)
