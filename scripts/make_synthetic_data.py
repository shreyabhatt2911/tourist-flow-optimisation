#!/usr/bin/env python
"""Generate a SYNTHETIC Amsterdam City Card scan dataset.

The real project data (about 1.9 million City Card scans provided by
Amsterdam & Partners) is private and is never published. This script produces a
fake dataset with the *identical raw schema* so that anyone can clone the
repository and run the dashboard, the tests and the evaluation.

Privacy contract
----------------
* This script never opens, reads or is fitted to the real data.
* Every behavioural parameter below (venue popularity tiers, opening hours,
  seasonality, card mix, pace of visiting, ...) is specified BY HAND from
  public / common knowledge about Amsterdam tourism.
* Only the file *format* mirrors the real export: column names and order, the
  UTF-8 BOM, the timestamp layout, the underscore spelling of venue names, the
  sets of allowed category values, the venue -> district labels (geography)
  and the length / alphabet of the card identifier. No real identifier, row,
  count, rank, hourly profile or transition frequency is reproduced.
* Synthetic card ids carry a marker prefix (``FA...`` for physical cards,
  ``SYN...`` for digital cards) so a synthetic row can always be told apart
  from a real one.

Results computed on this file are illustrative only.

Usage
-----
    uv run python scripts/make_synthetic_data.py --cards 20000 --seed 42 \
        --out data/sample/citycard_sample.csv

    from scripts.make_synthetic_data import generate, write_csv
    df = generate(n_cards=200, seed=0, start="2024-03-01", end="2024-03-31")

The simulation is card-centric: each simulated card holder buys a card on a
seasonally weighted day, and then walks through the city for the validity of
the card, choosing each next venue from popularity x opening hours x time of
day x distance from the previous venue x personal taste. See
``docs/data_schema.md`` for the full description.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "data" / "sample" / "citycard_sample.csv"

# --------------------------------------------------------------------------- #
# Raw file format (the only things that mirror the real export)
# --------------------------------------------------------------------------- #
COLUMNS = ["CCID_UPPER", "LOCATIE", "KAARTDUUR", "DATUM", "DIGITALCARD", "STADSDEEL"]
FILE_ENCODING = "utf-8-sig"  # UTF-8 with BOM
LINE_TERMINATOR = "\n"
HEX = np.array(list("0123456789ABCDEF"))
ALNUM = np.array(list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
PHYSICAL_ID_PREFIX, PHYSICAL_ID_LEN = "FA", 14  # 14 upper-case hex characters
DIGITAL_ID_PREFIX, DIGITAL_ID_LEN = "SYN", 20  # 20 upper-case alphanumerics

DEFAULT_START = "2022-01-01"
DEFAULT_END = "2024-12-31"
DEFAULT_CARDS = 20_000
DEFAULT_SEED = 42

# --------------------------------------------------------------------------- #
# Hand-specified behavioural parameters (public / common knowledge only)
# --------------------------------------------------------------------------- #
# Card products on sale: validity in hours -> share of cards.
KAARTDUUR_SHARES = {24: 0.20, 48: 0.33, 72: 0.28, 96: 0.12, 120: 0.07}

# Share of digital (in-app) cards rises linearly over the default period.
DIGITAL_SHARE_START, DIGITAL_SHARE_END = 0.22, 0.72
DIGITAL_RAMP = (DEFAULT_START, DEFAULT_END)

# Card purchases: tourist seasonality (Jan..Dec), day of week (Mon..Sun),
# slow growth per year, and the COVID recovery in early 2022.
MONTH_FACTOR = [0.55, 0.65, 0.85, 1.25, 1.25, 1.10, 1.30, 1.35, 1.10, 1.05, 0.75, 0.90]
DOW_FACTOR = [0.90, 0.88, 0.92, 1.00, 1.18, 1.25, 0.95]
YEAR_FACTOR = {2022: 0.85, 2023: 1.00, 2024: 1.08}
DATE_FACTORS = [  # (first day, last day, multiplier) - multiplied together
    ("2022-01-01", "2022-01-25", 0.05),  # national lockdown, culture closed
    ("2022-01-26", "2022-02-28", 0.40),  # re-opening
    ("2022-03-01", "2022-03-31", 0.60),
    ("2022-04-01", "2022-04-30", 0.85),
    ("2022-04-15", "2022-04-18", 1.40),  # Easter
    ("2023-04-07", "2023-04-10", 1.40),
    ("2024-03-29", "2024-04-01", 1.40),
    ("2022-04-26", "2022-04-27", 1.30),  # King's Day
    ("2023-04-26", "2023-04-27", 1.30),
    ("2024-04-26", "2024-04-27", 1.30),
    ("2022-05-26", "2022-05-29", 1.30),  # Ascension weekend
    ("2023-05-18", "2023-05-21", 1.30),
    ("2024-05-09", "2024-05-12", 1.30),
    ("2022-06-04", "2022-06-06", 1.25),  # Pentecost
    ("2023-05-27", "2023-05-29", 1.25),
    ("2024-05-18", "2024-05-20", 1.25),
    ("2022-12-24", "2022-12-31", 1.50),  # Christmas / New Year city trips
    ("2023-12-24", "2023-12-31", 1.50),
    ("2024-12-24", "2024-12-31", 1.50),
    ("2023-01-01", "2023-01-03", 1.30),
    ("2024-01-01", "2024-01-03", 1.30),
]

# Weather / season: outdoor venues are less attractive in winter and on wet days.
OUTDOOR_SEASON = [0.45, 0.50, 0.70, 1.00, 1.20, 1.25, 1.30, 1.30, 1.15, 0.90, 0.60, 0.50]
INDOOR_SEASON = [1.10, 1.10, 1.05, 1.00, 0.97, 0.95, 0.95, 0.95, 0.97, 1.00, 1.08, 1.10]
WET_DAY_PROB = [0.42, 0.38, 0.36, 0.30, 0.30, 0.32, 0.34, 0.34, 0.36, 0.42, 0.45, 0.45]
WET_OUTDOOR_FACTOR, WET_INDOOR_FACTOR = 0.55, 1.08

# Card-holder personas: share and taste multiplier per venue theme.
PERSONAS = {
    "generalist": (0.30, {}),
    "art": (0.20, {"art": 2.4, "heritage": 1.2, "fun": 0.6, "family": 0.5, "active": 0.7}),
    "family": (0.15, {"family": 2.8, "fun": 1.3, "art": 0.5, "heritage": 0.6, "drinks": 0.15, "niche": 0.4}),
    "thrill": (0.15, {"fun": 2.3, "drinks": 2.2, "art": 0.7, "heritage": 0.6, "niche": 0.5}),
    "heritage": (0.12, {"heritage": 2.4, "niche": 1.8, "art": 1.1, "fun": 0.5, "drinks": 0.7}),
    "explorer": (0.08, {"active": 2.5, "water": 1.3, "niche": 1.6}),
}
EXPLORER_TRIP_FACTOR = 2.5

# Pace: share of cards and distribution of the planned number of visits per day (2..5).
PACES = [
    (0.30, [0.45, 0.37, 0.14, 0.04]),  # relaxed
    (0.45, [0.20, 0.40, 0.28, 0.12]),  # normal
    (0.25, [0.06, 0.24, 0.36, 0.34]),  # intense
]
VISITS_PER_DAY = np.array([2, 3, 4, 5])
P_SKIP_DAY = 0.08  # a later day of the card on which it is not used at all

# Daily rhythm (minutes after midnight).
FIRST_DAY_MORNING_SHARE = 0.55  # else: arrival-day start in the afternoon
MORNING_START = (10 * 60, 35, 8 * 60 + 50, 12 * 60 + 30)  # mean, sd, min, max
ARRIVAL_START = (12 * 60, 16 * 60)  # uniform
DAY_END_NORMAL = (17 * 60 + 10, 40)
DAY_END_EVENING = (20 * 60 + 15, 50)
EVENING_SHARE_BY_MONTH = [0.20, 0.20, 0.24, 0.28, 0.32, 0.36, 0.36, 0.36, 0.30, 0.26, 0.20, 0.22]
LUNCH_WINDOW, LUNCH_PROB, LUNCH_MINUTES = (12 * 60, 14 * 60 + 15), 0.7, (25, 50)
SLACK_GAMMA = (2.0, 8.0)  # coffee, queueing, getting lost (minutes)

# Geography: how quickly attractiveness decays with distance from the previous venue.
DECAY_KM, DECAY_FLOOR = 1.4, 0.04
ANCHOR_KM, ANCHOR_FLOOR = 3.0, 0.30  # first visit of the day, relative to the hotel
HOTEL_CENTRE, HOTEL_SD_DEG = (52.3702, 4.8952), (0.012, 0.020)
CENTRAL_STATION = (52.3791, 4.9003)
SAME_GROUP_PENALTY = 0.04  # a second canal cruise / second bike rental on one card

# Day trips out of town.
TRIP_PROB_BY_KAARTDUUR = {24: 0.03, 48: 0.06, 72: 0.10, 96: 0.13, 120: 0.15}
TRIP_SEASON = [0.5, 0.5, 0.7, 1.1, 1.2, 1.2, 1.3, 1.3, 1.1, 0.9, 0.6, 0.5]
TRIP_REGIONS = {"zaan": 0.50, "haarlem": 0.20, "volendam": 0.15, "gooi": 0.11, "enkhuizen": 0.04}
TRIP_STOP_PROB = 0.25  # after each visit in the region: stop sightseeing there
TRIP_RETURN_PROB = 0.35  # ...and still do something back in the city
TRIP_OUTBOUND_MIN, TRIP_RETURN_MIN = (30, 60), (50, 80)

# Deliberate data-quality quirks (share of rows) so cleaning code is exercised.
QUIRK_DUPLICATE_RATE = 0.001  # exact duplicate rows
QUIRK_DATE_ONLY_RATE = 0.0005  # timestamp truncated to 00:00:00.000
QUIRK_OUT_OF_HOURS_RATE = 0.0003  # scan in the middle of the night
OUT_OF_HOURS_WINDOWS = [(4 * 60, 6 * 60 + 59), (23 * 60 + 10, 23 * 60 + 59)]

SHAPE_FLOOR = 0.15  # minimum time-of-day attractiveness while a venue is open
PRE_OPENING_QUEUE_MIN = 40  # people arriving this early wait for the doors


def _hm(text: str) -> int:
    hours, minutes = text.split(":")
    return int(hours) * 60 + int(minutes)


def _every(first: str, last: str, step: int) -> tuple[int, ...]:
    return tuple(range(_hm(first), _hm(last) + 1, step))


APR_OCT = (4, 5, 6, 7, 8, 9, 10)
APR_SEP = (4, 5, 6, 7, 8, 9)

# Venue profiles. ``shape`` is a mixture of Gaussians over the hour of day
# (mean hour, sd in hours, weight) describing when people like to arrive.
# ``slots`` turns a venue into a fixed-departure operator: scans cluster in the
# minutes before each departure. ``season_exp`` damps the outdoor seasonality.
PROFILES: dict[str, dict] = {
    "blockbuster": dict(open="09:00", close="17:00", last_entry=45, dwell=(90, 150),
                        shape=((10.5, 1.3, 1.0), (13.6, 1.4, 0.8))),
    "museum": dict(open="10:00", close="17:00", last_entry=30, dwell=(55, 95),
                   shape=((11.6, 1.2, 1.0), (14.2, 1.2, 0.85))),
    "small": dict(open="10:00", close="17:00", last_entry=20, dwell=(25, 50),
                  shape=((12.0, 1.4, 1.0), (14.6, 1.2, 0.9))),
    "family": dict(open="10:00", close="17:30", last_entry=60, dwell=(100, 170),
                   shape=((11.2, 1.2, 1.0), (13.8, 1.2, 0.6))),
    "experience": dict(open="10:00", close="19:00", last_entry=45, dwell=(45, 80),
                       shape=((12.5, 1.6, 0.8), (15.8, 1.7, 1.0))),
    "drinks": dict(open="12:00", close="19:30", last_entry=60, dwell=(60, 90),
                   shape=((15.6, 1.5, 1.0), (18.0, 1.0, 0.6))),
    "evening": dict(open="10:00", close="22:00", last_entry=45, dwell=(40, 70),
                    shape=((13.0, 1.8, 0.5), (18.8, 1.5, 1.0))),
    "windmill": dict(open="10:00", close="17:00", last_entry=15, dwell=(15, 30),
                     shape=((11.8, 1.2, 1.0), (14.0, 1.2, 0.9))),
    "site": dict(open="10:00", close="17:00", last_entry=60, dwell=(80, 130),
                 shape=((11.5, 1.1, 1.0), (13.6, 1.1, 0.6))),
    "cruise": dict(slots=_every("10:00", "18:00", 30) + (_hm("19:00"), _hm("20:00"), _hm("21:00")),
                   dwell=(60, 75), max_wait=40, season_exp=0.4, group="cruise",
                   shape=((12.0, 1.5, 0.9), (15.3, 1.5, 1.0), (19.6, 0.9, 0.45))),
    "bike": dict(slots=_every("09:00", "13:00", 30) + (_hm("14:00"), _hm("15:00"), _hm("16:00")),
                 dwell=(150, 240), max_wait=40, group="bike",
                 shape=((10.3, 1.0, 1.0), (13.6, 1.2, 0.35))),
    "tour": dict(slots=(_hm("10:30"), _hm("14:00")), dwell=(120, 150), max_wait=75,
                 shape=((12.0, 3.0, 1.0),)),
    "ferry": dict(slots=_every("11:00", "17:00", 60), dwell=(30, 45), max_wait=60,
                  shape=((12.0, 2.0, 1.0),)),
    "show": dict(slots=(_hm("19:30"), _hm("20:00")), dwell=(110, 130), max_wait=90,
                 shape=((19.5, 1.0, 1.0),)),
}

VENUES: dict[str, dict] = {}


def _v(name, weight, profile, themes, region, district, **overrides):
    """Register a venue: popularity weight, profile, themes, region, STADSDEEL label."""
    VENUES[name] = dict(weight=float(weight), profile=profile, themes=tuple(themes),
                        region=region, district=district, **overrides)


# fmt: off
# ---- Museum quarter / De Pijp --------------------------------------------- #
_v("Rijksmuseum", 100, "blockbuster", ["art", "heritage"], "city", "Zuid")
_v("Van Gogh museum", 95, "blockbuster", ["art"], "city", "Zuid", close="18:00",
   avail=[(None, "2022-06-30")])                       # brief: only until mid-2022
_v("Stedelijk Museum", 55, "museum", ["art"], "city", "Zuid", close="18:00")
_v("Moco Museum", 60, "experience", ["art", "fun"], "city", "Zuid", open="09:00", close="20:00")
_v("Diamant Museum Amsterdam", 20, "small", ["heritage", "fun"], "city", "Zuid", open="09:00")
_v("House of Bols", 24, "drinks", ["drinks", "fun"], "city", "Zuid", open="13:00", close="18:30")
_v("Heineken Experience", 65, "drinks", ["drinks", "fun"], "city", "Zuid", open="10:30",
   dwell=(75, 105), shape=((13.0, 1.6, 0.7), (16.0, 1.6, 1.0)))
_v("Blue Boat Company", 48, "cruise", ["water"], "city", "Algemeen")
_v("A Bike", 6, "bike", ["active"], "city", "Algemeen")
_v("MacBike Vondelpark", 7, "bike", ["active"], "city", "Algemeen")
_v("Mokumboot", 5, "cruise", ["water", "active"], "city", "Algemeen",
   slots=_every("11:00", "17:00", 60), dwell=(120, 180), months=APR_OCT, season_exp=1.0)
# ---- Canal belt / Jordaan -------------------------------------------------- #
_v("Foam Fotografiemuseum", 20, "museum", ["art"], "city", "Centrum", close="18:00", dwell=(45, 75))
_v("Museum Van Loon", 14, "small", ["heritage"], "city", "Centrum")
_v("Huis Willet Holthuysen", 13, "small", ["heritage"], "city", "Algemeen")
_v("Grachtenmuseum", 15, "small", ["heritage"], "city", "Algemeen")
_v("Huis Marseille", 9, "small", ["art"], "city", "Centrum", dwell=(35, 60))
_v("Pijpenkabinet", 2.5, "small", ["niche"], "city", "Centrum", open="12:00", close="18:00",
   closed=(6, 0, 1))
_v("Houseboat Museum   Woonbootmuseum", 13, "small", ["heritage"], "city", "Centrum", dwell=(15, 30))
_v("Boom Chicago", 3, "show", ["fun"], "city", "Algemeen")
_v("Amsterdam Tulip Museum", 15, "small", ["heritage"], "city", "Centrum", close="18:00", dwell=(20, 35))
_v("Geelvinck Pianola Museum", 1.5, "small", ["niche"], "city", "Centrum", open="11:00",
   closed=(0, 1, 2, 3))
_v("Embassy of the Free Mind", 4, "small", ["niche", "heritage"], "city", "Algemeen", closed=(0, 1))
_v("Multatuli Museum", 1.5, "small", ["niche"], "city", "Centrum", closed=(0, 1, 2))
_v("DIY Foodie Tour", 2.5, "tour", ["fun", "active"], "city", "Algemeen",
   slots=_every("11:00", "15:00", 60), dwell=(120, 180), max_wait=50)
_v("DIY Foodie Tour Jordaan", 2, "tour", ["fun", "active"], "city", "Algemeen",
   slots=_every("11:00", "15:00", 60), dwell=(120, 180), max_wait=50, avail=[("2023-06-01", None)])
# ---- Old centre ------------------------------------------------------------ #
_v("Madame Tussauds Amsterdam", 45, "experience", ["fun", "family"], "city", "Centrum",
   close="20:00", dwell=(60, 90))
_v("De Nieuwe Kerk", 24, "small", ["heritage", "art"], "city", "Centrum", dwell=(30, 50))
_v("Amsterdam Museum", 22, "museum", ["heritage"], "city", "Centrum", avail=[(None, "2022-02-27")])
_v("Amsterdam Museum aan de Amstel", 15, "museum", ["heritage"], "city", "Algemeen",
   avail=[("2022-03-05", None)])
_v("The Amsterdam Dungeon", 24, "experience", ["fun"], "city", "Centrum", open="11:00",
   close="18:00", dwell=(70, 85))
_v("Body Worlds", 28, "experience", ["fun"], "city", "Centrum")
_v("Vincent meets Rembrandt", 6, "experience", ["art", "fun"], "city", "Algemeen",
   avail=[("2023-03-01", "2024-01-31")])
_v("WIA Walking Tour", 3, "tour", ["active", "heritage"], "city", "Algemeen")
_v("De Drie Fleschjes", 4, "drinks", ["drinks", "heritage"], "city", "Centrum", open="14:00",
   close="20:30", dwell=(40, 70))
_v("Fashion for Good", 4, "small", ["niche"], "city", "Centrum", avail=[(None, "2024-06-05")])
_v("Allard Pierson Museum", 10, "museum", ["heritage"], "city", "Centrum")
_v("Rembrandts Amsterdam Experience", 9, "experience", ["art", "fun"], "city", "Algemeen",
   close="18:00", dwell=(30, 45), avail=[("2023-03-01", None)])
_v("Our House", 4, "experience", ["fun"], "city", "Algemeen", open="12:00", close="20:00",
   avail=[(None, "2023-09-30")])
_v("Amsterdam Icebar Xtracold", 14, "evening", ["drinks", "fun"], "city", "Centrum", open="12:00",
   close="22:30", dwell=(45, 60), shape=((18.5, 2.2, 1.0),))
_v("De Oude Kerk", 25, "small", ["heritage", "art"], "city", "Centrum", close="18:00", dwell=(30, 50))
_v("Onze lieve heer op solder", 25, "small", ["heritage"], "city", "Centrum", close="18:00",
   dwell=(40, 60))
_v("Red Light Secrets", 22, "evening", ["fun"], "city", "Centrum", dwell=(30, 50),
   shape=((15.5, 2.2, 0.7), (19.5, 1.4, 1.0)))
_v("Tony Chocolonely Super Store", 12, "small", ["fun", "family"], "city", "Centrum",
   close="19:00", dwell=(15, 30))
# ---- Central station: cruises, bikes, ferries ------------------------------ #
_v("Yellowbike", 8, "tour", ["active"], "city", "Algemeen", slots=(_hm("10:30"), _hm("13:30")),
   dwell=(120, 180))
_v("Rederij Lovers", 55, "cruise", ["water"], "city", "Algemeen")
_v("Stromma", 55, "cruise", ["water"], "city", "Algemeen")
_v("Amsterdam Circle Line", 38, "cruise", ["water"], "city", "Algemeen",
   slots=_every("10:00", "17:30", 30))
_v("Amsterdam Boat Cruises", 28, "cruise", ["water"], "city", "Algemeen",
   slots=_every("10:15", "17:45", 45))
_v("MacBike Amsterdam CS", 9, "bike", ["active"], "city", "Algemeen")
_v("MacBike Oosterdok", 5, "bike", ["active"], "city", "Algemeen")
_v("MacBike Waterlooplein", 6, "bike", ["active"], "city", "Algemeen")
_v("Amsterbike", 4, "bike", ["active"], "city", "Algemeen")
_v("Cultuurferry", 1.2, "ferry", ["water"], "city", "Algemeen", months=APR_OCT, dwell=(20, 40))
# ---- Plantage / Jewish quarter / eastern docks ----------------------------- #
_v("Rembrandt Huis", 50, "museum", ["art", "heritage"], "city", "Centrum", close="18:00",
   dwell=(50, 80))
_v("Joods Historisch Museum", 22, "museum", ["heritage"], "city", "Centrum")
_v("Portugeese Synagoge", 18, "small", ["heritage"], "city", "Centrum", closed=(5,))
_v("National Holocaust Museum", 14, "museum", ["heritage"], "city", "Centrum",
   avail=[("2024-03-11", None)])
_v("Hollandsche Schouwburg", 6, "small", ["heritage"], "city", "Centrum",
   avail=[("2024-03-11", None)])
_v("Hortus Botanicus", 28, "museum", ["family", "heritage"], "city", "Centrum", dwell=(45, 80))
_v("Micropia", 20, "museum", ["family"], "city", "Centrum", dwell=(50, 80))
_v("Artis Royal zoo", 60, "family", ["family"], "city", "Centrum", open="09:00", dwell=(130, 210))
_v("ARTIS Groote Museum", 10, "museum", ["family", "heritage"], "city", "Algemeen",
   avail=[("2022-05-12", None)])
_v("Verzetsmuseum", 22, "museum", ["heritage"], "city", "Centrum")
_v("Wereldmuseum Tropenmuseum", 20, "museum", ["heritage", "family"], "city", "Algemeen",
   closed=(0,))
_v("Luther Museum", 3, "small", ["niche"], "city", "Centrum", closed=(0,))
_v("Outsider Art Museum", 3, "small", ["art", "niche"], "city", "Centrum",
   avail=[(None, "2023-08-31")])
_v("HART", 16, "museum", ["art"], "city", "Algemeen", avail=[("2023-09-01", None)])
_v("NEMO Science Museum", 60, "family", ["family"], "city", "Centrum")
_v('NEMO "De Studio"', 4, "small", ["family"], "city", "Centrum", open="11:00",
   avail=[("2022-06-01", "2023-10-31")])
_v("Het Scheepvaart museum", 45, "museum", ["heritage", "family"], "city", "Centrum",
   dwell=(70, 110))
_v("Architectuurcentrum Amsterdam", 2, "small", ["niche"], "city", "Algemeen", open="13:00",
   closed=(0,))
# ---- Noord / West ---------------------------------------------------------- #
_v("Lookout", 60, "evening", ["fun"], "city", "Noord",
   avail=[(None, "2023-01-15"), ("2024-02-15", None)])  # brief: gone mid-Jan 2023, back mid-Feb 2024
_v("This is Holland", 40, "experience", ["fun", "family"], "city", "Noord", dwell=(50, 65))
_v("Eye Film Institute Netherlands", 30, "museum", ["art"], "city", "Noord", close="19:00")
_v("NXT Museum", 18, "experience", ["art", "fun"], "city", "Noord", close="20:00", dwell=(60, 90))
_v("Straat Museum", 18, "museum", ["art"], "city", "Algemeen", close="18:00")
_v("Yellowbike Noord Tour", 2, "tour", ["active"], "city", "Algemeen",
   slots=(_hm("10:00"), _hm("14:00")), dwell=(180, 210), months=APR_OCT,
   avail=[("2023-04-01", None)])
_v("Fabrique des Lumieres", 22, "experience", ["art", "fun"], "city", "Algemeen", close="18:00",
   dwell=(50, 70), avail=[("2022-04-23", None)])
_v("Het Schip", 5, "small", ["heritage", "niche"], "city", "Algemeen", open="11:00", closed=(0,),
   dwell=(45, 60))
# ---- Outer city ------------------------------------------------------------ #
_v("De Dageraad", 2, "small", ["niche"], "city", "Algemeen", open="11:00", closed=(0, 1, 2))
_v("Museum Tot Zover", 2, "small", ["niche"], "city", "Oost", open="11:00", closed=(0,))
_v("Amsterdam ArenA Stadiontours", 9, "tour", ["fun", "family"], "city", "Zuidoost",
   slots=_every("10:00", "16:00", 60), dwell=(75, 90), max_wait=60)
_v("Fun Forest", 2.5, "site", ["active", "family"], "city", "Zuid", close="18:00",
   dwell=(150, 180), months=APR_OCT)
_v("Cobra Museum", 4, "museum", ["art"], "city", "Amstelveen", closed=(0,))
_v("Molen van Sloten  Kuiperijmuseum", 3, "windmill", ["heritage"], "city", "Nieuw-West",
   dwell=(40, 60))
# ---- Day trip: Zaanse Schans / Zaandam ------------------------------------- #
_v("Zaans Museum", 16, "museum", ["heritage"], "zaan", "Zaandam", dwell=(45, 75))
_v("De Kat Verfmolen", 10, "windmill", ["heritage"], "zaan", "Zaandam")
_v("Het Jonge Schaap Houtmolen", 7, "windmill", ["heritage"], "zaan", "Zaandam")
_v("Oliemolen de Zoeker", 6, "windmill", ["heritage"], "zaan", "Algemeen")
_v("De Bonte Hen Oliemolen", 4, "windmill", ["heritage"], "zaan", "Zaandam")
_v("De Zaansche Molen Molenmuseum", 6, "small", ["heritage"], "zaan", "Zaandam")
_v("Museum van het Nederlands Uurwerk", 4, "small", ["heritage", "niche"], "zaan", "Zaandam")
_v("Wevershuis", 6, "windmill", ["heritage"], "zaan", "Zaandam")
_v("Kuiperij Tiemstra", 5, "windmill", ["heritage"], "zaan", "Zaandam")
_v("De Schoolmeester Molen", 1.5, "windmill", ["heritage", "niche"], "zaan", "Zaandam",
   closed=(0, 6), months=APR_OCT)
_v("Tsaar Peterhuis", 2, "small", ["heritage", "niche"], "zaan", "Zaandam", closed=(0,))
_v("Zaanferry", 3, "ferry", ["water"], "zaan", "Zaandam",
   slots=(_hm("09:30"), _hm("11:30"), _hm("13:30")), dwell=(55, 65), months=APR_SEP)
# ---- Day trip: Haarlem ----------------------------------------------------- #
_v("Frans Hals Museum", 8, "museum", ["art"], "haarlem", "Haarlem", open="11:00", closed=(0,))
_v("Teylermuseum", 8, "museum", ["heritage", "art"], "haarlem", "Haarlem", closed=(0,))
_v("Verwey Museum Haarlem", 3, "small", ["heritage", "niche"], "haarlem", "Algemeen",
   open="11:00", closed=(0,))
_v("Rondvaart Haarlem Smidtje", 4, "cruise", ["water"], "haarlem", "Algemeen",
   slots=_every("11:00", "16:00", 60), dwell=(50, 60), months=APR_OCT, season_exp=1.0)
# ---- Day trip: Volendam / Marken ------------------------------------------- #
_v("Volendams Museum", 5, "small", ["heritage"], "volendam", "Volendam")
_v("Volendam Marken Express", 7, "ferry", ["water"], "volendam", "Algemeen",
   slots=_every("10:15", "16:15", 45))
_v("Rent  Event Volendam", 2, "bike", ["active"], "volendam", "Algemeen")
# ---- Day trip: Muiden / Naarden / Laren ------------------------------------ #
_v("Rijksmuseum Muiderslot", 8, "site", ["heritage", "family"], "gooi", "Muiden")
_v("Forteiland Pampus", 3, "ferry", ["heritage", "active"], "gooi", "Ijmeer",
   slots=_every("10:30", "14:30", 60), dwell=(150, 200), months=APR_OCT)
_v("Naarden Vestingmuseum", 3, "site", ["heritage"], "gooi", "Naarden", open="10:30", closed=(0,))
_v("Singer Laren", 2, "museum", ["art"], "gooi", "Laren", open="11:00", closed=(0,))
# ---- Day trip: Enkhuizen --------------------------------------------------- #
_v("Zuiderzeemuseum Enkhuizen", 5, "site", ["heritage", "family"], "enkhuizen", "Enkhuizen",
   dwell=(150, 240))
# fmt: on

STADSDEEL_VALUES = sorted({spec["district"] for spec in VENUES.values()})


# --------------------------------------------------------------------------- #
# Venue master data (coordinates and Indoor/Outdoor) comes from the project
# --------------------------------------------------------------------------- #
def load_location_info() -> dict:
    """Return the project's ``location_info`` dict (name -> coords, type).

    Tries ``tourist_flow.venues`` first, then that file loaded stand-alone (so a
    package ``__init__`` that needs the data file cannot block generating it),
    then the legacy top-level ``settings`` module.
    """
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    errors = []
    try:
        return dict(importlib.import_module("tourist_flow.venues").location_info)
    except Exception as exc:  # noqa: BLE001 - any import-time failure -> next option
        errors.append(f"tourist_flow.venues: {exc!r}")
    for candidate in (REPO_ROOT / "tourist_flow" / "venues.py", REPO_ROOT / "settings.py"):
        if not candidate.exists():
            errors.append(f"{candidate}: not found")
            continue
        try:
            spec = importlib.util.spec_from_file_location(f"_tfo_{candidate.stem}", candidate)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return dict(module.location_info)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{candidate}: {exc!r}")
    raise ImportError("could not load location_info: " + "; ".join(errors))


def _haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def _travel_minutes(km):
    """Walk short hops, take a tram / train for longer ones."""
    return np.where(km <= 2.5, 6 + 11 * km, np.minimum(20 + 3.5 * km, 90))


class _World:
    """All static look-up tables for one simulation period."""

    def __init__(self, location_info: dict, start: pd.Timestamp, end: pd.Timestamp,
                 rng: np.random.Generator):
        missing = sorted(set(location_info) - set(VENUES))
        extra = sorted(set(VENUES) - set(location_info))
        if missing or extra:
            raise ValueError(
                "venue list mismatch between location_info and the VENUES table in "
                f"{Path(__file__).name}: not in VENUES={missing}, not in location_info={extra}"
            )
        self.names = sorted(VENUES)  # fixed order, independent of dict ordering
        n = self.n = len(self.names)
        self.raw_names = np.array([name.replace(" ", "_") for name in self.names], dtype=object)
        self.districts = np.array([VENUES[name]["district"] for name in self.names], dtype=object)
        specs = [{**PROFILES[VENUES[name]["profile"]], **VENUES[name]} for name in self.names]
        lat = np.array([location_info[name]["coords"][0] for name in self.names], dtype=float)
        lon = np.array([location_info[name]["coords"][1] for name in self.names], dtype=float)
        outdoor = np.array([location_info[name]["type"] == "Outdoor" for name in self.names])
        self.lat, self.lon = lat, lon

        self.dates = pd.date_range(start, end, freq="D")
        self.n_days = len(self.dates)
        months = self.dates.month.values - 1
        dows = self.dates.dayofweek.values
        self.months, self.dows = months, dows

        # geography
        dist = _haversine_km(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
        self.decay = DECAY_FLOOR + (1 - DECAY_FLOOR) * np.exp(-dist / DECAY_KM)
        np.fill_diagonal(self.decay, 0.0)  # never the same venue twice in a row
        self.travel = np.rint(_travel_minutes(dist)).astype(np.int64)
        d_cs = _haversine_km(CENTRAL_STATION[0], CENTRAL_STATION[1], lat, lon)
        self.decay_cs = DECAY_FLOOR + (1 - DECAY_FLOOR) * np.exp(-d_cs / DECAY_KM)
        self.travel_cs = np.rint(_travel_minutes(d_cs)).astype(np.int64)

        regions = [spec["region"] for spec in specs]
        self.region_names = ["city"] + list(TRIP_REGIONS)
        self.region_mask = {r: np.array([reg == r for reg in regions], dtype=float)
                            for r in self.region_names}
        self.trip_region_p = np.array([TRIP_REGIONS[r] for r in TRIP_REGIONS])

        groups = sorted({spec.get("group") for spec in specs if spec.get("group")})
        self.group_of = np.array([groups.index(spec["group"]) if spec.get("group") else -1
                                  for spec in specs])
        self.group_masks = [(self.group_of == g) for g in range(len(groups))]

        # persona x venue base weight
        weight = np.array([spec["weight"] for spec in specs])
        self.persona_names = list(PERSONAS)
        self.persona_p = np.array([PERSONAS[p][0] for p in self.persona_names])
        self.persona_weight = np.empty((len(self.persona_names), n))
        for i, persona in enumerate(self.persona_names):
            taste = PERSONAS[persona][1]
            mult = [np.exp(np.mean([np.log(taste.get(t, 1.0)) for t in spec["themes"]]))
                    for spec in specs]
            self.persona_weight[i] = weight * np.array(mult)

        # time-of-day tables: minute of arrival -> minute of scan (or 1440 = impossible)
        minutes = np.arange(1440)
        self.scan_at = np.full((n, 1440), 1440, dtype=np.int64)
        self.shape_w = np.zeros((n, 1441))
        self.timed = np.zeros(n, dtype=bool)
        self.dwell = np.array([spec["dwell"] for spec in specs], dtype=float)
        for i, spec in enumerate(specs):
            shape = sum(w * np.exp(-0.5 * ((minutes / 60 - mu) / sd) ** 2)
                        for mu, sd, w in spec["shape"])
            if spec.get("slots"):
                self.timed[i] = True
                slots = np.array(sorted(spec["slots"]))
                nxt = np.searchsorted(slots, minutes + 1)  # be there >= 1 minute early
                ok = nxt < len(slots)
                slot = np.where(ok, slots[np.minimum(nxt, len(slots) - 1)], 1440)
                ok &= (slot - minutes) <= spec["max_wait"]
                self.scan_at[i] = np.where(ok, slot, 1440)
                window = np.zeros(1440, dtype=bool)
                window[slots] = True
            else:
                opens = _hm(spec["open"])
                last = _hm(spec["close"]) - spec["last_entry"]
                window = (minutes >= opens) & (minutes <= last)
                queue = (minutes >= opens - PRE_OPENING_QUEUE_MIN) & (minutes < opens)
                self.scan_at[i] = np.where(window, minutes, np.where(queue, opens, 1440))
            peak = shape[window].max()
            self.shape_w[i, :1440] = np.where(
                window, SHAPE_FLOOR + (1 - SHAPE_FLOOR) * shape / peak, 0.0)
        self.venue_index = np.arange(n)

        # day x venue multiplier: availability, closed weekdays, season, weather
        wet = rng.random(self.n_days) < np.array(WET_DAY_PROB)[months]
        day_w = np.ones((self.n_days, n))
        for i, spec in enumerate(specs):
            if outdoor[i]:
                season = np.array(OUTDOOR_SEASON)[months] ** spec.get("season_exp", 1.0)
                weather = np.where(wet, WET_OUTDOOR_FACTOR ** spec.get("season_exp", 1.0), 1.0)
            else:
                season = np.array(INDOOR_SEASON)[months]
                weather = np.where(wet, WET_INDOOR_FACTOR, 1.0)
            col = season * weather
            if spec.get("closed"):
                col = col * ~np.isin(dows, spec["closed"])
            if spec.get("months"):
                col = col * np.isin(months + 1, spec["months"])
            if spec.get("avail"):
                is_open = np.zeros(self.n_days, dtype=bool)
                for first, last in spec["avail"]:
                    lo = pd.Timestamp(first) if first else pd.Timestamp.min
                    hi = pd.Timestamp(last) if last else pd.Timestamp.max
                    is_open |= (self.dates >= lo) & (self.dates <= hi)
                col = col * is_open
            day_w[:, i] = col
        self.day_w = day_w

        # card purchase weight per day
        w = np.array(MONTH_FACTOR)[months] * np.array(DOW_FACTOR)[dows]
        w = w * np.array([YEAR_FACTOR.get(y, 1.0) for y in self.dates.year])
        for first, last, factor in DATE_FACTORS:
            w = np.where((self.dates >= first) & (self.dates <= last), w * factor, w)
        self.purchase_p = w / w.sum()

        ramp0, ramp1 = pd.Timestamp(DIGITAL_RAMP[0]), pd.Timestamp(DIGITAL_RAMP[1])
        frac = np.clip((self.dates - ramp0) / (ramp1 - ramp0), 0, 1)
        self.digital_p = DIGITAL_SHARE_START + (DIGITAL_SHARE_END - DIGITAL_SHARE_START) * frac


def _pick(weights: np.ndarray, rng: np.random.Generator) -> int:
    """Draw one index proportionally to ``weights``; -1 if all weights are zero."""
    cum = np.cumsum(weights)
    total = cum[-1]
    if not total > 0:
        return -1
    return int(min(np.searchsorted(cum, rng.random() * total, side="right"), len(cum) - 1))


def _simulate_card(world: _World, rng: np.random.Generator, day0: int, hours: int,
                   persona: int, pace: int, anchor_decay: np.ndarray) -> list[tuple[int, int]]:
    """Simulate one card. Returns [(absolute minute since period start, venue index), ...]."""
    scans: list[tuple[int, int]] = []
    visited = np.ones(world.n)  # multiplicative mask: 0 = already visited on this card
    base = world.persona_weight[persona]
    idx = world.venue_index
    expiry_abs = None
    trip_regions_done: set[str] = set()
    pace_p = PACES[pace][1]

    for k in range(hours // 24 + 1):
        day = day0 + k
        if day >= world.n_days:
            break
        if k > 0 and rng.random() < P_SKIP_DAY:
            continue
        month = world.months[day]

        if k == 0 and rng.random() >= FIRST_DAY_MORNING_SHARE:
            t_free = int(rng.integers(ARRIVAL_START[0], ARRIVAL_START[1]))
            morning = False
        else:
            mean, sd, lo, hi = MORNING_START
            t_free = int(np.clip(rng.normal(mean, sd), lo, hi))
            morning = True

        limit = 1439 if expiry_abs is None else min(1439, expiry_abs - day * 1440 - 1)
        if limit < t_free:
            break  # the card expires before this day really starts

        target = int(VISITS_PER_DAY[_pick(np.asarray(pace_p), rng)])
        if rng.random() < EVENING_SHARE_BY_MONTH[month]:
            day_end = rng.normal(*DAY_END_EVENING)
        else:
            day_end = rng.normal(*DAY_END_NORMAL)
        day_w = base * world.day_w[day] * visited

        # day trip out of town?
        region = "city"
        p_trip = TRIP_PROB_BY_KAARTDUUR[hours] * TRIP_SEASON[month]
        if world.persona_names[persona] == "explorer":
            p_trip *= EXPLORER_TRIP_FACTOR
        if morning and rng.random() < p_trip:
            p_region = np.array([
                0.0 if r in trip_regions_done or not (day_w * world.region_mask[r]).any() else p
                for r, p in TRIP_REGIONS.items()])
            choice = _pick(p_region, rng)
            if choice >= 0:
                region = list(TRIP_REGIONS)[choice]
                trip_regions_done.add(region)
                t_free += int(rng.integers(TRIP_OUTBOUND_MIN[0], TRIP_OUTBOUND_MIN[1] + 1))

        prev = -1  # -1: start of the day, -2: back from a day trip (at Central Station)
        lunched = False
        n_today = 0
        while n_today < target and t_free <= day_end:
            if prev == -1:
                arrive = np.full(world.n, min(t_free, 1439))
                geo = anchor_decay if region == "city" else 1.0
            elif prev == -2:
                arrive = np.minimum(t_free + world.travel_cs, 1439)
                geo = world.decay_cs
            else:
                arrive = np.minimum(t_free + world.travel[prev] + int(rng.integers(0, 9)), 1439)
                geo = world.decay[prev]
            scan_base = world.scan_at[idx, arrive]
            w = day_w * world.region_mask[region] * geo * world.shape_w[idx, scan_base]
            w = w * (scan_base <= min(limit, day_end + 20))
            v = _pick(w, rng)
            if v < 0:
                if region != "city":
                    v = -9  # nothing (left) to do out of town
                else:
                    break
            if v >= 0:
                if world.timed[v]:
                    scan = max(int(arrive[v]), int(scan_base[v]) - int(rng.integers(1, 13)))
                    leave = int(scan_base[v])
                elif scan_base[v] > arrive[v]:  # queued before opening
                    scan = leave = int(scan_base[v]) + int(rng.integers(0, 6))
                else:
                    scan = leave = int(scan_base[v])
                scans.append((day * 1440 + scan, v))
                if expiry_abs is None:
                    expiry_abs = day * 1440 + scan + hours * 60
                    limit = min(1439, expiry_abs - day * 1440 - 1)
                n_today += 1
                visited[v] = 0.0
                day_w[v] = 0.0
                g = world.group_of[v]
                if g >= 0:
                    day_w[world.group_masks[g]] *= SAME_GROUP_PENALTY
                    visited[world.group_masks[g]] *= SAME_GROUP_PENALTY
                lo, hi = world.dwell[v]
                t_free = leave + int(rng.uniform(lo, hi)) + int(rng.gamma(*SLACK_GAMMA))
                if (not lunched and LUNCH_WINDOW[0] <= t_free <= LUNCH_WINDOW[1]
                        and rng.random() < LUNCH_PROB):
                    t_free += int(rng.integers(LUNCH_MINUTES[0], LUNCH_MINUTES[1] + 1))
                    lunched = True
                prev = v
            if region != "city" and (v < 0 or rng.random() < TRIP_STOP_PROB):
                if rng.random() >= TRIP_RETURN_PROB:
                    break
                region, prev = "city", -2
                t_free += int(rng.integers(TRIP_RETURN_MIN[0], TRIP_RETURN_MIN[1] + 1))
    return scans


def _make_ids(digital: np.ndarray, rng: np.random.Generator) -> list[str]:
    ids: list[str] = []
    seen: set[str] = set()
    for is_digital in digital:
        while True:
            if is_digital:
                body = ALNUM[rng.integers(0, len(ALNUM), DIGITAL_ID_LEN - len(DIGITAL_ID_PREFIX))]
                card_id = DIGITAL_ID_PREFIX + "".join(body)
            else:
                body = HEX[rng.integers(0, len(HEX), PHYSICAL_ID_LEN - len(PHYSICAL_ID_PREFIX))]
                card_id = PHYSICAL_ID_PREFIX + "".join(body)
            if card_id not in seen:
                seen.add(card_id)
                ids.append(card_id)
                break
    return ids


def generate(n_cards: int = DEFAULT_CARDS, seed: int = DEFAULT_SEED,
             start: str = DEFAULT_START, end: str = DEFAULT_END, *,
             quirks: bool = True, location_info: dict | None = None) -> pd.DataFrame:
    """Simulate ``n_cards`` City Card holders and return their scans in the raw schema.

    The returned frame has exactly the columns and dtypes that
    ``pd.read_csv`` gives for the raw file: ``CCID_UPPER`` (str), ``LOCATIE``
    (str, underscores instead of spaces), ``KAARTDUUR`` (int64), ``DATUM``
    (str ``YYYY-MM-DD HH:MM:SS.fff``), ``DIGITALCARD`` (int64 0/1) and
    ``STADSDEEL`` (str); rows are sorted by card and then by timestamp.

    Parameters
    ----------
    n_cards : number of distinct cards (every card has at least one scan).
    seed : seed of the random generator; same arguments -> identical frame.
    start, end : first and last calendar day (inclusive) of the scans.
    quirks : inject the documented data-quality quirks (duplicates, date-only
        timestamps, out-of-hours scans). Use ``False`` for clean test fixtures.
    location_info : venue master data; defaults to the project's own.
    """
    if n_cards < 1:
        raise ValueError("n_cards must be >= 1")
    start_ts, end_ts = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    if end_ts < start_ts:
        raise ValueError("end must not be before start")
    rng = np.random.default_rng(seed)
    world = _World(location_info or load_location_info(), start_ts, end_ts, rng)

    # ---- card-level attributes --------------------------------------------- #
    day0 = rng.choice(world.n_days, size=n_cards, p=world.purchase_p)
    durations = np.array(list(KAARTDUUR_SHARES))
    hours = rng.choice(durations, size=n_cards, p=list(KAARTDUUR_SHARES.values()))
    digital = (rng.random(n_cards) < world.digital_p[day0]).astype(np.int64)
    persona = rng.choice(len(world.persona_p), size=n_cards, p=world.persona_p)
    pace = rng.choice(len(PACES), size=n_cards, p=[share for share, _ in PACES])
    hotel_lat = rng.normal(HOTEL_CENTRE[0], HOTEL_SD_DEG[0], n_cards)
    hotel_lon = rng.normal(HOTEL_CENTRE[1], HOTEL_SD_DEG[1], n_cards)
    ids = _make_ids(digital, rng)

    # ---- simulate each card ------------------------------------------------- #
    card_idx: list[int] = []
    abs_minute: list[int] = []
    venue: list[int] = []
    for c in range(n_cards):
        d_hotel = _haversine_km(hotel_lat[c], hotel_lon[c], world.lat, world.lon)
        anchor = ANCHOR_FLOOR + (1 - ANCHOR_FLOOR) * np.exp(-d_hotel / ANCHOR_KM)
        scans: list[tuple[int, int]] = []
        while not scans:  # a card only exists in the data once it has been scanned
            scans = _simulate_card(world, rng, int(day0[c]), int(hours[c]), int(persona[c]),
                                   int(pace[c]), anchor)
        for minute, v in scans:
            card_idx.append(c)
            abs_minute.append(minute)
            venue.append(v)

    card_arr = np.array(card_idx)
    minute_arr = np.array(abs_minute, dtype=np.int64)
    venue_arr = np.array(venue)
    n_rows = len(card_arr)
    second = rng.integers(0, 60, n_rows)
    millis = np.rint(rng.integers(0, 300, n_rows) * 10 / 3).astype(np.int64)  # 1/300 s clock ticks

    # ---- deliberate data-quality quirks ------------------------------------- #
    if quirks:
        order = rng.permutation(n_rows)
        n_date_only = min(max(1, round(n_rows * QUIRK_DATE_ONLY_RATE)), n_rows // 3)
        n_night = min(max(1, round(n_rows * QUIRK_OUT_OF_HOURS_RATE)), n_rows // 3)
        n_dup = min(max(1, round(n_rows * QUIRK_DUPLICATE_RATE)), n_rows // 3)
        date_only = order[:n_date_only]
        night = order[n_date_only:n_date_only + n_night]
        dup = order[n_date_only + n_night:n_date_only + n_night + n_dup]
        day_start = (minute_arr // 1440) * 1440
        minute_arr[date_only] = day_start[date_only]
        second[date_only] = 0
        millis[date_only] = 0
        window = rng.integers(0, len(OUT_OF_HOURS_WINDOWS), len(night))
        lo = np.array([w[0] for w in OUT_OF_HOURS_WINDOWS])[window]
        hi = np.array([w[1] for w in OUT_OF_HOURS_WINDOWS])[window]
        minute_arr[night] = day_start[night] + rng.integers(lo, hi + 1)
        keep = np.concatenate([np.arange(n_rows), dup])
        card_arr, minute_arr, venue_arr = card_arr[keep], minute_arr[keep], venue_arr[keep]
        second, millis = second[keep], millis[keep]

    # ---- raw formatting ------------------------------------------------------ #
    stamp = start_ts + pd.to_timedelta(minute_arr * 60 + second, unit="s")
    datum = pd.Series(stamp).dt.strftime("%Y-%m-%d %H:%M:%S") + "." + pd.Series(millis).map("{:03d}".format)
    frame = pd.DataFrame({
        "CCID_UPPER": np.array(ids, dtype=object)[card_arr],
        "LOCATIE": world.raw_names[venue_arr],
        "KAARTDUUR": hours[card_arr].astype(np.int64),
        "DATUM": datum.to_numpy(dtype=object),
        "DIGITALCARD": digital[card_arr].astype(np.int64),
        "STADSDEEL": world.districts[venue_arr],
    })[COLUMNS]
    return frame.sort_values(["CCID_UPPER", "DATUM"], kind="stable").reset_index(drop=True)


def write_csv(frame: pd.DataFrame, path: str | Path) -> Path:
    """Write ``frame`` exactly like the raw export: UTF-8 with BOM, LF line ends."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame[COLUMNS].to_csv(path, index=False, encoding=FILE_ENCODING, lineterminator=LINE_TERMINATOR)
    return path


def sha256_of(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate the SYNTHETIC City Card sample dataset (not derived from real data).")
    parser.add_argument("--cards", type=int, default=DEFAULT_CARDS, help="number of simulated cards")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="random seed")
    parser.add_argument("--start", default=DEFAULT_START, help="first day, YYYY-MM-DD")
    parser.add_argument("--end", default=DEFAULT_END, help="last day, YYYY-MM-DD")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output CSV path")
    parser.add_argument("--no-quirks", action="store_true",
                        help="do not inject duplicates / date-only / out-of-hours rows")
    args = parser.parse_args(argv)

    frame = generate(args.cards, args.seed, args.start, args.end, quirks=not args.no_quirks)
    path = write_csv(frame, args.out)
    years = frame["DATUM"].str[:4].value_counts().sort_index()
    print(f"wrote {path}")
    print(f"  rows={len(frame):,}  cards={frame['CCID_UPPER'].nunique():,}  "
          f"venues={frame['LOCATIE'].nunique()}  size={path.stat().st_size / 1e6:.2f} MB")
    print(f"  dates {frame['DATUM'].min()[:10]} .. {frame['DATUM'].max()[:10]}  "
          + "  ".join(f"{year}: {count:,}" for year, count in years.items()))
    print(f"  sha256={sha256_of(path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
