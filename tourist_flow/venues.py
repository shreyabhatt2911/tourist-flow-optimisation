"""Venue reference data: ``location_info``, read from ``venues.csv``, plus name normalisation.

``location_info`` maps a *normalised* venue name to its coordinates, indoor/outdoor type,
district, region, category and typical opening hours. ``close_hour`` is exclusive: a venue with
hours 10-17 is open from 10:00 up to 17:00. The raw City Card export uses underscores instead of
spaces (``Van_Gogh_museum``); :func:`normalize_location_name` is the one place that converts them.
"""

from __future__ import annotations

import csv
from pathlib import Path

DEFAULT_VENUE_TYPE = "Indoor"  # venues missing from ``location_info`` are treated as indoor

VENUES_CSV = Path(__file__).with_name("venues.csv")

# Amsterdam's seven city districts (stadsdelen).
DISTRICT_NAMES = ["Centrum", "Noord", "West", "Zuid", "Oost", "Nieuw-West", "Zuidoost"]
OUTSIDE_AMSTERDAM = "Outside Amsterdam"
AMSTERDAM_REGION = "Amsterdam"
CATEGORIES = (
    "museum",
    "canal_cruise",
    "bike_rental",
    "tour",
    "ferry",
    "attraction",
    "tasting",
    "zoo_garden",
    "church",
    "other",
)
HOURS_SOURCES = ("official", "category_default", "data")


def _optional_hour(text: str) -> int | None:
    return int(text) if text else None


def _load_location_info(path: Path = VENUES_CSV) -> dict[str, dict]:
    """Read the venue table into ``{name: {"coords": [lat, lon], "type": ..., ...}}``."""
    with path.open(encoding="utf-8", newline="") as handle:
        return {
            row["name"]: {
                "coords": [float(row["lat"]), float(row["lon"])],
                "type": row["type"],
                "coord_verified": row["coord_verified"] == "true",
                "district": row["district"],
                "region": row["region"],
                "category": row["category"],
                "fixed_location": row["fixed_location"] == "true",
                "open_hour": _optional_hour(row["open_hour"]),
                "close_hour": _optional_hour(row["close_hour"]),
                "hours_source": row["hours_source"],
            }
            for row in csv.DictReader(handle)
        }


location_info = _load_location_info()


def normalize_location_name(name: str) -> str:
    """Convert a raw LOCATIE value to the name used throughout the project.

    Underscores become spaces and surrounding whitespace is stripped. Runs of spaces are kept
    on purpose (``Rent__Event_Volendam`` -> ``Rent  Event Volendam``) because the keys of
    ``location_info`` contain them.
    """
    return name.replace("_", " ").strip()


def venue_coords(name: str) -> tuple[float, float] | None:
    """``(lat, lon)`` of a venue, or ``None`` when it is not in ``location_info``."""
    info = location_info.get(name)
    if info is None:
        return None
    lat, lon = info["coords"]
    return float(lat), float(lon)


def venue_area(name: str) -> str | None:
    """District of an Amsterdam venue, region of any other venue, ``None`` when unknown."""
    info = location_info.get(name)
    if info is None:
        return None
    return info["region"] if info["district"] == OUTSIDE_AMSTERDAM else info["district"]


def venue_type(name: str) -> str:
    """``"Indoor"`` or ``"Outdoor"``; unknown venues default to ``DEFAULT_VENUE_TYPE``."""
    info = location_info.get(name)
    return info["type"] if info is not None else DEFAULT_VENUE_TYPE