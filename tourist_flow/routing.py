"""Google Maps link helpers (no API calls — these only build URLs)."""

from __future__ import annotations

import urllib.parse

from . import config

_DIRECTIONS_URL = "https://www.google.com/maps/dir/?api=1"


def google_travel_mode(travel_mode: str) -> str:
    """Map the recommender's travel mode (walk / bike / transit) to Google's ``travelmode``."""
    return config.GOOGLE_TRAVEL_MODES.get(travel_mode, "walking")


def gmaps_directions_link(origin_lat, origin_lon, dest_lat, dest_lon, mode: str = "walking") -> str:
    """Google Maps directions URL.

    Reference: https://developers.google.com/maps/documentation/urls/get-started#directions-action
    """
    params = {
        "origin": f"{origin_lat},{origin_lon}",
        "destination": f"{dest_lat},{dest_lon}",
        "travelmode": mode,
    }
    return f"{_DIRECTIONS_URL}&{urllib.parse.urlencode(params)}"


def maps_anchor(link: str | None) -> str:
    """HTML anchor for a directions link; empty string when there is no link."""
    return f'<a href="{link}" target="_blank">open in maps</a>' if link else ""
