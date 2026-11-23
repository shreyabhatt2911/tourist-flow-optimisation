"""Settings and constants for the tourist-flow recommender.

Settings are looked up in this order (first hit wins):

1. real environment variables,
2. a ``.env`` file (``$TFO_ENV_FILE`` if set, else ``./.env``, else ``<repo>/.env``),
3. Streamlit secrets (only when the app is running under Streamlit).

Recognised settings
-------------------
``TFO_DATA_PATH``
    City Card visits CSV. Falls back to the bundled sample, ``data/sample/citycard_sample.csv``.
``KNMI_API_KEY`` or ``KNMI_API_KEY_FILE``
    KNMI Open Data key (or a file containing it). Without it weather uses a neutral fallback.
``GOOGLE_MAPS_API_KEY`` or ``GOOGLE_MAPS_API_KEY_FILE``
    Google Maps JavaScript key (or a file containing it). Without it the Google map engine is disabled.

Nothing in this module does I/O at import time.
"""

from __future__ import annotations

import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- paths
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = REPO_ROOT / "data" / "sample" / "citycard_sample.csv"

# Key files the project used before settings were centralised. Still honoured (last resort)
# so existing local set-ups keep working; all of them match the ``*key*.txt`` git-ignore rule.
_LEGACY_KEY_FILES = {
    "KNMI_API_KEY": ("knmi-key.txt", "knmi_key.txt"),
    "GOOGLE_MAPS_API_KEY": ("google-key.txt", "google_key.txt"),
}

# --------------------------------------------------------------------------- time
TIMEZONE = "Europe/Amsterdam"

# --------------------------------------------------------------------------- data
REQUIRED_COLUMNS = ("CCID_UPPER", "LOCATIE", "KAARTDUUR", "DATUM", "STADSDEEL")
MIN_VALID_DATE = "2022-04-01"  # earlier rows are distorted by COVID and dropped on load
MIN_TRANSITION_GAP_MIN = 5  # scans closer together than this are not a move between venues
MAX_TRANSITION_GAP_H = 4  # scans further apart than this are not one continuous outing
ACTIVE_WINDOW_DAYS = 30  # a venue is active on a date if it has a scan in this many days up to that date
MIN_OPEN_HOUR_SHARE = 0.02  # an hour holding this share of a venue's scans counts as open (adds to table hours)
CARD_REUSE_MARGIN_H = 24  # a gap longer than the card's validity plus this means the id was reused
PRESSURE_CAP = 3.0  # district x hour relative pressure is clipped to [0, PRESSURE_CAP]

# --------------------------------------------------------------------------- recommender defaults
#: Hard distance cap (km, great-circle) per travel mode. Unknown modes use ``DEFAULT_DISTANCE_CAP_KM``.
DISTANCE_CAPS_KM = {"walk": 2.0, "bike": 5.0, "transit": 10.0}
DEFAULT_DISTANCE_CAP_KM = 2.0
#: Venues further away than this (km) are reached one hour after the request.
NEXT_HOUR_ARRIVAL_KM = 3.0
#: Travel mode -> Google Maps ``travelmode`` value.
GOOGLE_TRAVEL_MODES = {"walk": "walking", "bike": "bicycling", "transit": "transit"}

#: Default weights of ``recommend`` (see ``tourist_flow.recommend.recommend`` for their meaning).
DEFAULT_WEIGHTS = {
    "w_rel": 0.6,
    "w_nov": 0.2,
    "w_time": 0.2,
    "w_weather": 0.2,
    "w_dist": 0.0,
    "w_pop": 0.25,
    "w_load": 0.15,
    "w_pressure": 0.20,
    "w_cap": 0.60,
    "w_dcap": 0.10,
}
DEFAULT_K = 5
DEFAULT_DIVERSITY_LAMBDA = 0.7
DEFAULT_TOP_PCT = 0.10  # hard filter: drop the top 10% most visited venues
DEFAULT_CAP_MIN = 5
DEFAULT_CAP_SCALE = 30
RELEVANCE_ALPHA = 0.6  # share of direct transitions (vs. similarity) in the hybrid relevance

# --------------------------------------------------------------------------- weather
KNMI_DATASET = "10-minute-in-situ-meteorological-observations"
KNMI_DATASET_VERSION = "1.0"
KNMI_BASE_URL = "https://api.dataplatform.knmi.nl/open-data/v1"
KNMI_TIMEOUT_S = 10.0
WEATHER_MAX_AGE_MINUTES = 90  # older observations are not presented as "live"
WEATHER_MAX_STATION_KM = 60.0  # ignore stations further away than this
WEATHER_CACHE_TTL_S = 600
SUNNY_MIN_MINUTES = 5.0  # KNMI ``ss`` = minutes of sunshine in the 10-minute interval (0-10)
#: Reference point for the city-wide weather summary (Rijksmuseum).
CITY_CENTER = (52.359997, 4.885219)


# --------------------------------------------------------------------------- settings lookup
def _parse_env_file(path: Path) -> dict[str, str]:
    """Parse a minimal ``KEY=value`` file (comments, blank lines and optional quotes supported)."""
    values: dict[str, str] = {}
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return values
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):]
        key, value = line.split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key.strip()] = value
    return values


def _env_file_candidates() -> list[Path]:
    explicit = os.environ.get("TFO_ENV_FILE")
    if explicit:
        return [Path(explicit).expanduser()]
    return [Path.cwd() / ".env", REPO_ROOT / ".env"]


def _from_env_files(name: str) -> str | None:
    for path in _env_file_candidates():
        value = _parse_env_file(path).get(name)
        if value:
            return value
    return None


def _from_streamlit_secrets(name: str) -> str | None:
    # Only consult secrets when Streamlit is already loaded: never import it from library code.
    st = sys.modules.get("streamlit")
    if st is None:
        return None
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:  # no secrets.toml, or not running under `streamlit run`
        return None
    return None


def get_setting(name: str, default: str | None = None) -> str | None:
    """Return a setting from the environment, a ``.env`` file or Streamlit secrets."""
    value = os.environ.get(name) or _from_env_files(name) or _from_streamlit_secrets(name)
    return value if value else default


def get_data_path() -> Path:
    """Path of the visits CSV (``TFO_DATA_PATH``, else the bundled sample dataset)."""
    configured = get_setting("TFO_DATA_PATH")
    return Path(configured).expanduser() if configured else DEFAULT_DATA_PATH


def _read_key_file(path: Path) -> str | None:
    try:
        content = path.expanduser().read_text(encoding="utf-8").strip()
    except OSError as exc:
        logger.warning("Could not read key file %s: %s", path, exc.strerror or exc)
        return None
    return content or None


def _get_api_key(name: str) -> str | None:
    """Resolve ``<name>`` directly, via ``<name>_FILE``, or from a legacy key file in the repo root."""
    direct = get_setting(name)
    if direct:
        return direct.strip()
    key_file = get_setting(f"{name}_FILE")
    if key_file:
        return _read_key_file(Path(key_file))
    for legacy in _LEGACY_KEY_FILES.get(name, ()):
        for folder in (Path.cwd(), REPO_ROOT):
            candidate = folder / legacy
            if candidate.is_file():
                return _read_key_file(candidate)
    return None


def get_knmi_api_key() -> str | None:
    """KNMI Open Data API key, or ``None`` when not configured (weather then uses the fallback)."""
    return _get_api_key("KNMI_API_KEY")


def get_google_maps_api_key() -> str | None:
    """Google Maps JavaScript API key, or ``None`` when not configured."""
    return _get_api_key("GOOGLE_MAPS_API_KEY")


def now_local() -> datetime:
    """Current time in the city's timezone (not the server's)."""
    return datetime.now(ZoneInfo(TIMEZONE))
