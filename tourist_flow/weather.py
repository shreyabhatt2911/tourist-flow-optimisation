"""Weather: live KNMI observations and weather-based venue scoring.

Two independent halves:

* **Scoring** (pure): :func:`compute_weather_score` rates how well an indoor / outdoor venue
  suits a weather situation; the ``classify_*`` helpers give display labels.
* **KNMI client** (network): :func:`fetch_latest_observations` downloads the most recent
  10-minute observation file and :func:`weather_at` reads the weather for a coordinate from
  it. :func:`get_live_weather` combines both and never raises — on any problem it returns the
  neutral :func:`fallback_weather` with ``source == "fallback"``.

A *weather dict* has the keys ``Temperature_C``, ``Rain_mm`` (rain in the last hour),
``Wind_kmh``, ``Visibility_m``, ``Gust_kmh`` and ``Is_Sunny``. Dicts produced by this module
also carry ``source`` (``"live"`` or ``"fallback"``) and, for live data, ``observed_at``,
``age_minutes``, ``KNMI_Station`` and ``stations`` (which station supplied which value).
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np
import requests

from . import config
from .geo import haversine_km

logger = logging.getLogger(__name__)

SOURCE_LIVE = "live"
SOURCE_FALLBACK = "fallback"

#: Neutral conditions used when no observation is available (mild, dry, calm, overcast).
NEUTRAL_WEATHER = {
    "Temperature_C": 15.0,
    "Rain_mm": 0.0,
    "Wind_kmh": 3.0,
    "Visibility_m": 10000.0,
    "Gust_kmh": 3.0,
    "Is_Sunny": False,
}

WINDY_KMH = 24.0  # Beaufort: above a moderate breeze
RAINING_MM = 0.1
UNKNOWN_LEVEL = "Unknown"


# =========================================================================== scoring
def _is_missing(value) -> bool:
    return value is None or (isinstance(value, (float, np.floating)) and math.isnan(value))


def normalize_weather(weather: Mapping | None) -> dict:
    """Return a complete weather dict; missing, ``None`` or NaN values get neutral defaults.

    ``None`` means "no weather information" and yields :data:`NEUTRAL_WEATHER`. A missing gust
    defaults to the wind speed. Extra keys (``source``, ``observed_at`` ...) are passed through.
    """
    result = dict(weather or {})
    for key in ("Temperature_C", "Rain_mm", "Wind_kmh", "Visibility_m"):
        if _is_missing(result.get(key)):
            result[key] = NEUTRAL_WEATHER[key]
    if _is_missing(result.get("Gust_kmh")):
        result["Gust_kmh"] = result["Wind_kmh"]
    result["Is_Sunny"] = bool(result.get("Is_Sunny") or False)
    return result


def classify_rain(rain_mm: float) -> str:
    if _is_missing(rain_mm):
        return UNKNOWN_LEVEL
    if rain_mm == 0:
        return "No Rain"
    if rain_mm < 2:
        return "Light Rain"
    if rain_mm < 10:
        return "Moderate Rain"
    return "Heavy Rain"


def classify_wind(wind_kmh: float) -> str:
    if _is_missing(wind_kmh):
        return UNKNOWN_LEVEL
    if wind_kmh < 12:
        return "Calm"
    if wind_kmh < 29:
        return "Windy"
    if wind_kmh < 50:
        return "Strong Wind"
    return "Storm Risk"


def classify_temperature(temp_c: float) -> str:
    if _is_missing(temp_c):
        return UNKNOWN_LEVEL
    if temp_c < 0:
        return "Freezing Cold"
    if temp_c < 8:
        return "Cold"
    if temp_c < 16:
        return "Cool"
    if temp_c < 24:
        return "Comfortable"
    if temp_c < 30:
        return "Warm"
    return "Hot"


def classify_visibility(vis_m: float) -> str:
    """Visibility class based on meteorological standards."""
    if _is_missing(vis_m):
        return UNKNOWN_LEVEL
    if vis_m < 200:
        return "Dense Fog"
    if vis_m < 1000:
        return "Foggy"
    if vis_m < 4000:
        return "Hazy"
    if vis_m < 10000:
        return "Moderate"
    return "Clear"


def classify_gusts(gust_kmh: float) -> str:
    """Wind-gust class based on Beaufort-derived thresholds."""
    if _is_missing(gust_kmh):
        return UNKNOWN_LEVEL
    if gust_kmh < 20:
        return "Calm"
    if gust_kmh < 40:
        return "Gusty"
    if gust_kmh < 60:
        return "Strong Gusts"
    return "Dangerous"


def get_penalties(rain, wind, temp, visibility=10000, gust=None):
    """Raw discomfort penalties in [0, 1]: ``(rain_p, wind_p, temp_p, vis_p, gust_p)``.

    ``rain`` in mm (last hour), ``wind`` / ``gust`` in km/h, ``temp`` in deg C, ``visibility`` in m.
    """
    # Rain — KNMI, Neerslag en verdamping (Klimaat van Nederland 1), 1980
    if rain >= 10:
        rain_p = 1.0
    elif rain >= 0.1:
        rain_p = 0.5
    else:
        rain_p = 0.25

    # Wind — Beaufort scale
    if wind >= 29:
        wind_p = 1.0
    elif wind >= 12:
        wind_p = 0.35
    else:
        wind_p = 0.15

    # Temperature — Koeppen-Geiger Cfb (temperate oceanic) thresholds
    if temp < -3:
        temp_p = 1.0
    elif temp < 10:
        temp_p = 0.6
    elif temp >= 30:
        temp_p = 0.7
    elif temp >= 22:
        temp_p = 0.1
    else:
        temp_p = 0.2

    # Visibility — matters for outdoor navigation and enjoyment
    if visibility < 200:
        vis_p = 1.0
    elif visibility < 1000:
        vis_p = 0.7
    elif visibility < 4000:
        vis_p = 0.3
    else:
        vis_p = 0.0

    # Gusts — sudden gusts are worse than steady wind
    gust_val = gust if gust is not None else wind
    if gust_val >= 60:
        gust_p = 1.0
    elif gust_val >= 40:
        gust_p = 0.6
    elif gust_val >= 20:
        gust_p = 0.2
    else:
        gust_p = 0.0

    return rain_p, wind_p, temp_p, vis_p, gust_p


def get_seasonal_weights(month: int) -> tuple[float, float, float]:
    """``(w_rain, w_wind, w_temp)`` following the Holiday Climate Index (HCI:Urban) logic."""
    if month in (11, 12, 1, 2):
        return 0.35, 0.40, 0.25  # winter: wind chill dominates
    if month in (5, 6, 7, 8):
        return 0.20, 0.20, 0.60  # summer: temperature is the main pull factor
    return 0.45, 0.25, 0.30  # shoulder seasons: rain is the most deterring factor


def compute_weather_score(weather: Mapping, attraction_type: str, month: int) -> float:
    """How well a venue type suits the weather, in [0, 1].

    ``attraction_type`` is ``"indoor"`` or ``"outdoor"`` (anything else is scored as mixed).
    Bad weather raises the score of indoor venues and lowers that of outdoor venues.
    ``weather`` must be complete — pass it through :func:`normalize_weather` first.
    """
    rain = weather["Rain_mm"]
    wind = weather["Wind_kmh"]
    temp = weather["Temperature_C"]
    visibility = weather.get("Visibility_m", 10000)
    gust = weather.get("Gust_kmh", wind)
    is_sunny = weather.get("Is_Sunny", False)

    rain_p, wind_p, temp_p, vis_p, gust_p = get_penalties(rain, wind, temp, visibility, gust)
    w_rain, w_wind, w_temp = get_seasonal_weights(month)

    # Visibility and gusts matter more outdoors; the classic weights share what is left.
    w_vis = 0.15 if attraction_type == "outdoor" else 0.05
    w_gust = 0.10 if attraction_type == "outdoor" else 0.02
    classic_factor = 1.0 - w_vis - w_gust
    w_rain *= classic_factor
    w_wind *= classic_factor
    w_temp *= classic_factor

    total_penalty = (w_rain * rain_p) + (w_wind * wind_p) + (w_temp * temp_p) + (w_vis * vis_p) + (w_gust * gust_p)

    if attraction_type == "indoor":
        # people want to be inside when it is wet / cold / foggy
        return min(1.0, 0.4 + (0.6 * total_penalty))
    if attraction_type == "outdoor":
        sun_bonus = 0.1 if is_sunny else 0.0
        return max(0, min(1.0, (1 - total_penalty) + sun_bonus))
    return 1 - (0.5 * total_penalty)


# =========================================================================== KNMI client
class WeatherUnavailable(RuntimeError):
    """Live weather could not be obtained (no key, network / API problem, unusable file)."""


@dataclass(frozen=True)
class Observations:
    """One KNMI 10-minute observation file: a value per station for each variable of interest."""

    observed_at: datetime
    """End of the 10-minute measurement interval (timezone-aware, UTC)."""
    filename: str
    station_codes: tuple[str, ...]
    station_names: tuple[str, ...]
    lat: np.ndarray
    lon: np.ndarray
    values: dict[str, np.ndarray]
    """KNMI variable name -> per-station values; NaN where the station does not report it."""


#: KNMI variables read from the file (see the dataset's metadata for definitions):
#: ta = air temperature (deg C), tx = max air temperature, R1H = rainfall in the last hour (mm),
#: pr = precipitation duration in the interval (s), ff = mean wind speed (m/s),
#: fx / gff = wind gust (m/s), vv = horizontal visibility (m),
#: ss = sunshine duration within the 10-minute interval (minutes, 0-10).
_KNMI_VARIABLES = ("ta", "tx", "R1H", "pr", "ff", "fx", "gff", "vv", "ss")
_KNMI_EPOCH = datetime(1950, 1, 1, tzinfo=timezone.utc)  # "seconds since 1950-01-01"
_MS_TO_KMH = 3.6


def fallback_weather(reason: str = "") -> dict:
    """Neutral weather flagged as ``source == "fallback"``; ``reason`` says why (for display / logs)."""
    return {**NEUTRAL_WEATHER, "Is_Raining": False, "Is_Windy": False, "source": SOURCE_FALLBACK, "reason": reason}


def _files_url() -> str:
    return (
        f"{config.KNMI_BASE_URL}/datasets/{config.KNMI_DATASET}"
        f"/versions/{config.KNMI_DATASET_VERSION}/files"
    )


def fetch_latest_observations(
    api_key: str | None = None,
    *,
    timeout: float = config.KNMI_TIMEOUT_S,
    session: requests.Session | None = None,
) -> Observations:
    """Download and parse the most recent KNMI 10-minute observation file.

    Three requests, each with ``timeout``: list the newest file, get its temporary download URL,
    download it. The file is parsed in memory (nothing is written to disk).
    Raises :class:`WeatherUnavailable` on any failure; the API key never appears in the message.
    """
    api_key = api_key or config.get_knmi_api_key()
    if not api_key:
        raise WeatherUnavailable("no KNMI API key configured (set KNMI_API_KEY or KNMI_API_KEY_FILE)")

    http = session or requests
    headers = {"Authorization": api_key}
    try:
        listing = http.get(
            _files_url(),
            headers=headers,
            params={"maxKeys": 1, "orderBy": "created", "sorting": "desc"},  # newest file first
            timeout=timeout,
        )
        listing.raise_for_status()
        filename = listing.json()["files"][0]["filename"]

        url_info = http.get(f"{_files_url()}/{filename}/url", headers=headers, timeout=timeout)
        url_info.raise_for_status()
        download_url = url_info.json()["temporaryDownloadUrl"]

        download = http.get(download_url, timeout=timeout)
        download.raise_for_status()
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else "?"
        raise WeatherUnavailable(f"KNMI API answered with HTTP {status}") from exc
    except requests.RequestException as exc:
        raise WeatherUnavailable(f"KNMI API request failed ({type(exc).__name__})") from exc
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise WeatherUnavailable(f"unexpected KNMI API response ({type(exc).__name__})") from exc

    return parse_observations(download.content, filename=filename)


def parse_observations(nc_bytes: bytes, filename: str = "") -> Observations:
    """Parse a KNMI 10-minute observation NetCDF file held in memory."""
    try:
        import netCDF4  # imported lazily: only live weather needs it
    except ImportError as exc:
        raise WeatherUnavailable("the netCDF4 package is not installed") from exc

    try:
        with netCDF4.Dataset(filename or "knmi-observations.nc", memory=nc_bytes) as ds:
            n_stations = len(ds.dimensions["station"])
            seconds = float(np.ma.filled(ds.variables["time"][:].astype(float), np.nan).ravel()[-1])
            observed_at = _KNMI_EPOCH + timedelta(seconds=seconds)

            def per_station(name: str) -> np.ndarray:
                data = np.ma.filled(ds.variables[name][:].astype(float), np.nan)
                return data.reshape(n_stations, -1)[:, -1]  # last time step

            return Observations(
                observed_at=observed_at,
                filename=filename,
                station_codes=tuple(str(code) for code in ds.variables["station"][:]),
                station_names=tuple(str(name) for name in ds.variables["stationname"][:])
                if "stationname" in ds.variables
                else ("",) * n_stations,
                lat=per_station("lat"),
                lon=per_station("lon"),
                values={name: per_station(name) for name in _KNMI_VARIABLES if name in ds.variables},
            )
    except (OSError, KeyError, IndexError, ValueError, OverflowError) as exc:
        raise WeatherUnavailable(f"could not read the KNMI observation file ({type(exc).__name__})") from exc


def _nearest_valid(obs: Observations, distances: np.ndarray, *names: str) -> tuple[float | None, int | None]:
    """Value of the first available variable in ``names`` at the nearest station that reports it.

    Stations further than ``config.WEATHER_MAX_STATION_KM`` are ignored. Returns
    ``(None, None)`` when no station qualifies — a missing value is never returned as NaN.
    """
    for name in names:
        values = obs.values.get(name)
        if values is None:
            continue
        usable = np.isfinite(values) & np.isfinite(distances) & (distances <= config.WEATHER_MAX_STATION_KM)
        if usable.any():
            station = int(np.argmin(np.where(usable, distances, np.inf)))
            return float(values[station]), station
    return None, None


def weather_at(obs: Observations, lat: float, lon: float, *, now: datetime | None = None) -> dict:
    """Weather at a coordinate from an observation file.

    Many KNMI stations report only some variables (e.g. wind but no temperature), so every
    value comes from the nearest station *that has a valid reading for that variable*. A
    variable nobody nearby reports gets its neutral default and is listed under ``missing``.
    Returns :func:`fallback_weather` when the observation is older than
    ``config.WEATHER_MAX_AGE_MINUTES`` or when temperature, rain and wind are all unavailable.
    """
    now = now or datetime.now(timezone.utc)
    age_minutes = (now - obs.observed_at).total_seconds() / 60.0
    if age_minutes > config.WEATHER_MAX_AGE_MINUTES:
        return fallback_weather(f"latest KNMI observation is {age_minutes:.0f} minutes old")

    distances = haversine_km(lat, lon, obs.lat, obs.lon)
    temp, temp_station = _nearest_valid(obs, distances, "ta", "tx")
    rain, rain_station = _nearest_valid(obs, distances, "R1H")
    wind_ms, wind_station = _nearest_valid(obs, distances, "ff")
    if temp is None and rain is None and wind_ms is None:
        return fallback_weather("no KNMI station nearby reports temperature, rain or wind")

    gust_ms, gust_station = _nearest_valid(obs, distances, "fx", "gff")
    visibility, vis_station = _nearest_valid(obs, distances, "vv")
    sunshine_min, sun_station = _nearest_valid(obs, distances, "ss")
    rain_seconds, _ = _nearest_valid(obs, distances, "pr")

    missing = [
        label
        for label, value in (("Temperature_C", temp), ("Rain_mm", rain), ("Wind_kmh", wind_ms),
                             ("Gust_kmh", gust_ms), ("Visibility_m", visibility), ("Is_Sunny", sunshine_min))
        if value is None
    ]

    temp_c = temp if temp is not None else NEUTRAL_WEATHER["Temperature_C"]
    rain_mm = max(rain, 0.0) if rain is not None else NEUTRAL_WEATHER["Rain_mm"]
    wind_kmh = round(wind_ms * _MS_TO_KMH, 2) if wind_ms is not None else NEUTRAL_WEATHER["Wind_kmh"]
    gust_kmh = gust_ms * _MS_TO_KMH if gust_ms is not None else wind_kmh
    visibility_m = visibility if visibility is not None and visibility >= 0 else NEUTRAL_WEATHER["Visibility_m"]

    used = {
        "Temperature_C": temp_station, "Rain_mm": rain_station, "Wind_kmh": wind_station,
        "Gust_kmh": gust_station, "Visibility_m": vis_station, "Is_Sunny": sun_station,
    }
    main_station = next((s for s in (temp_station, wind_station, rain_station) if s is not None), None)

    return {
        "Temperature_C": float(temp_c),
        "Rain_mm": float(rain_mm),
        "Wind_kmh": float(wind_kmh),
        "Visibility_m": float(visibility_m),
        "Gust_kmh": float(gust_kmh),
        "Is_Sunny": sunshine_min is not None and sunshine_min >= config.SUNNY_MIN_MINUTES,
        "Is_Raining": (rain_seconds is not None and rain_seconds > 0) or rain_mm > RAINING_MM,
        "Is_Windy": wind_kmh > WINDY_KMH,
        "source": SOURCE_LIVE,
        "observed_at": obs.observed_at.isoformat(),
        "age_minutes": round(age_minutes, 1),
        "KNMI_Station": obs.station_codes[main_station],
        "KNMI_Station_Name": obs.station_names[main_station],
        "stations": {key: obs.station_codes[s] for key, s in used.items() if s is not None},
        "missing": missing,
    }


def get_live_weather(
    lat: float,
    lon: float,
    *,
    api_key: str | None = None,
    now: datetime | None = None,
) -> dict:
    """Current weather at a coordinate from KNMI. Never raises: problems yield the fallback.

    Each call downloads the latest observation file. Callers that need the weather for several
    places (or on every rerun of a dashboard) should cache :func:`fetch_latest_observations`
    and call :func:`weather_at` instead.
    """
    try:
        observations = fetch_latest_observations(api_key)
    except WeatherUnavailable as exc:
        logger.warning("Live weather unavailable, using neutral fallback: %s", exc)
        return fallback_weather(str(exc))
    return weather_at(observations, lat, lon, now=now)
