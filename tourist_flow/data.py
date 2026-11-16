"""Loading the City Card visits and precomputing everything the recommender looks up.

Two steps, both explicit (nothing happens at import time):

* :func:`load_visits` reads the CSV export and is the ONE place where the raw file is
  cleaned (BOM, timestamp parsing, date window, venue-name normalisation).
* :func:`build_city_data` turns the visits into a :class:`CityData`: small per-venue tables
  plus dense arrays, so that a recommendation never has to scan the visits again.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, scoring
from .venues import DEFAULT_VENUE_TYPE, location_info, normalize_location_name


class DataError(Exception):
    """The visits data could not be loaded. The message is safe to show to end users."""


class DataNotFoundError(DataError, FileNotFoundError):
    """The visits CSV does not exist."""


class DataFormatError(DataError, ValueError):
    """The visits CSV exists but is not a usable City Card export."""


def load_visits(path: str | Path | None = None) -> pd.DataFrame:
    """Read and clean the City Card visits CSV.

    ``path`` defaults to :func:`tourist_flow.config.get_data_path` (``TFO_DATA_PATH``, else the
    bundled sample dataset). Returns one row per visit with a parsed ``DATUM``, normalised
    ``LOCATIE`` names (see :func:`tourist_flow.venues.normalize_location_name`) and only rows
    from ``config.MIN_VALID_DATE`` onwards.

    Raises :class:`DataNotFoundError` or :class:`DataFormatError` with a user-friendly message.
    """
    csv_path = Path(path).expanduser() if path is not None else config.get_data_path()
    if not csv_path.is_file():
        raise DataNotFoundError(
            f"Visit data not found at '{csv_path}'. Set TFO_DATA_PATH (environment variable, "
            f".env file or Streamlit secret) to your City Card CSV export, or generate the "
            f"sample dataset at '{config.DEFAULT_DATA_PATH}'."
        )

    try:
        visits = pd.read_csv(csv_path, encoding="utf-8-sig")  # the export starts with a UTF-8 BOM
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        raise DataFormatError(f"Could not read '{csv_path}' as a CSV file: {exc}") from exc

    missing = [col for col in config.REQUIRED_COLUMNS if col not in visits.columns]
    if missing:
        raise DataFormatError(
            f"'{csv_path}' is missing the column(s) {', '.join(missing)}. "
            f"Expected a City Card export with at least: {', '.join(config.REQUIRED_COLUMNS)}."
        )

    try:
        visits["DATUM"] = pd.to_datetime(visits["DATUM"])
    except (ValueError, TypeError) as exc:
        raise DataFormatError(f"Column DATUM of '{csv_path}' contains unreadable timestamps: {exc}") from exc

    # Normalise each distinct raw name once instead of running string ops over every row.
    names = {raw: normalize_location_name(raw) for raw in visits["LOCATIE"].dropna().unique()}
    visits["LOCATIE"] = visits["LOCATIE"].map(names)

    keep = (visits["DATUM"] >= config.MIN_VALID_DATE) & visits["LOCATIE"].notna()
    return visits[keep].reset_index(drop=True)


@dataclass(frozen=True, eq=False)
class CityData:
    """Everything the recommender, the dashboard and the simulation look up.

    Built once by :func:`build_city_data` and treated as read-only afterwards. The tables are
    small (one row per venue, venue x hour, or venue pair); the ``*_matrix`` / per-venue arrays
    are aligned with :attr:`locations` and exist so that ``recommend`` runs in about a
    millisecond.
    """

    visits: pd.DataFrame
    """Cleaned visits as returned by :func:`load_visits`."""
    locations: tuple[str, ...]
    """Venue names in order of first appearance; the axis of every per-venue array."""
    districts: tuple[str, ...]
    """``STADSDEEL`` values in order of first appearance."""
    index: dict[str, int]
    """Venue name -> position in :attr:`locations`."""

    # --- small tables (kept as DataFrames for the dashboard and for analysis) ---
    coords: pd.DataFrame
    """``LOCATIE, Latitude, Longitude`` — one row per venue, NaN when the venue is unknown."""
    transition_prob: pd.DataFrame
    """``LOCATIE, Next_Location, count, total, prob`` with ``prob`` = P(next | current)."""
    popularity: pd.DataFrame
    """``LOCATIE, visits, pop_norm`` with ``pop_norm`` = visits / visits of the busiest venue."""
    time_profile: pd.DataFrame
    """``LOCATIE, HOUR, traffic, traffic_norm`` with ``traffic_norm`` = share of the venue's peak hour."""
    similarity: pd.DataFrame
    """Venue x venue cosine similarity of outgoing transitions."""

    # --- lookups ---
    loc2dist: dict[str, str]
    """Venue -> district (its most frequent ``STADSDEEL``)."""
    locations_by_district: dict[str, tuple[str, ...]]
    venue_types: dict[str, str]
    """Venue -> ``"Indoor"`` / ``"Outdoor"``."""
    pressure_lookup: dict[tuple[str, int], float]
    """``(district, hour)`` -> relative pressure (visits / district's hourly mean), capped."""
    district_visits: pd.Series
    """Number of visits per district, most visited first."""
    date_min: pd.Timestamp
    date_max: pd.Timestamp

    # --- dense arrays aligned with ``locations`` ---
    lat: np.ndarray
    lon: np.ndarray
    venue_type: np.ndarray
    """Venue type per venue (same values as :attr:`venue_types`)."""
    pop_norm: np.ndarray
    novelty: np.ndarray
    time_score_by_hour: np.ndarray
    """``(n, 24)``: 1 - traffic_norm; 0 for hours without visits."""
    pressure_by_hour: np.ndarray
    """``(n, 24)``: pressure of the venue's district; NaN when unknown."""
    transition_matrix: np.ndarray
    """``(n, n)``: ``[i, j]`` = P(next = j | current = i); 0 when never observed."""
    similarity_matrix: np.ndarray
    """``(n, n)``: :attr:`similarity` on the ``locations`` axis; 0 for venues missing from it."""

    @property
    def n_visits(self) -> int:
        return len(self.visits)

    def coords_of(self, location: str) -> tuple[float, float] | None:
        """``(lat, lon)`` of a venue, or ``None`` when the venue or its coordinates are unknown."""
        i = self.index.get(location)
        if i is None or np.isnan(self.lat[i]) or np.isnan(self.lon[i]):
            return None
        return float(self.lat[i]), float(self.lon[i])


def _transition_probabilities(visits: pd.DataFrame) -> pd.DataFrame:
    """P(next venue | current venue) from each card's consecutive visits."""
    ordered = visits.sort_values(["CCID_UPPER", "DATUM"])
    next_location = ordered.groupby("CCID_UPPER")["LOCATIE"].shift(-1)
    transitions = (
        ordered.assign(Next_Location=next_location)
        .dropna(subset=["Next_Location"])
        .groupby(["LOCATIE", "Next_Location"])
        .size()
        .reset_index(name="count")
    )
    transitions["total"] = transitions.groupby("LOCATIE")["count"].transform("sum")
    transitions["prob"] = transitions["count"] / transitions["total"]
    return transitions


def _pressure_lookup(visits: pd.DataFrame, hour: pd.Series) -> dict[tuple[str, int], float]:
    """Relative district pressure per hour: visits / the district's mean over its active hours."""
    table = visits.groupby(["STADSDEEL", hour]).size().reset_index(name="visitors")
    district_mean = table.groupby("STADSDEEL")["visitors"].transform("mean")
    pressure = (table["visitors"] / district_mean).clip(lower=0, upper=config.PRESSURE_CAP)
    keys = zip(table["STADSDEEL"], table["HOUR"].astype(int))
    return {key: float(value) for key, value in zip(keys, pressure)}


def _most_frequent_district(visits: pd.DataFrame) -> dict[str, str]:
    counts = visits.groupby(["LOCATIE", "STADSDEEL"]).size().reset_index(name="n")
    top = counts.sort_values("n", ascending=False, kind="stable").drop_duplicates("LOCATIE")
    return dict(zip(top["LOCATIE"], top["STADSDEEL"]))


def build_city_data(visits: pd.DataFrame) -> CityData:
    """Precompute all lookups from the cleaned visits (see :func:`load_visits`)."""
    missing = [col for col in config.REQUIRED_COLUMNS if col not in visits.columns]
    if missing:
        raise DataFormatError(f"The visits table is missing the column(s) {', '.join(missing)}.")
    if visits.empty:
        raise DataFormatError("The visits table is empty: there is nothing to build recommendations from.")

    hour = visits["DATUM"].dt.hour.rename("HOUR")
    locations = tuple(visits["LOCATIE"].unique())
    index = {loc: i for i, loc in enumerate(locations)}
    n = len(locations)

    # --- venue reference data ---
    lat = np.array([location_info[loc]["coords"][0] if loc in location_info else np.nan for loc in locations])
    lon = np.array([location_info[loc]["coords"][1] if loc in location_info else np.nan for loc in locations])
    venue_types = {loc: location_info.get(loc, {}).get("type", DEFAULT_VENUE_TYPE) for loc in locations}
    coords = pd.DataFrame({"LOCATIE": locations, "Latitude": lat, "Longitude": lon})

    # --- districts ---
    districts = tuple(visits["STADSDEEL"].dropna().unique())
    loc2dist = _most_frequent_district(visits)
    locations_by_district = {
        district: tuple(loc for loc in locations if loc2dist.get(loc) == district) for district in districts
    }
    pressure_lookup = _pressure_lookup(visits, hour)
    pressure_by_hour = np.array(
        [
            [pressure_lookup.get((loc2dist.get(loc), h), np.nan) for h in range(scoring.HOURS_PER_DAY)]
            for loc in locations
        ],
        dtype=float,
    )

    # --- popularity and hourly profile ---
    popularity = visits.groupby("LOCATIE").size().reset_index(name="visits")
    popularity["pop_norm"] = popularity["visits"] / popularity["visits"].max()
    pop_norm = popularity.set_index("LOCATIE")["pop_norm"].reindex(locations).to_numpy()
    novelty = scoring.novelty_scores(popularity).reindex(locations).to_numpy()

    time_profile = visits.groupby(["LOCATIE", hour]).size().reset_index(name="traffic")
    time_profile["traffic_norm"] = time_profile["traffic"] / time_profile.groupby("LOCATIE")["traffic"].transform("max")

    # --- transitions and similarity ---
    transition_prob = _transition_probabilities(visits)
    transition_matrix = np.zeros((n, n), dtype=float)
    transition_matrix[
        transition_prob["LOCATIE"].map(index).to_numpy(),
        transition_prob["Next_Location"].map(index).to_numpy(),
    ] = transition_prob["prob"].to_numpy()

    similarity = scoring.build_similarity(transition_prob)
    similarity_matrix = similarity.reindex(index=locations, columns=locations).fillna(0.0).to_numpy()

    return CityData(
        visits=visits,
        locations=locations,
        districts=districts,
        index=index,
        coords=coords,
        transition_prob=transition_prob,
        popularity=popularity,
        time_profile=time_profile,
        similarity=similarity,
        loc2dist=loc2dist,
        locations_by_district=locations_by_district,
        venue_types=venue_types,
        pressure_lookup=pressure_lookup,
        district_visits=visits["STADSDEEL"].value_counts(),
        date_min=visits["DATUM"].min(),
        date_max=visits["DATUM"].max(),
        lat=lat,
        lon=lon,
        venue_type=np.array([venue_types[loc] for loc in locations], dtype=object),
        pop_norm=pop_norm,
        novelty=novelty,
        time_score_by_hour=scoring.time_score_table(time_profile, locations),
        pressure_by_hour=pressure_by_hour,
        transition_matrix=transition_matrix,
        similarity_matrix=similarity_matrix,
    )
