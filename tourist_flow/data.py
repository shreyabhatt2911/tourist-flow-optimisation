"""Loading the City Card visits and precomputing everything the recommender looks up.

Two steps, both explicit (nothing happens at import time):

* :func:`load_visits` reads the CSV export and :func:`clean_visits` is the ONE place where the
  rows are cleaned (duplicates, date window, unknown times, reused card ids, districts).
* :func:`build_city_data` turns the visits into a :class:`CityData`: small per-venue tables
  plus dense arrays, so that a recommendation never has to scan the visits again.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, overload

import numpy as np
import pandas as pd

from . import config, scoring
from .venues import DEFAULT_VENUE_TYPE, DISTRICT_NAMES, location_info, normalize_location_name, venue_area


class DataError(Exception):
    """The visits data could not be loaded. The message is safe to show to end users."""


class DataNotFoundError(DataError, FileNotFoundError):
    """The visits CSV does not exist."""


class DataFormatError(DataError, ValueError):
    """The visits CSV exists but is not a usable City Card export."""


UNKNOWN_DISTRICT = "Unknown"  # venues that are not in the venue table


@dataclass(frozen=True)
class CleaningReport:
    """How many rows each cleaning rule of :func:`clean_visits` affected (counts only)."""

    rows_read: int
    duplicates_removed: int
    early_rows_removed: int
    missing_venue_removed: int
    time_unknown_marked: int
    card_ids_split: int
    """New card ids created because an id was reused."""
    rows_relabelled: int
    """Rows whose ``STADSDEEL`` differs from the export after applying the venue table."""
    rows_unknown_venue: int
    rows_kept: int

    def as_dict(self) -> dict[str, int]:
        return asdict(self)


def _split_reused_cards(visits: pd.DataFrame) -> tuple[pd.Series, int]:
    """Card ids with reuse resolved: ``<id>``, ``<id>#2``, ... and the number of new ids.

    A new card starts when the gap to the previous scan exceeds that card's validity
    (``KAARTDUUR`` hours) plus ``config.CARD_REUSE_MARGIN_H``.
    """
    ordered = visits.sort_values(["CCID_UPPER", "DATUM"], kind="stable")
    by_card = ordered.groupby("CCID_UPPER", sort=False)
    gap_h = by_card["DATUM"].diff().dt.total_seconds() / 3600
    validity_h = pd.to_numeric(ordered["KAARTDUUR"], errors="coerce").groupby(ordered["CCID_UPPER"], sort=False).shift()
    starts_new_card = gap_h > validity_h + config.CARD_REUSE_MARGIN_H
    sequence = starts_new_card.groupby(ordered["CCID_UPPER"], sort=False).cumsum()

    card_ids = visits["CCID_UPPER"].copy()
    reused = sequence[sequence > 0]
    if not reused.empty:
        card_ids = card_ids.astype(object)
        card_ids.loc[reused.index] = (
            ordered.loc[reused.index, "CCID_UPPER"].astype(str) + "#" + (reused + 1).astype(str)
        )
    return card_ids, int(starts_new_card.sum())


def clean_visits(visits: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Apply the cleaning rules, in order, to visits with parsed ``DATUM`` and normalised names.

    1. Drop exact duplicate rows.
    2. Drop rows before ``config.MIN_VALID_DATE`` (and rows without a venue).
    3. Mark date-only timestamps (exactly midnight) in the boolean column ``time_unknown``.
       They still count for daily totals but must be left out of anything hourly.
    4. Give reused card ids a new id per use (``<id>#2``, ...).
    5. Replace ``STADSDEEL`` by the venue table's district; the export's label is kept in
       ``STADSDEEL_RAW``.
    """
    rows_read = len(visits)
    cleaned = visits.drop_duplicates()
    duplicates_removed = rows_read - len(cleaned)

    in_window = cleaned["DATUM"] >= pd.Timestamp(config.MIN_VALID_DATE)
    early_rows_removed = int((~in_window).sum())
    cleaned = cleaned[in_window]
    has_venue = cleaned["LOCATIE"].notna()
    missing_venue_removed = int((~has_venue).sum())
    cleaned = cleaned[has_venue].reset_index(drop=True)

    cleaned["time_unknown"] = cleaned["DATUM"] == cleaned["DATUM"].dt.normalize()
    cleaned["CCID_UPPER"], card_ids_split = _split_reused_cards(cleaned)

    cleaned["STADSDEEL_RAW"] = cleaned["STADSDEEL"]
    districts = {name: info["district"] for name, info in location_info.items()}
    cleaned["STADSDEEL"] = cleaned["LOCATIE"].map(districts).fillna(UNKNOWN_DISTRICT)

    report = CleaningReport(
        rows_read=rows_read,
        duplicates_removed=duplicates_removed,
        early_rows_removed=early_rows_removed,
        missing_venue_removed=missing_venue_removed,
        time_unknown_marked=int(cleaned["time_unknown"].sum()),
        card_ids_split=card_ids_split,
        rows_relabelled=int((cleaned["STADSDEEL"] != cleaned["STADSDEEL_RAW"]).sum()),
        rows_unknown_venue=int((cleaned["STADSDEEL"] == UNKNOWN_DISTRICT).sum()),
        rows_kept=len(cleaned),
    )
    return cleaned, report


@overload
def load_visits(path: str | Path | None = None, return_report: Literal[False] = False) -> pd.DataFrame: ...
@overload
def load_visits(path: str | Path | None, return_report: Literal[True]) -> tuple[pd.DataFrame, CleaningReport]: ...
@overload
def load_visits(*, return_report: Literal[True]) -> tuple[pd.DataFrame, CleaningReport]: ...


def load_visits(
    path: str | Path | None = None, return_report: bool = False
) -> pd.DataFrame | tuple[pd.DataFrame, CleaningReport]:
    """Read the City Card visits CSV and clean it with :func:`clean_visits`.

    ``path`` defaults to :func:`tourist_flow.config.get_data_path` (``TFO_DATA_PATH``, else the
    bundled sample dataset). Returns one row per visit with a parsed ``DATUM`` and normalised
    ``LOCATIE`` names (see :func:`tourist_flow.venues.normalize_location_name`); with
    ``return_report=True``, a ``(visits, CleaningReport)`` tuple.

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

    cleaned, report = clean_visits(visits)
    return (cleaned, report) if return_report else cleaned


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
    """Areas with visits: Amsterdam's districts first, then the regions outside the city."""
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
    """Venue -> area: its district in Amsterdam, its region elsewhere."""
    locations_by_district: dict[str, tuple[str, ...]]
    venue_types: dict[str, str]
    """Venue -> ``"Indoor"`` / ``"Outdoor"``."""
    pressure_lookup: dict[tuple[str, int], float]
    """``(area, hour)`` -> scans per day in that hour / the area's mean over its open hours, capped.
    Only hours in which at least one venue of the area is open have an entry."""
    district_visits: pd.Series
    """Number of visits per area, most visited first."""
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
    """``(n, 24)``: 1 - traffic_norm for open hours; 0 for closed hours."""
    open_by_hour: np.ndarray
    """``(n, 24)``: whether the venue is open in that hour (see :func:`_open_by_hour`)."""
    pressure_by_hour: np.ndarray
    """``(n, 24)``: pressure of the venue's district; NaN when unknown."""
    transition_matrix: np.ndarray
    """``(n, n)``: ``[i, j]`` = P(next = j | current = i); 0 when never observed."""
    similarity_matrix: np.ndarray
    """``(n, n)``: :attr:`similarity` on the ``locations`` axis; 0 for venues missing from it."""
    active_by_day: np.ndarray
    """``(days, n)``: venue has a scan in the ``config.ACTIVE_WINDOW_DAYS`` days up to that day.
    Row 0 is the day of :attr:`date_min`."""

    @property
    def n_visits(self) -> int:
        return len(self.visits)

    def coords_of(self, location: str) -> tuple[float, float] | None:
        """``(lat, lon)`` of a venue, or ``None`` when the venue or its coordinates are unknown."""
        i = self.index.get(location)
        if i is None or np.isnan(self.lat[i]) or np.isnan(self.lon[i]):
            return None
        return float(self.lat[i]), float(self.lon[i])

    def is_open(self, venue: str, hour: int) -> bool:
        """Whether ``venue`` is open in ``hour`` (0-23). Unknown venues and other hours: ``False``."""
        i = self.index.get(venue)
        return i is not None and 0 <= hour < scoring.HOURS_PER_DAY and bool(self.open_by_hour[i, hour])

    def active_mask(self, as_of: object) -> np.ndarray:
        """Boolean per venue: is it active on the date ``as_of``? All false outside the data."""
        day = (pd.Timestamp(as_of).normalize() - self.date_min.normalize()).days
        if 0 <= day < len(self.active_by_day):
            return self.active_by_day[day]
        return np.zeros(len(self.locations), dtype=bool)

    def is_active(self, venue: str, date: object) -> bool:
        """Whether ``venue`` has at least one scan in the 30 days up to and including ``date``."""
        i = self.index.get(venue)
        return i is not None and bool(self.active_mask(date)[i])


def build_transitions(visits: pd.DataFrame) -> pd.DataFrame:
    """Moves between venues: the one definition of "next visit" used across the project.

    A transition is two consecutive scans of the same card on the same calendar day, more than
    ``config.MIN_TRANSITION_GAP_MIN`` minutes and at most ``config.MAX_TRANSITION_GAP_H`` hours
    apart, at two different venues, neither with an unknown time.

    Returns one row per transition with columns
    ``card, date, origin, dest, t_origin, t_dest, gap_h``.
    """
    columns = ["CCID_UPPER", "LOCATIE", "DATUM"]
    has_flag = "time_unknown" in visits.columns
    ordered = visits[columns + ["time_unknown"] if has_flag else columns].sort_values(
        ["CCID_UPPER", "DATUM"], kind="stable"
    )
    unknown = ordered["time_unknown"].to_numpy(dtype=bool) if has_flag else np.zeros(len(ordered), dtype=bool)

    cards = ordered["CCID_UPPER"].to_numpy()
    venues = ordered["LOCATIE"].to_numpy()
    times = ordered["DATUM"].reset_index(drop=True)
    t_origin, t_dest = times.iloc[:-1].reset_index(drop=True), times.iloc[1:].reset_index(drop=True)
    gap_h = (t_dest - t_origin).dt.total_seconds() / 3600

    keep = (
        (cards[:-1] == cards[1:])
        & (venues[:-1] != venues[1:])
        & ~unknown[:-1]
        & ~unknown[1:]
        & (t_origin.dt.normalize() == t_dest.dt.normalize()).to_numpy()
        & (gap_h > config.MIN_TRANSITION_GAP_MIN / 60).to_numpy()
        & (gap_h <= config.MAX_TRANSITION_GAP_H).to_numpy()
    )
    return pd.DataFrame(
        {
            "card": cards[:-1][keep],
            "date": t_origin[keep].dt.normalize().to_numpy(),
            "origin": venues[:-1][keep],
            "dest": venues[1:][keep],
            "t_origin": t_origin[keep].to_numpy(),
            "t_dest": t_dest[keep].to_numpy(),
            "gap_h": gap_h[keep].to_numpy(),
        }
    )


def activity_table(visits: pd.DataFrame) -> pd.DataFrame:
    """Venue x calendar month table: ``True`` when the venue has at least one scan that month."""
    months = visits["DATUM"].dt.to_period("M")
    table = visits.groupby(["LOCATIE", months]).size().unstack(fill_value=0) > 0
    every_month = pd.period_range(months.min(), months.max(), freq="M")
    return table.reindex(columns=every_month, fill_value=False)


def _open_by_hour(timed: pd.DataFrame, hour: pd.Series, locations: tuple[str, ...]) -> np.ndarray:
    """``(n, 24)`` opening table: the venue table's hours plus every hour that holds enough scans.

    An hour is open when the venue table lists it, or when it holds at least
    ``config.MIN_OPEN_HOUR_SHARE`` of the venue's scans with a known time. The scans can only add
    hours: the table's hours are 2026 values applied to 2022-2024 data, and an hour in which a
    venue clearly had visitors was open then. The share threshold keeps stray scans from opening
    an hour. Computed from the visits passed in, so a fit on training data uses training scans only.
    """
    counts = timed.groupby(["LOCATIE", hour]).size().unstack(fill_value=0)
    counts = counts.reindex(index=list(locations), columns=range(scoring.HOURS_PER_DAY), fill_value=0).to_numpy()
    totals = counts.sum(axis=1, keepdims=True)
    shares = np.divide(counts, totals, out=np.zeros(counts.shape, dtype=float), where=totals > 0)
    table = shares >= config.MIN_OPEN_HOUR_SHARE
    table[totals[:, 0] == 0] = False

    for i, loc in enumerate(locations):
        info = location_info.get(loc, {})
        opens, closes = info.get("open_hour"), info.get("close_hour")
        if opens is not None and closes is not None:
            table[i, opens:closes] = True
    return table


def _active_by_day(visits: pd.DataFrame, index: dict[str, int]) -> np.ndarray:
    """``(days, venues)`` rolling activity, running until the window after the last scan has passed."""
    first = visits["DATUM"].min().normalize()
    day = (visits["DATUM"].dt.normalize() - first).dt.days.to_numpy()
    window = config.ACTIVE_WINDOW_DAYS
    scanned = np.zeros((int(day.max()) + window, len(index)), dtype=np.int64)
    scanned[day, visits["LOCATIE"].map(index).to_numpy()] = 1
    running = np.cumsum(scanned, axis=0)
    before_window = np.vstack([np.zeros((window, len(index)), dtype=np.int64), running[:-window]])
    return running - before_window > 0


def _transition_probabilities(visits: pd.DataFrame) -> pd.DataFrame:
    """P(next venue | current venue) from the transitions of :func:`build_transitions`."""
    transitions = (
        build_transitions(visits)
        .rename(columns={"origin": "LOCATIE", "dest": "Next_Location"})
        .groupby(["LOCATIE", "Next_Location"])
        .size()
        .reset_index(name="count")
    )
    transitions["total"] = transitions.groupby("LOCATIE")["count"].transform("sum")
    transitions["prob"] = transitions["count"] / transitions["total"]
    return transitions


def _pressure_lookup(
    timed: pd.DataFrame,
    hour: pd.Series,
    area_of: dict[str, str],
    locations: tuple[str, ...],
    open_by_hour: np.ndarray,
) -> dict[tuple[str, int], float]:
    """Relative pressure per area and open hour.

    Pressure is the mean number of scans per day in that hour, divided by the area's mean of the
    same quantity over its open hours (hours in which at least one of its venues is open).
    """
    n_days = max(timed["DATUM"].dt.normalize().nunique(), 1)
    per_day = (timed.groupby([timed["LOCATIE"].map(area_of), hour]).size() / n_days).to_dict()

    lookup: dict[tuple[str, int], float] = {}
    for area in dict.fromkeys(area_of.values()):
        members = [i for i, loc in enumerate(locations) if area_of[loc] == area]
        open_hours = np.flatnonzero(open_by_hour[members].any(axis=0))
        if open_hours.size == 0:
            continue
        scans_per_day = np.array([per_day.get((area, int(h)), 0.0) for h in open_hours])
        mean = scans_per_day.mean()
        pressure = scans_per_day / mean if mean > 0 else np.zeros(open_hours.size)
        for h, value in zip(open_hours, np.clip(pressure, 0, config.PRESSURE_CAP)):
            lookup[(area, int(h))] = float(value)
    return lookup


def build_city_data(visits: pd.DataFrame) -> CityData:
    """Precompute all lookups from the cleaned visits (see :func:`load_visits`)."""
    missing = [col for col in config.REQUIRED_COLUMNS if col not in visits.columns]
    if missing:
        raise DataFormatError(f"The visits table is missing the column(s) {', '.join(missing)}.")
    if visits.empty:
        raise DataFormatError("The visits table is empty: there is nothing to build recommendations from.")

    # Date-only timestamps say nothing about the hour of the visit.
    timed = visits[~visits["time_unknown"]] if "time_unknown" in visits.columns else visits
    hour = timed["DATUM"].dt.hour.rename("HOUR")
    locations = tuple(visits["LOCATIE"].unique())
    index = {loc: i for i, loc in enumerate(locations)}
    n = len(locations)

    # --- venue reference data ---
    lat = np.array([location_info[loc]["coords"][0] if loc in location_info else np.nan for loc in locations])
    lon = np.array([location_info[loc]["coords"][1] if loc in location_info else np.nan for loc in locations])
    venue_types = {loc: location_info.get(loc, {}).get("type", DEFAULT_VENUE_TYPE) for loc in locations}
    coords = pd.DataFrame({"LOCATIE": locations, "Latitude": lat, "Longitude": lon})

    # --- districts ---
    loc2dist = {loc: venue_area(loc) or UNKNOWN_DISTRICT for loc in locations}
    present = set(loc2dist.values())
    districts = tuple(d for d in DISTRICT_NAMES if d in present) + tuple(sorted(present - set(DISTRICT_NAMES)))
    locations_by_district = {
        district: tuple(loc for loc in locations if loc2dist[loc] == district) for district in districts
    }
    open_by_hour = _open_by_hour(timed, hour, locations)
    pressure_lookup = _pressure_lookup(timed, hour, loc2dist, locations, open_by_hour)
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

    time_profile = timed.groupby(["LOCATIE", hour]).size().reset_index(name="traffic")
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
        district_visits=visits["LOCATIE"].map(loc2dist).value_counts(),
        date_min=visits["DATUM"].min(),
        date_max=visits["DATUM"].max(),
        lat=lat,
        lon=lon,
        venue_type=np.array([venue_types[loc] for loc in locations], dtype=object),
        pop_norm=pop_norm,
        novelty=novelty,
        time_score_by_hour=scoring.time_score_table(time_profile, locations, open_by_hour),
        open_by_hour=open_by_hour,
        pressure_by_hour=pressure_by_hour,
        transition_matrix=transition_matrix,
        similarity_matrix=similarity_matrix,
        active_by_day=_active_by_day(visits, index),
    )
