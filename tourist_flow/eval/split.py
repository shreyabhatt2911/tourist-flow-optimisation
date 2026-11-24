"""Train / validation / test split by each card's first scan.

A card belongs to the period that contains its first scan, so a card's whole stay is on one side
of a split. Everything fitted uses train only, tuning uses validation, and the test period is run
once at the end of Phase 4.
"""

from __future__ import annotations

import pandas as pd

PERIODS: dict[str, tuple[str, str]] = {
    "train": ("2022-04-01", "2023-06-30"),
    "validation": ("2023-07-01", "2023-12-31"),
    "test": ("2024-01-01", "2024-12-31"),
}


def period_bounds(period: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """First and last calendar day (inclusive) of a period."""
    if period not in PERIODS:
        raise ValueError(f"unknown period {period!r}; expected one of {', '.join(PERIODS)}")
    first, last = PERIODS[period]
    return pd.Timestamp(first), pd.Timestamp(last)


def period_days(period: str) -> pd.DatetimeIndex:
    """Every calendar day of a period."""
    first, last = period_bounds(period)
    return pd.date_range(first, last, freq="D")


def card_periods(visits: pd.DataFrame) -> pd.Series:
    """Card id -> period of its first scan (``None`` when the first scan is outside every period)."""
    first_day = visits.groupby("CCID_UPPER")["DATUM"].min().dt.normalize()
    labels = pd.Series(None, index=first_day.index, dtype=object, name="period")
    for name in PERIODS:
        first, last = period_bounds(name)
        labels[(first_day >= first) & (first_day <= last)] = name
    return labels.astype(object).where(labels.notna(), None)


def split_visits(visits: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The visits of each period's cards (a card's later scans stay with its period)."""
    period_of_row = visits["CCID_UPPER"].map(card_periods(visits))
    return {name: visits[period_of_row == name] for name in PERIODS}
