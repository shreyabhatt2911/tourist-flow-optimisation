"""Crowding and user-cost metrics of a replay, with day-bootstrap intervals.

Primary::

    OV(policy) = sum over days, venues, open hours of max(0, L - C)
    NOR        = 1 - OV(policy) / OV(organic)          (net over-threshold reduction)

``relief`` and ``harm`` are the positive and negative parts of the per-cell change in overflow, so
``NOR = (relief - harm) / OV(organic)``. Everything is card-holder occupancy relative to each
venue's own busy level: not headcounts, not safety limits.

Uncertainty: the seed-averaged value of each day is resampled with replacement over days (1,000
times, the same draws for every policy, so differences are paired). A difference counts only if its
95% interval excludes zero.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .replay import ReplayResult

BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 20240101
SUM_COLUMNS = ["n_opp", "shown", "moves", "ov_org", "ov", "relief", "harm", "newly_over", "util", "follow", "extra_km",
               "ov_org_above_floor", "ov_above_floor", "harm_floor", "harm_above_floor"]


def day_means(by_day: pd.DataFrame) -> pd.DataFrame:
    """Seed-averaged value per policy and day."""
    return by_day.groupby(["policy", "date"], sort=False)[SUM_COLUMNS].mean().reset_index()


def _ratios(t: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Ratio metrics from column totals (arrays broadcast over bootstrap resamples)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return {
            "NOR": 1 - t["ov"] / t["ov_org"],
            "relief_share": t["relief"] / t["ov_org"],
            "harm_share_of_organic": t["harm"] / t["ov_org"],
            "harm_share": t["harm"] / t["relief"],
            "overflow_removed_per_100_redirects": 100 * (t["ov_org"] - t["ov"]) / t["moves"],
            "utility_change_per_opportunity": t["util"] / t["n_opp"],
            "accepted_redirects_per_shown_list": t["moves"] / t["shown"],
            "follow_rate": t["follow"] / t["shown"],
            "share_of_opportunities_shown": t["shown"] / t["n_opp"],
            "extra_km_per_redirect": t["extra_km"] / t["moves"],
            "NOR_above_floor": 1 - t["ov_above_floor"] / t["ov_org_above_floor"],
            "harm_floor_share_of_organic": t["harm_floor"] / t["ov_org"],
            "harm_above_floor_share_of_organic": t["harm_above_floor"] / t["ov_org"],
        }


def receiver_concentration(receivers: np.ndarray) -> tuple[float, float]:
    """Mean over seeds of the top-three receivers' share and of ``1 / sum(share^2)``."""
    top3, effective = [], []
    for row in receivers:
        total = row.sum()
        if total <= 0:
            continue
        share = row / total
        top3.append(np.sort(share)[-3:].sum())
        effective.append(1.0 / (share**2).sum())
    return (float(np.mean(top3)), float(np.mean(effective))) if top3 else (float("nan"), float("nan"))


def summarize(result: ReplayResult, scenario: str, resamples: int = BOOTSTRAP_RESAMPLES) -> list[dict]:
    """One record per policy and metric: ``policy, scenario, metric, value, ci_low, ci_high``."""
    means = day_means(result.by_day)
    policies = list(dict.fromkeys(means["policy"]))
    dates = means.loc[means["policy"] == policies[0], "date"].to_numpy()
    tables = {p: means[means["policy"] == p].set_index("date").loc[dates, SUM_COLUMNS].to_numpy() for p in policies}

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    picks = rng.integers(0, len(dates), size=(resamples, len(dates)))
    weights = np.zeros((resamples, len(dates)))
    np.add.at(weights, (np.repeat(np.arange(resamples), len(dates)), picks.ravel()), 1)

    def totals(p: str, w: np.ndarray | None) -> dict[str, np.ndarray]:
        x = tables[p]
        sums = x.sum(axis=0) if w is None else w @ x
        return {c: sums[..., i] for i, c in enumerate(SUM_COLUMNS)}

    point = {p: _ratios(totals(p, None)) for p in policies}
    boot = {p: _ratios(totals(p, weights)) for p in policies}

    def derived(src: dict[str, dict[str, np.ndarray]], p: str) -> dict[str, np.ndarray]:
        out = {}
        if "random" in src:
            out["NOR_minus_random"] = src[p]["NOR"] - src["random"]["NOR"]
        if "legacy" in src:
            out["NOR_minus_legacy"] = src[p]["NOR"] - src["legacy"]["NOR"]
        if "random" in src and "oracle" in src:
            with np.errstate(divide="ignore", invalid="ignore"):
                out["oracle_gap_closed"] = (src[p]["NOR"] - src["random"]["NOR"]) / (src["oracle"]["NOR"] - src["random"]["NOR"])
        return out

    records = []
    for p in policies:
        values = {**point[p], **derived(point, p)}
        draws = {**boot[p], **derived(boot, p)}
        for metric, value in values.items():
            low, high = np.nanpercentile(draws[metric], [2.5, 97.5]) if np.isfinite(draws[metric]).any() else (np.nan, np.nan)
            records.append(_record(p, scenario, metric, value, low, high))

        totals_p = totals(p, None)
        n_seeds = result.by_day.loc[result.by_day["policy"] == p, "seed"].nunique()
        for metric, value in {
            "OV": totals_p["ov"], "OV_organic": totals_p["ov_org"], "relief": totals_p["relief"], "harm": totals_p["harm"],
            "harm_floor_venues": totals_p["harm_floor"], "harm_above_floor_venues": totals_p["harm_above_floor"],
            "newly_over_venue_hours": totals_p["newly_over"], "accepted_redirects": totals_p["moves"],
            "opportunities": totals_p["n_opp"], "days": float(len(dates)), "seeds": float(n_seeds),
        }.items():
            records.append(_record(p, scenario, metric, value))
        top3, effective = receiver_concentration(result.receivers[p])
        records.append(_record(p, scenario, "top3_receiver_share", top3))
        records.append(_record(p, scenario, "effective_receivers", effective))
        km = np.concatenate(result.extra_km[p]) if result.extra_km[p] else np.empty(0)
        records.append(_record(p, scenario, "extra_km_p90", float(np.quantile(km, 0.9)) if km.size else np.nan))
    return records


def _record(policy, scenario, metric, value, low=np.nan, high=np.nan) -> dict:
    clean = [None if (v is None or not np.isfinite(v)) else float(v) for v in (value, low, high)]
    return {"policy": policy, "scenario": scenario, "metric": metric, "value": clean[0], "ci_low": clean[1], "ci_high": clean[2]}


def receivers_table(result: ReplayResult, venues: Sequence[str], scenario: str) -> pd.DataFrame:
    """Accepted redirects received per venue (mean over seeds) and each venue's share."""
    rows = []
    for p, counts in result.receivers.items():
        mean = counts.mean(axis=0)
        total = mean.sum()
        for venue, value in zip(venues, mean):
            if value > 0:
                rows.append({"policy": p, "scenario": scenario, "venue": venue, "redirects": value, "share": value / total})
    frame = pd.DataFrame(rows, columns=["policy", "scenario", "venue", "redirects", "share"])
    return frame.sort_values(["policy", "redirects"], ascending=[True, False], kind="stable").reset_index(drop=True)


def table(records: list[dict], metrics: Sequence[str]) -> pd.DataFrame:
    """Policy x metric view of :func:`summarize` records, ``value [low, high]`` as text."""
    frame = pd.DataFrame(records)
    frame = frame[frame["metric"].isin(metrics)]

    def fmt(row) -> str:
        if row["value"] is None:
            return "n/a"
        text = f"{row['value']:.4g}"
        if row["ci_low"] is not None:
            text += f" [{row['ci_low']:.4g}, {row['ci_high']:.4g}]"
        return text

    frame = frame.assign(text=frame.apply(fmt, axis=1))
    wide = frame.pivot_table(index=["scenario", "policy"], columns="metric", values="text", aggfunc="first", sort=False)
    return wide[[m for m in metrics if m in wide.columns]]
