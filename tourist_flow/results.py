"""Read committed evaluation results (``summary.json`` and ``receivers.csv``) for the dashboard and docs.

Two sources ship with the repository:

- ``sample``: the bundled synthetic sample, validation period (``results/sample/``). Illustrative only.
- ``real_test_2024``: the real City Card data, held-out test year 2024 (``results/published/real_test_2024/``),
  aggregates approved for publication on 2026-11-25.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from . import config

SOURCES = {
    "real_test_2024": config.REPO_ROOT / "results" / "published" / "real_test_2024",
    "sample": config.REPO_ROOT / "results" / "sample",
}
LABELS = {
    "real_test_2024": "Real City Card data, test year 2024 (held out, run once)",
    "sample": "Synthetic sample data, validation period (illustrative only)",
}
POLICY_ORDER = ["random", "legacy", "least_loaded", "priced", "oracle"]
POLICY_LABELS = {
    "random": "Random",
    "legacy": "Legacy (weighted score)",
    "least_loaded": "Least loaded",
    "priced": "Priced (this project)",
    "oracle": "Oracle (hindsight reference)",
}
SCENARIO_ORDER = ["pessimistic", "central", "optimistic"]


@dataclass(frozen=True)
class Results:
    source: str
    meta: dict
    records: pd.DataFrame
    """One row per policy, scenario and metric: ``value, ci_low, ci_high``."""
    receivers: pd.DataFrame

    @property
    def label(self) -> str:
        return LABELS.get(self.source, self.source)

    @property
    def policies(self) -> list[str]:
        present = set(self.records["policy"])
        return [p for p in POLICY_ORDER if p in present]

    @property
    def scenarios(self) -> list[str]:
        present = set(self.records["scenario"])
        return [s for s in SCENARIO_ORDER if s in present]

    def metric(self, name: str, scenario: str = "central") -> pd.DataFrame:
        """``policy, value, ci_low, ci_high`` for one metric, in :data:`POLICY_ORDER`."""
        rows = self.records[(self.records["metric"] == name) & (self.records["scenario"] == scenario)]
        rows = rows.set_index("policy").reindex(self.policies)
        return rows[["value", "ci_low", "ci_high"]].reset_index()

    def value(self, policy: str, name: str, scenario: str = "central") -> float | None:
        rows = self.records[(self.records["policy"] == policy) & (self.records["metric"] == name)
                            & (self.records["scenario"] == scenario)]
        return None if rows.empty or pd.isna(rows["value"].iloc[0]) else float(rows["value"].iloc[0])

    def comparison(self, scenario: str = "central") -> pd.DataFrame:
        """The headline table: one row per policy (organic left out)."""
        names = ["NOR", "NOR_minus_random", "relief_share", "harm_share_of_organic", "harm_floor_share_of_organic",
                 "top3_receiver_share", "effective_receivers", "accepted_redirects_per_shown_list",
                 "utility_change_per_opportunity", "extra_km_p90"]
        out = pd.DataFrame({"policy": self.policies})
        for n in names:
            m = self.metric(n, scenario)
            out[n] = m["value"].to_numpy()
            if n in ("NOR", "NOR_minus_random"):
                out[f"{n}_low"], out[f"{n}_high"] = m["ci_low"].to_numpy(), m["ci_high"].to_numpy()
        return out

    def follow_rate_curve(self) -> pd.DataFrame:
        """``policy, scenario, follow_rate, NOR, ci_low, ci_high`` across the scenarios present."""
        rows = []
        for s in self.scenarios:
            m = self.metric("NOR", s)
            for r in m.itertuples():
                rows.append({"policy": r.policy, "scenario": s, "follow_rate": self.meta["scenarios"][s],
                             "NOR": r.value, "ci_low": r.ci_low, "ci_high": r.ci_high})
        return pd.DataFrame(rows)

    def top_receivers(self, policy: str, scenario: str = "central", n: int = 10) -> pd.DataFrame:
        rows = self.receivers[(self.receivers["policy"] == policy) & (self.receivers["scenario"] == scenario)]
        return rows.sort_values("redirects", ascending=False).head(n)[["venue", "redirects", "share"]].reset_index(drop=True)


def available() -> list[str]:
    """Sources whose files exist, real data first."""
    return [s for s, path in SOURCES.items() if (path / "summary.json").is_file()]


def load(source: str, path: Path | None = None) -> Results:
    folder = path or SOURCES[source]
    summary = json.loads((folder / "summary.json").read_text())
    records = pd.DataFrame(summary["results"])
    receivers_path = folder / "receivers.csv"
    receivers = (pd.read_csv(receivers_path) if receivers_path.is_file()
                 else pd.DataFrame(columns=["policy", "scenario", "venue", "redirects", "share"]))
    return Results(source=source, meta=summary["meta"], records=records, receivers=receivers)
