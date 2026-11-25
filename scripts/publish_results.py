"""Copy the approved real-data aggregates of an evaluation run into ``results/published/``.

    uv run python scripts/publish_results.py results/real/test_all results/published/real_test_2024

Quoting the real-data result tables was approved on 2026-11-25. Only two things are copied:

- ``summary.json``: the run's settings and one record per policy, scenario and metric (city-wide
  totals and ratios with their intervals). The ``by_day.csv`` file is not copied.
- ``receivers.csv``: simulated redirects received per venue over the whole period, mean over seeds,
  keeping only venues with at least ``MIN_REDIRECTS``.

Nothing here is a scan, a card or a venue-hour cell.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

MIN_REDIRECTS = 10.0


def publish(src: Path, dst: Path) -> None:
    summary = json.loads((src / "summary.json").read_text())
    if summary["meta"].get("data") != "real":
        raise SystemExit(f"{src} is not a real-data run")
    summary["meta"]["note"] = "Real City Card data, aggregates approved for publication (2026-11-25)."
    summary["meta"]["published"] = {
        "approved_on": "2026-11-25",
        "contents": "city-wide metric records; per-venue simulated redirect totals of at least "
                    f"{MIN_REDIRECTS:g} (mean over seeds)",
    }
    receivers = pd.read_csv(src / "receivers.csv")
    receivers = receivers[receivers["redirects"] >= MIN_REDIRECTS]
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "summary.json").write_text(json.dumps(summary, indent=1, allow_nan=False) + "\n")
    receivers.round(3).to_csv(dst / "receivers.csv", index=False)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__.split("\n\n")[1])
    publish(Path(sys.argv[1]), Path(sys.argv[2]))
