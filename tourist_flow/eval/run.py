"""Command-line runner for the evaluation.

    uv run python -m tourist_flow.eval.run --policies organic,random,legacy,least_loaded,oracle \\
        --scenario central --period validation --seeds 20 --out results/sample

Writes ``summary.json`` (settings, model checks, and one record per policy, scenario and metric with
its 95% interval), ``by_day.csv`` (seed-averaged daily values) and ``receivers.csv`` (where redirected
visitors went). Results on the bundled synthetic sample are illustrative only. Results on the real
data belong in ``results/real/``, which git ignores until publication is approved.

The test period is held out: it runs only with ``--confirm-test-run``, once, at the end of Phase 4.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config
from ..allocate import PriceParams
from ..data import load_visits
from .choice import SCENARIOS, evaluate_choice
from .crowding import CAPACITY_QUANTILE, MIN_CAPACITY
from .fit import calibrate_scenarios, fit, tune_alpha
from .metrics import day_means, receivers_table, summarize, table
from .opportunities import build_opportunities
from .policies import make_policy
from .replay import replay
from .split import PERIODS

SAMPLE_MIN_CAPACITY = 1.0  # the sample has about a tenth of the real scans per day
HEADLINE = ["NOR", "NOR_minus_random", "NOR_minus_legacy", "relief_share", "harm_share_of_organic", "top3_receiver_share",
            "effective_receivers", "accepted_redirects_per_shown_list", "utility_change_per_opportunity",
            "harm_floor_share_of_organic", "NOR_above_floor"]


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m tourist_flow.eval.run", description=__doc__.split("\n\n")[0])
    p.add_argument("--policies", default="organic,random,legacy,least_loaded,oracle")
    p.add_argument("--scenario", default="central", help=f"one of {', '.join(SCENARIOS)}, a comma list, or 'all'")
    p.add_argument("--period", default="validation", choices=list(PERIODS))
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--out", type=Path, default=None, help="output folder (default: results/sample or results/real)")
    p.add_argument("--data", type=Path, default=None, help="visits CSV (default: TFO_DATA_PATH, else the sample)")
    p.add_argument("--travel-mode", default="walk", choices=list(config.DISTANCE_CAPS_KM))
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--dwell-multiplier", type=float, default=1.0)
    p.add_argument("--capacity-quantile", type=float, default=CAPACITY_QUANTILE)
    p.add_argument("--min-capacity", type=float, default=None,
                   help=f"capacity floor (default {MIN_CAPACITY:g}; {SAMPLE_MIN_CAPACITY:g} on the bundled sample)")
    p.add_argument("--alpha", type=float, default=None, help="choice-model smoothing (default: tuned on validation)")
    defaults = PriceParams()
    p.add_argument("--lam", type=float, default=defaults.lam, help="priced: steering strength")
    p.add_argument("--eps", type=float, default=defaults.eps, help="priced: temperature")
    p.add_argument("--theta", type=float, default=defaults.theta, help="priced: prices start at this load / capacity")
    p.add_argument("--plan-compliance", type=float, default=defaults.a, help="priced: planned compliance a")
    p.add_argument("--kappa", type=float, default=defaults.kappa, help="priced: share of headroom the plan may fill")
    p.add_argument("--no-nowcast", action="store_true", help="priced: use the weekday-month forecast only")
    p.add_argument("--no-guard", action="store_true", help="priced: switch the headroom guard off")
    p.add_argument("--max-days", type=int, default=None, help=argparse.SUPPRESS)  # for quick checks and tests
    p.add_argument("--confirm-test-run", action="store_true", help="required to run the held-out test period")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.period == "test" and not args.confirm_test_run:
        print("The test period is held out until the end of Phase 4. Add --confirm-test-run to run it.", file=sys.stderr)
        return 2
    scenarios = list(SCENARIOS) if args.scenario == "all" else args.scenario.split(",")
    unknown = [s for s in scenarios if s not in SCENARIOS]
    if unknown:
        print(f"Unknown scenario(s): {', '.join(unknown)}", file=sys.stderr)
        return 2

    path = args.data.expanduser() if args.data else config.get_data_path()
    is_sample = path.resolve() == config.DEFAULT_DATA_PATH.resolve()
    source = "sample" if is_sample else "real"
    min_capacity = args.min_capacity if args.min_capacity is not None else (SAMPLE_MIN_CAPACITY if is_sample else MIN_CAPACITY)
    out = args.out or (config.REPO_ROOT / "results" / source)
    max_km = config.DISTANCE_CAPS_KM[args.travel_mode]

    visits = load_visits(path)
    fitted = fit(visits, dwell_multiplier=args.dwell_multiplier, capacity_quantile=args.capacity_quantile, min_capacity=min_capacity)
    validation = build_opportunities(visits, "validation", fitted.space, max_km)
    alpha, alpha_table = tune_alpha(fitted.choice, validation)
    alpha = args.alpha if args.alpha is not None else alpha
    fitted = dataclasses.replace(fitted, choice=fitted.choice.with_alpha(alpha))
    deltas = calibrate_scenarios(fitted.choice, validation, k=args.k)
    choice_scores = evaluate_choice(fitted.choice, validation.origin, validation.hour, validation.support, validation.actual)
    opps = validation if args.period == "validation" else build_opportunities(visits, args.period, fitted.space, max_km)

    days = [d for d in range(len(opps.days)) if opps.arrivals[d].any()]
    if args.max_days:
        days = days[: args.max_days]
    policies = args.policies.split(",")
    priced = PriceParams(eps=args.eps, lam=args.lam, theta=args.theta, a=args.plan_compliance, kappa=args.kappa,
                         guard=not args.no_guard, nowcast=not args.no_nowcast)
    records, by_day, receivers = [], [], []
    for scenario in scenarios:
        result = replay(opps, fitted, [make_policy(p, args.travel_mode, priced) for p in policies], deltas[scenario],
                        range(args.seeds), k=args.k, days=days)
        records += summarize(result, scenario)
        by_day.append(day_means(result.by_day).assign(scenario=scenario))
        receivers.append(receivers_table(result, fitted.space.venues, scenario))

    meta = {
        "data": source,
        "note": "Synthetic sample: illustrative only." if is_sample else "Real City Card data: private until approved for publication.",
        "period": args.period,
        "policies": policies,
        "priced_params": priced.as_dict() if "priced" in policies else None,
        "scenarios": {s: SCENARIOS[s] for s in scenarios},
        "seeds": args.seeds,
        "days": len(days),
        "opportunities": int(sum(len(range(*opps.rows_of_day(d).indices(len(opps)))) for d in days)),
        "k": args.k,
        "travel_mode": args.travel_mode,
        "max_km": max_km,
        "dwell_multiplier": args.dwell_multiplier,
        "capacity_quantile": args.capacity_quantile,
        "min_capacity": min_capacity,
        "venues_at_capacity_floor": int((fitted.capacity <= min_capacity).sum()),
        "venues": len(fitted.space.venues),
        "alpha": alpha,
        "alpha_grid_validation": alpha_table.round(6).to_dict(orient="records"),
        "salience_delta": {s: round(deltas[s], 6) for s in scenarios},
        "choice_model_validation": {m: {k: round(v, 6) for k, v in s.items()} for m, s in choice_scores.items()},
        "actual_venue_added_to_support_share": round(float(opps.forced.mean()), 6),
        "opportunities_with_nothing_to_show_share": round(float((~opps.feasible.any(axis=1)).mean()), 6),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps({"meta": meta, "results": records}, indent=1, allow_nan=False) + "\n")
    pd.concat(by_day).round(6).to_csv(out / "by_day.csv", index=False)
    pd.concat(receivers).round(6).to_csv(out / "receivers.csv", index=False)

    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(f"{source} data, {args.period}, {len(days)} days, {args.seeds} seeds -> {out}")
        print(table(records, HEADLINE).to_string())
    return 0


if __name__ == "__main__":
    np.seterr(all="ignore")
    raise SystemExit(main())
