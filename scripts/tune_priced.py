"""Phase 4.3: tune the priced allocation on the validation period only.

    uv run python scripts/tune_priced.py --seeds 5 --out results/real/tuning_validation

Fits once, replays ``organic``, ``random`` and ``legacy`` and one ``priced`` policy per grid point
(central scenario, all validation days). Every grid point uses the same random stream, so the
comparisons are paired. Writes ``grid.csv`` (one row per grid point, with 95% day-bootstrap
intervals), ``frontier.html`` (NOR against utility change and against top-3 receiver share) and
``choice.json`` (the point picked by the rule below).

Pick rule, fixed before the sweep (task 4.3, ``docs/dev/phase4_notes.md``): the highest NOR among points whose utility
change per opportunity is at least ``min(0, 0.5 * random's)``. The top-3 receiver share is reported
as a trade-off, not used as a filter (decision of 2026-11-24). Robustness step (added
2026-11-25, before the second sweep): candidates are taken in order of central NOR, and the first
whose validation NOR does not fall from the pessimistic to the central to the optimistic scenario is
chosen. This script cannot run on the test period.
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tourist_flow import config  # noqa: E402
from tourist_flow.allocate import PriceParams  # noqa: E402
from tourist_flow.data import load_visits  # noqa: E402
from tourist_flow.eval.crowding import MIN_CAPACITY  # noqa: E402
from tourist_flow.eval.fit import calibrate_scenarios, fit, tune_alpha  # noqa: E402
from tourist_flow.eval.metrics import summarize  # noqa: E402
from tourist_flow.eval.opportunities import build_opportunities  # noqa: E402
from tourist_flow.eval.policies import Priced, make_policy  # noqa: E402
from tourist_flow.eval.replay import replay  # noqa: E402
from tourist_flow.eval.run import SAMPLE_MIN_CAPACITY  # noqa: E402

LAMS = (0.0, 2.0, 8.0, 32.0, 128.0)
EPSS = (0.5, 1.0, 2.0)
THETAS = (0.5, 0.7, 0.9)
METRICS = ["NOR", "NOR_minus_random", "NOR_minus_legacy", "utility_change_per_opportunity", "top3_receiver_share",
           "effective_receivers", "harm_share_of_organic", "harm_floor_share_of_organic", "NOR_above_floor",
           "accepted_redirects_per_shown_list", "follow_rate", "extra_km_p90"]


def grid_name(lam: float, eps: float, theta: float) -> str:
    return f"priced_l{lam:g}_e{eps:g}_t{theta:g}"


MAX_ROBUSTNESS_CANDIDATES = 10


def candidates(grid: pd.DataFrame, random_utility: float) -> pd.DataFrame:
    """Grid points that meet the utility rule, best central NOR first."""
    floor = min(0.0, 0.5 * random_utility)
    allowed = grid[grid["utility_change_per_opportunity"] >= floor]
    if allowed.empty:
        raise SystemExit("no grid point meets the utility rule; stop and review the design")
    return allowed.sort_values(["NOR", "lam"], ascending=[False, True], kind="stable")


def scenario_nor(opps, fitted, params: PriceParams, delta: float, seeds: int, days) -> float:
    result = replay(opps, fitted, [make_policy("organic"), Priced(params)], delta, range(seeds), days=days)
    rows = result.by_day[result.by_day["policy"] == "priced"]
    return float(1 - rows["ov"].sum() / rows["ov_org"].sum())


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--data", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--max-days", type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument("--grid", default=None, help=argparse.SUPPRESS)  # "lam,eps,theta;..." for quick checks
    args = p.parse_args(argv)

    path = args.data.expanduser() if args.data else config.get_data_path()
    is_sample = path.resolve() == config.DEFAULT_DATA_PATH.resolve()
    source = "sample" if is_sample else "real"
    out = args.out or config.REPO_ROOT / "results" / source / "tuning_validation"
    min_capacity = SAMPLE_MIN_CAPACITY if is_sample else MIN_CAPACITY

    t0 = time.time()
    visits = load_visits(path)
    fitted = fit(visits, min_capacity=min_capacity)
    opps = build_opportunities(visits, "validation", fitted.space, config.DISTANCE_CAPS_KM["walk"])
    alpha, _ = tune_alpha(fitted.choice, opps)
    fitted = dataclasses.replace(fitted, choice=fitted.choice.with_alpha(alpha))
    deltas = calibrate_scenarios(fitted.choice, opps)
    delta = deltas["central"]
    days = [d for d in range(len(opps.days)) if opps.arrivals[d].any()]
    if args.max_days:
        days = days[: args.max_days]

    points = ([tuple(float(x) for x in g.split(",")) for g in args.grid.split(";")] if args.grid
              else list(itertools.product(LAMS, EPSS, THETAS)))
    policies = [make_policy("organic"), make_policy("random"), make_policy("legacy")]
    for lam, eps, theta in points:
        policy = Priced(PriceParams(lam=lam, eps=eps, theta=theta))
        policy.name = grid_name(lam, eps, theta)
        policies.append(policy)
    print(f"{source} data: fitted in {time.time() - t0:.0f} s; {len(days)} days, {args.seeds} seeds, {len(points)} grid points",
          flush=True)

    t0 = time.time()
    result = replay(opps, fitted, policies, delta, range(args.seeds), days=days)
    print(f"replayed in {time.time() - t0:.0f} s", flush=True)
    records = pd.DataFrame(summarize(result, "central"))
    records = records[records["metric"].isin(METRICS)]

    def row(name: str) -> dict:
        sub = records[records["policy"] == name].set_index("metric")
        out_row = {m: sub.at[m, "value"] if m in sub.index else np.nan for m in METRICS}
        for m in ("NOR", "NOR_minus_random", "NOR_minus_legacy"):
            if m in sub.index:
                out_row[f"{m}_low"], out_row[f"{m}_high"] = sub.at[m, "ci_low"], sub.at[m, "ci_high"]
        return out_row

    baselines = pd.DataFrame([{"policy": b, **row(b)} for b in ("random", "legacy")])
    grid = pd.DataFrame([{"policy": grid_name(*pt), "lam": pt[0], "eps": pt[1], "theta": pt[2], **row(grid_name(*pt))}
                         for pt in points])
    random_utility = float(baselines.set_index("policy").at["random", "utility_change_per_opportunity"])
    robustness = []
    chosen = None
    for _, cand in candidates(grid, random_utility).head(MAX_ROBUSTNESS_CANDIDATES).iterrows():
        params = PriceParams(lam=cand["lam"], eps=cand["eps"], theta=cand["theta"])
        pess = scenario_nor(opps, fitted, params, deltas["pessimistic"], args.seeds, days)
        opt = scenario_nor(opps, fitted, params, deltas["optimistic"], args.seeds, days)
        ok = pess <= cand["NOR"] <= opt
        robustness.append({"lam": cand["lam"], "eps": cand["eps"], "theta": cand["theta"], "NOR_pessimistic": pess,
                           "NOR_central": cand["NOR"], "NOR_optimistic": opt, "passes": bool(ok)})
        print(f"robustness lam={cand['lam']:g} eps={cand['eps']:g} theta={cand['theta']:g}: "
              f"{pess:.4f} / {cand['NOR']:.4f} / {opt:.4f} -> {'pass' if ok else 'fail'}", flush=True)
        if ok:
            chosen = cand
            break
    if chosen is None:
        raise SystemExit("no candidate passes the robustness step; stop and review the design")

    out.mkdir(parents=True, exist_ok=True)
    pd.concat([baselines, grid], ignore_index=True).round(6).to_csv(out / "grid.csv", index=False)
    choice = {
        "data": source, "period": "validation", "scenario": "central", "seeds": args.seeds, "days": len(days),
        "min_capacity": min_capacity, "alpha": alpha, "salience_delta": delta,
        "rule": "highest NOR with utility change per opportunity >= min(0, 0.5 * random's)",
        "random_utility_change": random_utility, "utility_floor": min(0.0, 0.5 * random_utility),
        "robustness_rule": "first candidate (by central NOR) with NOR pessimistic <= central <= optimistic",
        "robustness": robustness,
        "chosen": {"lam": float(chosen["lam"]), "eps": float(chosen["eps"]), "theta": float(chosen["theta"])},
        "chosen_metrics": {m: (None if pd.isna(chosen[m]) else float(chosen[m])) for m in METRICS},
        "grid": {"lam": [p[0] for p in points], "eps": [p[1] for p in points], "theta": [p[2] for p in points]},
    }
    (out / "choice.json").write_text(json.dumps(choice, indent=1) + "\n")
    _plot(grid, baselines, chosen, out / "frontier.html")

    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_rows", 100):
        cols = ["lam", "eps", "theta", "NOR", "NOR_minus_legacy", "utility_change_per_opportunity", "top3_receiver_share",
                "harm_share_of_organic", "harm_floor_share_of_organic"]
        print(baselines[["policy", "NOR", "utility_change_per_opportunity", "top3_receiver_share", "harm_share_of_organic"]]
              .round(4).to_string(index=False))
        print(grid.sort_values("NOR", ascending=False)[cols].round(4).to_string(index=False))
        print(f"chosen: lam={chosen['lam']:g} eps={chosen['eps']:g} theta={chosen['theta']:g} -> {out}")
    return 0


def _plot(grid: pd.DataFrame, baselines: pd.DataFrame, chosen: pd.Series, path: Path) -> None:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=1, cols=2, subplot_titles=("NOR against utility change", "NOR against top-3 receiver share"))
    label = [f"lam {r.lam:g}, eps {r.eps:g}, theta {r.theta:g}" for r in grid.itertuples()]
    for col, x in ((1, "utility_change_per_opportunity"), (2, "top3_receiver_share")):
        fig.add_trace(go.Scatter(x=grid[x], y=grid["NOR"], mode="markers", text=label, name="priced grid",
                                 marker={"color": grid["lam"], "colorscale": "Viridis", "showscale": col == 1},
                                 showlegend=col == 1), row=1, col=col)
        fig.add_trace(go.Scatter(x=baselines[x], y=baselines["NOR"], mode="markers+text", text=baselines["policy"],
                                 textposition="top center", marker={"symbol": "x", "size": 11, "color": "black"},
                                 name="baselines", showlegend=col == 1), row=1, col=col)
        fig.add_trace(go.Scatter(x=[chosen[x]], y=[chosen["NOR"]], mode="markers", name="chosen",
                                 marker={"symbol": "star", "size": 16, "color": "red"}, showlegend=col == 1), row=1, col=col)
    fig.add_vline(x=0.25, line_dash="dot", row=1, col=2, annotation_text="25% target")
    fig.update_xaxes(title_text="utility change per opportunity", row=1, col=1)
    fig.update_xaxes(title_text="top-3 receiver share", row=1, col=2)
    fig.update_yaxes(title_text="NOR (validation, central)")
    fig.write_html(path, include_plotlyjs="cdn")


if __name__ == "__main__":
    np.seterr(all="ignore")
    raise SystemExit(main())
