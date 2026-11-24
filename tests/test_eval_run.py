import json

import pandas as pd

from tourist_flow.eval.run import main


def test_runner_writes_the_three_outputs(tmp_path):
    out = tmp_path / "results"
    code = main(["--policies", "organic,random,oracle", "--scenario", "central,optimistic", "--seeds", "2",
                 "--max-days", "4", "--out", str(out)])
    assert code == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["meta"]["data"] == "sample" and summary["meta"]["min_capacity"] == 1.0
    assert set(summary["meta"]["salience_delta"]) == {"central", "optimistic"}
    metrics = {(r["policy"], r["scenario"], r["metric"]) for r in summary["results"]}
    assert ("random", "central", "NOR") in metrics and ("oracle", "optimistic", "oracle_gap_closed") in metrics
    by_day = pd.read_csv(out / "by_day.csv")
    assert set(by_day["policy"]) == {"organic", "random", "oracle"} and by_day["date"].nunique() == 4
    assert {"venue", "share"} <= set(pd.read_csv(out / "receivers.csv").columns)


def test_the_test_period_is_held_out(tmp_path, capsys):
    assert main(["--period", "test", "--out", str(tmp_path)]) == 2
    assert "held out" in capsys.readouterr().err
    assert not any(tmp_path.iterdir())
