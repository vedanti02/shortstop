"""Warm start on OpenHands: does a solve rate from k earlier runs make the Verified models save?

    python -I predictor/openhands_warm_start.py

The batches are openhands_check.py's (each task's first run, 500 tasks a batch). Each task's
solve rate is the mean outcome of k of its other logged runs, drawn at random (k = 0: no rate,
the default the runtime falls back to). The other runs come from the same model and scaffold,
as the baseline arm of an A/B comparison would: the case where one arm's results give the
other's task difficulty. The Verified-trained models (data/predictor/runtime/all) take the rate
as their task_rate feature; nothing is retrained.

Per batch, k and calibration (as trained; cross-fit, tool_ab_check.py): compute for the same
precision relative to full runs, exact over the stopping randomness, and the coverage of the
95% interval with tasks resampled (burn_in_check.evaluate with no burn-in), for tracking and the
learned-remaining-cost policy.

Output: predictor/results/openhands_warm_start.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from burn_in_check import evaluate
from openhands_check import one_run_per_task
from runtime import Runtime, as_dict, gold_table
from step_features import gold_info
from tool_ab_check import calibrate, predict_runs, run_arrays

from shortstop import load_trajectories

RESULTS = Path(__file__).parent / "results"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", type=Path, default=Path("data/openhands/nebius.jsonl.gz"))
    parser.add_argument("--gold", type=Path, default=Path("data/meta/swerebench_gold.parquet"))
    parser.add_argument("--runtime", type=Path, default=Path("data/predictor/runtime/all"))
    parser.add_argument("--kappas", type=Path, default=RESULTS / "cost_aware.csv")
    parser.add_argument("--ks", type=int, nargs="+", default=[0, 1, 3, 10])
    parser.add_argument("--replicates", type=int, default=400)
    args = parser.parse_args()

    trained = Runtime.load(args.runtime)
    gold = gold_info(gold_table([*trained.meta["gold_meta"], str(args.gold.resolve())]))
    all_runs = load_trajectories(args.runs)
    kept = one_run_per_task(all_runs, 500, 2)
    tasks = {task for task, _ in kept}
    outcomes: dict[str, dict[int, float]] = {}
    for (task_run, _), steps in all_runs.items():
        task, _, run = task_run.partition("@")
        if task in tasks:
            outcomes.setdefault(task, {})[int(run or 0)] = float(as_dict(steps[-1])["outcome"])
    del all_runs
    tuned = pd.read_csv(args.kappas)
    kappas = {"tracking": float(tuned.loc[tuned["rule"] == "tracking", "kappa"].mode().iloc[0]),
              "cost-aware": float(trained.meta["kappa"])}

    rows = []
    for k in args.ks:
        rng = np.random.default_rng(k)
        rates = {}
        for task, by_run in outcomes.items():
            others = sorted(by_run)[1:]  # the lowest run number is the one evaluated
            if k and others:
                pick = rng.choice(others, size=min(k, len(others)), replace=False)
                rates[task] = float(np.mean([by_run[r] for r in pick]))
        meta = {**trained.meta, "task_rate": rates}
        rt = Runtime(trained.success_models, trained.cost_model, meta, gold)
        pred = predict_runs(rt, kept)
        for cal in ["as trained", "cross-fit"]:
            p = calibrate(pred, cal)[0]
            for agent, g in p.groupby("agent"):
                F, cost, r_rel = run_arrays(g)
                lengths = g.groupby("task_id").size().sort_index().to_numpy()
                auc0 = roc_auc_score(F[:, -1], F[:, 0])
                for policy, kappa in kappas.items():
                    res = evaluate(F, cost, r_rel, lengths, 0, "as trained", policy, kappa, [k, 7], args.replicates)
                    rows.append({"k": k, "calibration": cal, "agent": agent, "auc0": auc0,
                                 "with_rate": float(np.mean([t in rates for t in g["task_id"].unique()])), **res})
        print(f"k={k} done", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "openhands_warm_start.csv", index=False)
    print(out.pivot_table(index=["policy", "calibration", "k"], columns="agent",
                          values=["relative_compute", "coverage", "auc0"]).round(3).to_string())
    print(f"wrote {RESULTS / 'openhands_warm_start.csv'}")


if __name__ == "__main__":
    main()
