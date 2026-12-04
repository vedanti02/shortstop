"""Does the predictor save compute on OpenHands runs? An offline check on logged runs.

    python predictor/convert_openhands.py nebius --max-runs 12000    # the logged runs
    python -I predictor/openhands_check.py                             # models in data/predictor/runtime/all
    python -I predictor/openhands_check.py --runtime data/predictor/runtime/openhands \\
        --runs data/openhands/nebius_eval12k.jsonl.gz --name openhands_trained \\
        --kappas predictor/results/openhands_cost_aware.csv           # models trained on OpenHands runs

The runs are Nebius's OpenHands trajectories (Qwen3-Coder-480B, OpenHands 0.54, SWE-rebench
tasks): another scaffold, another model and other tasks than the 37 mini-swe-agent submissions
on SWE-bench Verified the runtime models were trained on. Steps are rendered as the OpenHands
plug-in renders live ones (predictor/convert_openhands.py; openhands_plugin follows it), and
predictions are made as runtime.py makes them live, as in tool_ab_check.py.

One run per task is kept (the lowest run number), and the tasks are cut into batches of
--batch tasks, each treated as one evaluation of one agent. For each batch, with tasks
resampled as in balanced.py's simulate(): the compute needed for the reported interval width
relative to full runs, and the coverage, for tracking and for the runtime's standard and
balanced designs, under three calibrations (tool_ab_check.py):

    as trained   no shift
    cross-fit    each half of a batch's tasks gets the logit shift the other half's outcomes give
    oracle       the shift from the batch's own outcomes: a bound, not a method

Caveats. The dataset logs no token usage, so cost is characters / 4. The tasks are not Verified
tasks, so the task's solve rate and cost features fall back to their defaults and only the gold
patch features know the task. All runs come from one model.

Output: predictor/results/openhands_{signal,designs}.csv
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from balanced import simulate
from runtime import Runtime, gold_table
from step_features import gold_info
from tool_ab_check import (
    SHOWN,
    calibrate,
    geo,
    largest_gap_to_runtime,
    predict_runs,
    run_arrays,
    select,
    signal,
)

from shortstop import load_trajectories

RESULTS = Path(__file__).parent / "results"
SHOWN = {**SHOWN, "balanced design": ("cost-aware", "equal-chance B=50", "design + fpc + later steps")}
CALIBRATIONS = ["as trained", "cross-fit", "oracle"]


def one_run_per_task(runs: dict, batch: int, batches: int) -> dict:
    """{(task, "openhands-batch-<i>"): steps}: each task's first run, in batches of `batch` tasks."""
    first = {}
    for (task_run, _), steps in sorted(runs.items()):
        task, _, run = task_run.partition("@")
        if task not in first or int(run or 0) < first[task][0]:
            first[task] = (int(run or 0), steps)
    tasks = sorted(first)[: batch * batches]
    if len(tasks) < batch:
        raise SystemExit(f"only {len(tasks)} tasks; convert more runs or lower --batch")
    kept = {}
    for i, task in enumerate(tasks[: len(tasks) // batch * batch]):
        agent = f"openhands-batch-{i // batch}"
        kept[(task, agent)] = [replace(s, task_id=task, agent=agent) for s in first[task][1]]
    return kept


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", type=Path, default=Path("data/openhands/nebius.jsonl.gz"))
    parser.add_argument("--gold", type=Path, default=Path("data/meta/swerebench_gold.parquet"))
    parser.add_argument("--batch", type=int, default=500, help="tasks per evaluation")
    parser.add_argument("--batches", type=int, default=2)
    parser.add_argument("--replicates", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--runtime", type=Path, default=Path("data/predictor/runtime/all"),
                        help="the models to check (openhands_predictor.py exports OpenHands-trained ones)")
    parser.add_argument("--name", default="openhands", help="output: results/<name>_{signal,designs}.csv")
    parser.add_argument("--calibrations", nargs="+", default=CALIBRATIONS,
                        choices=[*CALIBRATIONS, "cross-fit slope", "cross-fit frozen", "cross-fit guarded"],
                        help="'cross-fit slope' also fits a slope in [0, 1] (runtime.logit_line)")
    parser.add_argument("--kappas", type=Path, default=RESULTS / "cost_aware.csv",
                        help="tuned kappas; the tracking policy uses the most common one")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()

    trained = Runtime.load(args.runtime)
    # with the Verified table, as step_features.py reads them: the SWE-rebench table has no FAIL_TO_PASS column
    gold = gold_info(gold_table([*trained.meta["gold_meta"], str(args.gold.resolve())]))
    rt = Runtime(trained.success_models, trained.cost_model, trained.meta, gold)
    runs = one_run_per_task(load_trajectories(args.runs), args.batch, args.batches)
    with_gold = sum(task in rt.gold for task, _ in runs)
    pred = predict_runs(rt, runs)
    gap = largest_gap_to_runtime(rt, runs, pred)
    steps = pred.groupby(["agent", "task_id"]).size()
    print(f"{len(runs)} runs in batches of {args.batch} ({with_gold} with a gold patch), {len(pred)} step "
          f"prefixes, median {steps.median():.0f} steps per run; largest gap to Runtime.predict on 3 runs: {gap:.1e}")

    cals = args.calibrations
    variants = {c: calibrate(pred, c) for c in cals}
    sig = pd.concat([signal(variants[c][0], c) for c in cals if c != "oracle"], ignore_index=True)
    sig.to_csv(RESULTS / f"{args.name}_signal.csv", index=False)
    cols = ["brier_0.0", "brier_0.25", "brier_0.5", "brier_0.75", "auc_0.0", "auc_0.5"]
    ref = pd.read_csv(RESULTS / "lgbm_gold_loao_signal.csv")
    print("\n1. Prediction quality at 0, 25, 50 and 75% of each run")
    print("   37 training agents, each held out: " + ", ".join(f"{c} {ref[c].mean():.3f}" for c in cols))
    print(sig[["agent", "calibration", "solve_rate", "mean_f0", *cols]].round(3).to_string(index=False))

    tuned = pd.read_csv(args.kappas)
    kappas = {"tracking": float(tuned.loc[tuned["rule"] == "tracking", "kappa"].mode().iloc[0]),
              "cost-aware": float(rt.meta["kappa"])}
    agents = sorted(pred["agent"].unique())
    jobs = [(a, *run_arrays(variants[c][0][variants[c][0]["agent"] == a]), kappas, args.replicates, [], i, [50])
            for c in cals for i, a in enumerate(agents)]
    labels = [c for c in cals for _ in agents]
    with Pool(args.workers) as pool:
        out = pool.map(simulate, jobs)
    des = pd.DataFrame([{"calibration": c, **row} for c, rows in zip(labels, out) for row in rows])
    des.to_csv(RESULTS / f"{args.name}_designs.csv", index=False)

    ref = pd.read_csv(RESULTS / "balanced.csv")
    print(f"\n2. One batch at a time ({args.replicates} resampled replicates; kappa {kappas['tracking']:.3f} "
          f"tracking, {kappas['cost-aware']:.3f} learned cost): compute for the reported width (coverage)")
    print(f"   {'':30s}" + "".join(f"{a.removeprefix('openhands-'):>16s}" for a in agents) + "   37 agents, 500 tasks")
    for c in cals:
        shifts = variants[c][1]
        note = ", ".join(" / ".join(f"{d:+.2f}" for d in shifts[a]) for a in agents) if shifts else ""
        kind = "slopes" if c == "cross-fit slope" else "shifts"
        print(f"   {c}" + (f" ({kind}: {note})" if note else ""))
        for label, key in SHOWN.items():
            q, r = select(des[des["calibration"] == c], *key).set_index("agent"), select(ref, *key)
            cells = "".join(f"{q.loc[a, 'relative_compute_reported']:9.0%} ({q.loc[a, 'coverage']:.0%})" for a in agents)
            print(f"     {label:28s}{cells}   {geo(r['relative_compute_reported']):.1%} ({r['coverage'].mean():.0%})")


if __name__ == "__main__":
    main()
