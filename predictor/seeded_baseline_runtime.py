"""A predictor runtime warm-started by one earlier run of the same agent: the A/B case, live.

    python -I predictor/seeded_baseline_runtime.py build   # -> data/predictor/runtime/seeded_baseline/
    python -I predictor/seeded_baseline_runtime.py check   # offline replay -> results/seeded_baseline_runtime*.csv

seeded_runtime.py seeds 100 brand-new tasks with three scout agents. Here the only thing the runtime
knows about the 100 tasks is how one earlier run of the agent itself did on each: the baseline arm's
full run of Nov 23 (data/tool_ab/qwen-baseline.jsonl), as an A/B test has before its variant arms
run (Vedanti's warm start with k = 1, from the agent's own earlier run; NEW_TASKS.md section 4).

build
    As seeded_runtime.py build, with one reference agent in place of the three scouts while training:
    the Verified agent whose solve rate on the 400 other tasks is closest to the baseline run's on the
    100 tasks (REF), so the models learn how far to trust a pass or a fail of an agent of about that
    strength. The other 36 agents' runs of the 400 other tasks are trained on, with REF's result and
    relative cost as each task's task_rate and task_cost; no run of the 100 tasks and no REF run is.
    meta.json then holds the baseline run's result (0 or 1) and relative log cost on each of the 100
    tasks as task_rate and task_cost.

check
    Replays the Qwen full runs that would follow the baseline (descriptions, search, compressed and the
    second baseline run) through this runtime, the scout-seeded one and data/predictor/runtime/all,
    each calibrated by one logit shift from the baseline run's outcomes, as the live runs are
    (run_arm.py --calibrate-from tool_ab/calibration/qwen-baseline.json): the standard design,
    resampled batches, compute for the reported width relative to full runs, coverage, step-0 AUC.
    The baseline run itself is not scored: its own results are this runtime's task history. Also
    loads the runtime as run_arm.py --stop does and checks that it answers every logged step of the
    compressed run as the replay does.

The live runs (in the same way as the scout-seeded one, results/live_seeded_search.md):

    python tool_ab/run_arm.py --arm search --slice 0:100 -w 16 --stop \\
        --runtime data/predictor/runtime/seeded_baseline \\
        --calibrate-from tool_ab/calibration/qwen-baseline.json -o data/live_warm/ab_search/runs/search
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "coverage"))
sys.path.insert(0, str(HERE))
import seeded_runtime as sr
from balanced import simulate
from cost_aware import fit_reg, task_cost
from export import BLOCK, FEATURES, FLOOR, task_tables
from plugin_adapter import read_outcomes
from runtime import Runtime, shift_probabilities
from tool_ab_check import largest_gap_to_runtime, predict_runs, run_arrays
from train_lgbm import GROUPS, add_task_rate, fit

from shortstop import load_trajectories

RUNTIME_DIR = Path("data/predictor/runtime/seeded_baseline")
BASELINE = "qwen-baseline"
CALIBRATION = Path("tool_ab/calibration/qwen-baseline.json")  # what the live runs calibrate from
SCORED = ["qwen-descriptions", "qwen-search", "qwen-compressed", "qwen-baseline-2"]
RUNTIMES = {"own earlier run": RUNTIME_DIR, "3 scouts": sr.RUNTIME_DIR, "known tasks": sr.KNOWN_DIR}


def baseline_tables(new: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The baseline run's result and relative log cost on each seeded task (one-column frames)."""
    runs = load_trajectories(sr.at(sr.RUNS[BASELINE]))
    result, tokens = {}, {}
    for (task, _), steps in runs.items():
        last = steps[-1]
        result[task] = float(last["outcome"] if isinstance(last, dict) else last.outcome)
        tokens[task] = sum((s["tokens_in"] + s["tokens_out"]) if isinstance(s, dict) else (s.tokens_in + s.tokens_out)
                           for s in steps)
    if set(result) != set(new):
        raise SystemExit(f"the baseline run covers {len(set(result) & set(new))} of the {len(new)} seeded tasks")
    log_cost = np.log(pd.Series(tokens).reindex(new).clip(lower=1))
    return (pd.DataFrame({BASELINE: pd.Series(result).reindex(new)}),
            pd.DataFrame({BASELINE: log_cost - log_cost.mean()}))


def build(seed: int = 0) -> None:
    start = time.time()
    features = pd.read_pickle(sr.at(FEATURES)).sort_values(["agent", "task_id", "k"]).reset_index(drop=True)
    features["task"] = features["task_id"]
    outcomes = features[features["k"] == 0].pivot(index="task_id", columns="agent", values="outcome").dropna()
    new = sr.seeded_tasks()
    train_tasks = [t for t in outcomes.index if t not in set(new)]
    if len(new) != 100 or not set(new) <= set(outcomes.index):
        raise SystemExit(f"expected 100 seeded tasks among the {len(outcomes)} Verified tasks")
    base_result, base_cost = baseline_tables(new)
    target = float(base_result[BASELINE].mean())
    strength = outcomes.loc[train_tasks].mean()
    ref = str((strength - target).abs().sort_values(kind="stable").index[0])

    agents = [a for a in sorted(outcomes.columns) if a != ref]
    d = features[features["agent"].isin(agents) & features["task"].isin(train_tasks)].copy()
    if d["task"].isin(new).any() or (d["agent"] == ref).any():
        raise SystemExit("a seeded task or a reference run leaked into training")
    run = d.groupby(["agent", "task_id"], sort=False)["next_cost"]
    d["log_remaining"] = np.log1p(run.transform(lambda s: s[::-1].cumsum()[::-1]))
    d["task_rate"] = add_task_rate(d, outcomes.loc[train_tasks], [ref], leave_own_out=False)
    d["task_cost"] = task_cost(d, sr.relative_log_cost(features, [ref], train_tasks), [ref], crossfit=False)
    if d[["task_rate", "task_cost"]].isna().any().any():
        raise SystemExit("a training task lacks the reference agent's result")

    success_cols, cost_cols = GROUPS["gold"], GROUPS["gold"] + ["task_cost"]
    cost = fit_reg(d.sample(min(len(d), sr.COST_ROWS), random_state=seed), cost_cols, "log_remaining", seed)
    success = fit(d, success_cols, None, seed)
    tuned = pd.read_csv(sr.RESULTS / "cost_aware.csv")  # export.py's kappa, as seeded_runtime.py uses
    kappa = float(tuned.loc[tuned["rule"] == "+ predicted cost", "kappa"].mode().iloc[0])
    out = sr.at(RUNTIME_DIR)
    out.mkdir(parents=True, exist_ok=True)
    success.save_model(str(out / "success.txt"), num_iteration=success.best_iteration)
    cost.save_model(str(out / "cost.txt"), num_iteration=cost.best_iteration)
    meta = {"success_features": success_cols, "cost_features": cost_cols, "success_models": ["success.txt"],
            **task_tables(base_result, [BASELINE], base_cost, d),
            "kappa": kappa, "floor": FLOOR, "block": BLOCK, "training_agents": agents, "gold_meta": sr.GOLD_META,
            "training_data": str(FEATURES),
            "seeding": {"earlier_run": str(sr.RUNS[BASELINE]), "reference_agent": ref,
                        "reference_solve_rate_400": round(float(strength[ref]), 4),
                        "earlier_run_solve_rate": round(target, 4), "tasks_file": str(sr.TASKS_FILE),
                        "slice": sr.SLICE, "tasks": len(new), "training_tasks": len(train_tasks),
                        "training_rows": len(d), "built_by": "predictor/seeded_baseline_runtime.py build",
                        "note": "task_rate and task_cost are one earlier run of the agent (the baseline arm) on "
                                "the seeded tasks; the models trained with one reference agent's result on the "
                                "other 400 tasks; no run of a seeded task and no reference run was trained on"}}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))

    rt = Runtime.load(out)
    f0 = pd.Series({t: rt.predict(t, rt.tracker(t))[0] for t in new})
    rate = pd.Series(meta["task_rate"]).reindex(f0.index)
    print(f"wrote {RUNTIME_DIR}: reference agent {ref} (solve rate {strength[ref]:.3f} on the 400 other tasks; "
          f"the baseline run {target:.3f} on the 100), {len(agents)} training agents, {len(d):,} rows, kappa "
          f"{kappa:.4f}, trees {success.best_iteration} (success) / {cost.best_iteration} (cost), "
          f"{time.time() - start:.0f}s")
    print(f"step-0 prediction before calibration: {f0[rate == 1].mean():.3f} where the baseline passed, "
          f"{f0[rate == 0].mean():.3f} where it failed")


def check(replicates: int, workers: int) -> None:
    rts = {name: Runtime.load(sr.at(path)) for name, path in RUNTIMES.items()}
    new = set(sr.seeded_tasks())
    if set(rts["own earlier run"].meta["task_rate"]) != new:
        raise SystemExit(f"{RUNTIME_DIR} is not built: run build first")
    base = read_outcomes(sr.at(sr.RUNS[BASELINE]))
    live_file = read_outcomes(sr.at(CALIBRATION))
    if base != live_file:
        raise SystemExit(f"{CALIBRATION} and {sr.RUNS[BASELINE]} disagree: the replay would not match the live runs")
    runs = {key: steps for key, steps in sr.load_runs().items() if key[1] in SCORED}
    labels, jobs, signal, preds = [], [], [], {}
    for rname, rt in rts.items():
        pred = predict_runs(rt, runs)
        shift = rt.calibrate(base).shift
        gap = max(largest_gap_to_runtime(rt, runs, pred, s) for s in (0.0, shift))
        if gap > 1e-6:
            raise SystemExit(f"{rname}: the batched predictions differ from Runtime.predict ({gap:.1e})")
        preds[rname] = pred
        kappas = sr.kappas_for(rt)
        for i, run in enumerate(SCORED):
            g = pred[pred["agent"] == run]
            h = g.assign(f=shift_probabilities(g["f"].to_numpy(), shift))
            first = h[h["k"] == 0]
            labels.append({"runtime": rname, "run": run, "shift": shift})
            signal.append({**labels[-1], "solve_rate": first["outcome"].mean(), "mean_f0": first["f"].mean(),
                           "auc_0": roc_auc_score(first["outcome"], first["f"]),
                           "brier_0": float(((first["f"] - first["outcome"]) ** 2).mean())})
            jobs.append((f"{rname}|{run}", *run_arrays(h), kappas, replicates, [], i))  # same seed per run
    with Pool(workers) as pool:
        results = pool.map(simulate, jobs)
    rows = [{**lab, **{k: v for k, v in r.items() if k != "agent"}} for lab, res in zip(labels, results) for r in res]
    designs, signal = pd.DataFrame(rows), pd.DataFrame(signal)
    designs.to_csv(sr.RESULTS / "seeded_baseline_runtime_designs.csv", index=False)
    signal.to_csv(sr.RESULTS / "seeded_baseline_runtime_signal.csv", index=False)

    s = sr.standard(designs).merge(signal[["runtime", "run", "auc_0"]], on=["runtime", "run"])
    summary = s.groupby("runtime", sort=False).agg(
        compute_geo=("relative_compute_reported", sr.geo), compute_worst=("relative_compute_reported", "max"),
        coverage=("coverage", "mean"), worst_coverage=("coverage", "min"), tokens=("cost_fraction", "mean"),
        auc_0=("auc_0", "mean")).reset_index()
    summary.to_csv(sr.RESULTS / "seeded_baseline_runtime_summary.csv", index=False)

    sr.RUNTIME_DIR = RUNTIME_DIR  # live_path loads seeded_runtime's RUNTIME_DIR the way run_arm.py does
    sr.WORK = Path("data/predictor/seeded_baseline_runtime")
    sr.at(sr.WORK).mkdir(parents=True, exist_ok=True)
    # the compressed arm: the search run of Nov 23 has 99 tasks, and the replay scales remaining cost
    # by its batch while the plug-in scales by the 100 planned tasks (reach then differs by about 5e-4)
    live = sr.live_path(preds["own earlier run"], runs, run="qwen-compressed")
    (sr.at(sr.WORK) / "live_path_check.json").write_text(json.dumps(live, indent=1))

    pd.set_option("display.width", 250)
    print(f"\nStandard design (the plug-in's), {replicates} resampled batches, calibrated from the baseline run:")
    per_run = s.pivot_table(index="runtime", columns="run", values="relative_compute_reported", sort=False)[SCORED]
    print(per_run.round(3).to_string())
    print(summary.round(3).to_string(index=False))
    print("wrote predictor/results/seeded_baseline_runtime_{designs,signal,summary}.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("what", choices=["build", "check"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--replicates", type=int, default=4000, help="check: resampled batches per run")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.what == "build":
        build(args.seed)
    else:
        check(args.replicates, args.workers)


if __name__ == "__main__":
    main()
