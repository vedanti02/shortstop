"""Learning the new agent's strength during the batch: TITRATE's online ability inside the roulette estimator.

    python -I predictor/online_calibration.py                      # all three testbeds
    python -I predictor/online_calibration.py --testbeds qwen      # one of qwen, verified, new3

TITRATE (an ICLR 2027 submission) estimates a new agent's IRT ability from the tasks run so far and
uses it to predict the rest. Under a Rasch model whose task offsets are the predictor's step-0
logits, that ability is one logit shift of the predictor: the shift Runtime.calibrate fits from an
earlier run of the agent (run_arm.py --calibrate-from). Here the shift is learned during the batch
instead, so no earlier run of the agent is needed:

    The tasks are run in a random order. Before task i, the shift theta_i is the agent's Rasch
    ability fitted on the runs that finished before i: the maximum a posteriori shift of
    sigmoid(step-0 logit + theta) against their 0/1 outcomes, each finished run weighted by one
    over its chance of finishing (the runs that finish are not a random sample: uncertain runs
    continue more often), the weights scaled to sum to the number of finished runs, with a normal
    prior N(0, sd^2) on theta (0 = the predictor as trained). Task i's predictions and reach
    probabilities use theta_i, fixed before it starts, so its roulette estimate is still unbiased
    for its outcome given the past (the estimate minus the outcome is a martingale difference),
    the batch mean is unbiased, and the usual interval applies (martingale CLT, as in active
    statistical inference). Only the predictions of real steps are shifted, never the outcome.

    A first version matched the mean prediction to the running mean of the roulette estimates.
    Those are unbiased but heavy-tailed (a surprise kept alive at the 5% floor counts about 20
    times), so the learned shift swung widely: on the Qwen runs it was still 1.5 logits from the
    oracle after 100 tasks and cost 96-98% of full runs. Finished runs' outcomes are bounded.

Variants (the same resampled tasks, order and uniforms in every variant of a replicate):
    none                 the predictor as trained
    earlier run          one shift from an earlier run's outcomes, as the live runs calibrate (Qwen
                         only: the run that would come first, seeded_runtime.EARLIER)
    online               the shift learned during the batch (prior sd 2 logits)
    online + explore B   the same, with each task's reach probabilities at least min(1, B / i) for
                         the i-th task: the first tasks finish and teach the shift (TITRATE's early
                         information gathering, kept random)
    oracle               the shift fitted on the agent's own outcomes on all its tasks: a bound, not
                         a method (it uses the outcomes being estimated)
    online, prior sd 1/4 sensitivity of online to the prior (Qwen only)
    earlier run, then online   online with the prior centred on the earlier run's shift instead of 0,
                         sd 0.5 logits (a shift from 100 earlier runs is uncertain by about 0.25,
                         plus the difference between arms; 0.25 and 1 as sensitivity): the earlier
                         run's calibration, refined by the batch's own finished runs (Qwen only)

Testbeds:
    qwen      the five Qwen3-Coder-30B full runs of tasks 0-100 (seeded_runtime.RUNS) through the
              scout-seeded runtime (tasks new to the predictor) and runtime/all (known tasks), with
              the cost-aware policy at the runtime's kappa: the live design
    verified  the 37 Verified agents, each held out, on known tasks (cost_aware_inputs.pkl), with the
              tracking policy at cost_aware.py's tuned kappa
    new3      the 34 agents other than the scouts on brand-new tasks seeded by 3 scouts
              (new_tasks.py --scouts cheapest --priors 3 predictions), tracking policy as above

Compute is for the reported width relative to full runs, as in baselines.py: (half-width / 1.96)^2
n paid / (var y full cost); "actual" uses the spread of the replicate means instead. Coverage is of
the 95% interval with tasks resampled with replacement.
Output: predictor/results/online_calibration.csv (one row per testbed, predictor, run or agent and
variant) and online_calibration_summary.csv.
"""

from __future__ import annotations

import argparse
import os
import sys
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "coverage"))
sys.path.insert(0, str(HERE))
import stopping
from balanced import Z, reach_for
from cost_aware import pad
from experiments import pad_runs
from runtime import HI, LO, logit_shift

RESULTS = HERE / "results"
DATA = HERE.parent / "data" / "predictor"
# (name, prior sd, B, prior centre: a fixed variant's shift, or None for 0)
ONLINE = [("online", 2.0, 0, None), ("online + explore 2", 2.0, 2, None), ("online + explore 5", 2.0, 5, None)]
SENSITIVITY = [("online, prior sd 1", 1.0, 0, None), ("online, prior sd 4", 4.0, 0, None)]
HYBRID = [("earlier run, then online", 0.5, 0, "earlier run"),
          ("earlier run, then online, sd 0.25", 0.25, 0, "earlier run"),
          ("earlier run, then online, sd 1", 1.0, 0, "earlier run")]
NEWTON_STEPS = 6


def arrays(g: pd.DataFrame, cost_model: bool) -> tuple[np.ndarray, ...]:
    """(F, cost, r_rel, lengths) for one agent's rows, tasks in sorted order."""
    F, cost = pad_runs(g)
    lengths = g.groupby("task_id", sort=True).size().to_numpy()
    if cost_model:
        r_hat = pad(g, "r_hat", 1.0)
        r_rel = r_hat / r_hat[:, 0].mean()
    else:
        r_rel = np.ones_like(cost)
    return F, cost, r_rel, lengths


def tracking_kappa() -> float:
    tuned = pd.read_csv(RESULTS / "cost_aware.csv")
    return float(tuned.loc[tuned["rule"] == "tracking", "kappa"].mode().iloc[0])


def seed_of(*names: str) -> list[int]:
    return [zlib.crc32(n.encode()) for n in names]


def qwen_jobs(replicates: int) -> list[tuple]:
    import seeded_runtime as sr
    from plugin_adapter import read_outcomes
    from runtime import Runtime
    from tool_ab_check import predict_runs

    runs = sr.load_runs()
    outcomes = {name: read_outcomes(sr.at(path)) for name, path in sr.RUNS.items()}
    jobs = []
    for pname, path in [("scout-seeded (new tasks)", sr.RUNTIME_DIR), ("known tasks", sr.KNOWN_DIR)]:
        rt = Runtime.load(sr.at(path))
        pred = predict_runs(rt, runs)
        for run in sr.RUNS:
            F, cost, r_rel, lengths = arrays(pred[pred["agent"] == run], cost_model=True)
            fixed = {"none": 0.0, "earlier run": rt.calibrate(outcomes[sr.EARLIER[run]]).shift,
                     "oracle": logit_shift(F[:, 0], F[:, -1])}
            meta = {"testbed": "qwen", "predictor": pname, "unit": run, "policy": "cost-aware"}
            jobs.append((meta, F, cost, r_rel, lengths, "cost-aware", float(rt.meta["kappa"]), fixed,
                         ONLINE + SENSITIVITY + HYBRID, replicates, seed_of("qwen", run)))
    return jobs


def verified_jobs(replicates: int) -> list[tuple]:
    rows = pd.read_pickle(DATA / "cost_aware_inputs.pkl")
    kappa, jobs = tracking_kappa(), []
    for agent, g in rows.groupby("agent", sort=True):
        F, cost, r_rel, lengths = arrays(g, cost_model=True)
        fixed = {"none": 0.0, "oracle": logit_shift(F[:, 0], F[:, -1])}
        meta = {"testbed": "verified", "predictor": "known tasks (held-out agent)", "unit": agent,
                "policy": "tracking"}
        jobs.append((meta, F, cost, r_rel, lengths, "tracking", kappa, fixed, ONLINE, replicates,
                     seed_of("verified", agent)))
    return jobs


def new3_jobs(replicates: int) -> list[tuple]:
    from seeded_runtime import SCOUTS

    rows = pd.read_pickle(DATA / "new_tasks" / "predictions_new_p3_scouts-cheapest.pkl")
    kappa, jobs = tracking_kappa(), []
    for agent, g in rows.groupby("agent", sort=True):
        if agent in SCOUTS:
            continue
        F, cost, r_rel, lengths = arrays(g, cost_model=False)
        fixed = {"none": 0.0, "oracle": logit_shift(F[:, 0], F[:, -1])}
        meta = {"testbed": "new3", "predictor": "brand-new tasks, 3 scouts", "unit": agent, "policy": "tracking"}
        jobs.append((meta, F, cost, r_rel, lengths, "tracking", kappa, fixed, ONLINE, replicates,
                     seed_of("new3", agent)))
    return jobs


def simulate(job: tuple) -> list[dict]:
    meta, F, cost, r_rel, lengths, policy, kappa, fixed, online, R, seed = job
    rng = np.random.default_rng(seed)
    n, T = cost.shape
    y = F[:, -1]
    target, var_y, full = y.mean(), y.var(), cost.sum(axis=1).mean()
    paid_table = np.concatenate([np.zeros((n, 1)), np.cumsum(cost, axis=1)], axis=1)
    real = np.arange(T)[None, :] < lengths[:, None]  # prediction columns of real steps
    zf = logit(np.clip(F[:, :T], LO, HI))
    idx = rng.integers(0, n, (R, n))  # resampled tasks, in the order they run
    u = rng.random((R, n))
    rows: list[dict] = []

    def shifted(tasks: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """F rows of these tasks with each row's real predictions moved by its shift."""
        out = F[tasks].copy()
        moved = np.clip(expit(zf[tasks] + theta[:, None]), LO, HI)
        out[:, :T] = np.where(real[tasks], moved, out[:, :T])
        return out

    def summary(name: str, est: np.ndarray, paid: np.ndarray, extra: dict) -> dict:
        mean = est.mean(axis=1)
        half = Z * est.std(axis=1, ddof=1) / np.sqrt(n)
        return {**meta, "variant": name, "kappa": kappa, "tasks": n, "true_rate": target,
                "coverage": float((np.abs(mean - target) <= half).mean()), "half_width": float(half.mean()),
                "bias": float(mean.mean() - target), "rmse": float(np.sqrt(((mean - target) ** 2).mean())),
                "cost_fraction": float(paid.mean() / full),
                "relative_compute": float((half.mean() / Z) ** 2 * n * paid.mean() / (var_y * full)),
                "relative_compute_actual": float(mean.var() * n * paid.mean() / (var_y * full)), **extra}

    for name, theta in fixed.items():
        Fs = shifted(np.arange(n), np.full(n, theta))
        reach = reach_for(Fs, cost, r_rel, policy, kappa)
        table = stopping.estimate_table(Fs, reach)
        est, paid = np.empty((R, n)), np.empty((R, n))
        for s in range(0, R, 50):
            ii = idx[s:s + 50]
            steps = stopping.sample_stop_steps(reach[ii], u[s:s + 50])
            est[s:s + 50], paid[s:s + 50] = table[ii, steps], paid_table[ii, steps]
        rows.append(summary(name, est, paid, {"theta_end": float(theta)}))

    z0 = zf[idx, 0]  # (R, n) step-0 logits of each replicate's tasks, in run order
    yt = y[idx]  # their outcomes, read only once a run has finished
    oracle, ar = fixed["oracle"], np.arange(R)
    for name, sd, explore, centre in online:
        theta0 = fixed[centre] if centre else 0.0
        theta = np.full(R, theta0)
        w = np.zeros((R, n))  # inverse finishing chance of the finished runs so far, 0 elsewhere
        est, paid, track = np.empty((R, n)), np.empty((R, n)), {}
        for i in range(n):
            count = (w > 0).sum(axis=1)
            wn = w * (count / np.maximum(w.sum(axis=1), 1e-12))[:, None]  # weights sum to the count
            for _ in range(NEWTON_STEPS):  # MAP Rasch ability on the finished runs, from the last theta
                p = expit(z0 + theta[:, None])
                grad = (wn * (yt - p)).sum(axis=1) - (theta - theta0) / sd**2
                hess = (wn * p * (1 - p)).sum(axis=1) + 1 / sd**2
                theta = np.clip(theta + grad / hess, -8.0, 8.0)
            tasks = idx[:, i]
            Fs = shifted(tasks, theta)
            reach = reach_for(Fs, cost[tasks], r_rel[tasks], policy, kappa)
            if explore:
                reach = np.maximum(reach, min(1.0, explore / (i + 1)))
            steps = stopping.sample_stop_steps(reach, u[:, i])
            est[:, i] = stopping.estimate_table(Fs, reach)[ar, steps]
            paid[:, i] = paid_table[tasks, steps]
            w[:, i] = np.where(steps >= T, 1.0 / reach[:, -1], 0.0)  # finished: reached its last step
            if i + 1 in (10, 25, 50, 100):
                track[f"theta_gap_after_{i + 1}"] = float(np.abs(theta - oracle).mean())
        rows.append(summary(name, est, paid, {"theta_end": float(theta.mean()), "oracle_theta": oracle, **track}))
    return rows


def geo(s: pd.Series) -> float:
    return float(np.exp(np.log(s).mean()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--testbeds", nargs="+", default=["qwen", "verified", "new3"],
                        choices=["qwen", "verified", "new3"])
    parser.add_argument("--replicates", type=int, default=0, help="per run or agent (default: 2000 Qwen, 500 others)")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--name", default="online_calibration")
    args = parser.parse_args()

    makers = {"qwen": (qwen_jobs, 2000), "verified": (verified_jobs, 500), "new3": (new3_jobs, 500)}
    jobs = [j for t in args.testbeds for j in makers[t][0](args.replicates or makers[t][1])]
    print(f"{len(jobs)} runs or agents to simulate", flush=True)
    with Pool(args.workers) as pool:
        out = pd.DataFrame([r for rows in pool.imap(simulate, jobs) for r in rows])
    out.to_csv(RESULTS / f"{args.name}.csv", index=False)

    keys = ["testbed", "predictor", "variant"]
    summary = out.groupby(keys, sort=False).agg(
        units=("unit", "nunique"), compute_geo=("relative_compute", geo),
        compute_actual_geo=("relative_compute_actual", geo), worst=("relative_compute", "max"),
        above_full=("relative_compute", lambda s: int((s > 1).sum())), coverage=("coverage", "mean"),
        worst_coverage=("coverage", "min"), tokens=("cost_fraction", "mean"),
        theta_gap_25=("theta_gap_after_25", "mean"), theta_gap_100=("theta_gap_after_100", "mean")).reset_index()
    summary.to_csv(RESULTS / f"{args.name}_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(summary.round(3).to_string(index=False))
    print(f"wrote predictor/results/{args.name}.csv and {args.name}_summary.csv")


if __name__ == "__main__":
    main()
