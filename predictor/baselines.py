"""Early stopping against the strongest step-0 baselines, on the 37 held-out Verified agents.

    python predictor/baselines.py                 # after cost_aware.py has written its inputs

The question a reviewer asks: is stopping inside a run worth more than deciding before it starts?
Every method below is unbiased, uses the same held-out gold LightGBM predictions and learned
remaining cost (cost_aware.py's inputs), and is scored the same way: tasks resampled as in
balanced.py's simulate(), compute needed for the reported 95% interval width relative to full
runs, and coverage. Each method's kappa is tuned on the other 36 agents (leave one agent out),
on a separate set of replicates.

Step-0 methods: each run is either finished or not started, decided before step 1, and scored by
f0 + (Y - f0) / P if finished, f0 if not (the difference estimator of prediction-powered
inference, which the roulette estimator reduces to when P stays constant):

    PPI                     every run finished with the same probability q
                            (Angelopoulos et al., 2023, with Poisson sampling)
    active PPI              P proportional to sqrt(f0 (1 - f0) / r0), the variance-optimal
                            sampling rule for this estimator under a cost r0 (Zrnic & Candes,
                            2024, active statistical inference)
    stratified active PPI   active PPI with equal-chance strata of 50 runs sorted by P and f0:
                            a fixed number finished per stratum, which removes the agent's mean
                            miscalibration (the role of PPI++'s power tuning), with the proven
                            design variance (THEORY_BALANCED.md). The strongest step-0 method here.

Stopping inside a run (ours, runtime.py's learned-remaining-cost policy):

    in-run                  P_k = kappa sqrt(f_k (1 - f_k) / r_k), running minimum, floor 0.05
    in-run, stratified      the same with equal-chance strata of 50 (runtime.py's balanced design)

Output: predictor/results/baselines.csv (one row per agent and method, at its held-out kappa)
and predictor/results/baselines_tuning.csv (every kappa).
"""

from __future__ import annotations

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "coverage"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import stopping
from balanced import FLOOR, Z, equal_chance_draws, proven_variance, reach_for
from cost_aware import pad
from experiments import pad_runs

RESULTS = Path(__file__).parent / "results"
METHODS = ["PPI", "active PPI", "stratified active PPI", "in-run", "in-run, stratified"]
KAPPAS = np.geomspace(0.02, 2.0, 12)
BLOCK = 50


def reach_of(F, cost, r_rel, method: str, kappa: float) -> np.ndarray:
    """Reach probabilities (n, T): P_k, the chance a run reaches step k + 1."""
    if method == "PPI":
        return np.full_like(F[:, :-1], np.clip(kappa, FLOOR, 1.0))
    if method in ("active PPI", "stratified active PPI"):
        f0 = np.clip(F[:, 0], 1e-4, 1 - 1e-4)
        p1 = np.clip(kappa * np.sqrt(f0 * (1 - f0) / r_rel[:, 0]), FLOOR, 1.0)
        return np.repeat(p1[:, None], F.shape[1] - 1, axis=1)
    return reach_for(F, cost, r_rel, "cost-aware", kappa)


def run(job) -> list[dict]:
    """job = (agent, F, cost, r_rel, method, kappa, replicates, seed): one row per method."""
    agent, F, cost, r_rel, method, kappa, replicates, seed = job
    rng = np.random.default_rng(seed)
    n, y = len(F), F[:, -1]
    target, var_y, full_cost = y.mean(), y.var(), cost.sum(axis=1).mean()
    paid_table = np.concatenate([np.zeros((n, 1)), np.cumsum(cost, axis=1)], axis=1)
    idx = rng.integers(0, n, (replicates, n))
    reach = reach_of(F, cost, r_rel, method, kappa)
    if method.startswith("stratified") or method.endswith("stratified"):
        if method == "stratified active PPI":
            reach = reach.copy()
            reach[:, 1:] = 1.0  # capped at the stratum's common P_1 below: finish or not, nothing between
        est, paid, omega, strata, steps = equal_chance_draws(F, reach, BLOCK, idx, paid_table, rng)
        v, df = proven_variance(est, F[idx, 0], steps >= 1, strata, omega, n)
    else:
        table = stopping.estimate_table(F, reach)
        est, paid = np.empty((replicates, n)), np.empty((replicates, n))
        u = rng.random((replicates, n))
        for s in range(0, replicates, 50):
            ii = idx[s:s + 50]
            steps = stopping.sample_stop_steps(reach[ii], u[s:s + 50])
            est[s:s + 50], paid[s:s + 50] = table[ii, steps], paid_table[ii, steps]
        v, df = est.var(axis=1, ddof=1) / n, np.full(replicates, np.inf)
    mean = est.mean(axis=1)
    q = np.where(np.isinf(df), Z, student_t.ppf(0.975, np.where(np.isinf(df), 1.0, df)))
    half = q * np.sqrt(np.maximum(v, 0))
    return [{"agent": agent, "method": method, "kappa": kappa, "true_rate": target,
             "relative_compute": float((half.mean() / Z) ** 2 * n * paid.mean() / (var_y * full_cost)),
             "coverage": float((np.abs(mean - target) <= half).mean()),
             "bias": float(mean.mean() - target), "cost_fraction": float(paid.mean() / full_cost)}]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--inputs", type=Path, default=Path("data/predictor/cost_aware_inputs.pkl"))
    parser.add_argument("--name", default="baselines")
    parser.add_argument("--tune-replicates", type=int, default=300)
    parser.add_argument("--replicates", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--reuse-tuning", action="store_true", help="read <name>_tuning.csv instead of tuning again")
    args = parser.parse_args()

    inputs = pd.read_pickle(args.inputs)
    arrays = {}
    for agent, g in inputs.groupby("agent", sort=True):
        F, cost = pad_runs(g)
        r_hat = pad(g, "r_hat", 1.0)
        arrays[agent] = (F, cost, r_hat / r_hat[:, 0].mean())
    agents = sorted(arrays)

    if args.reuse_tuning:
        tuning = pd.read_csv(RESULTS / f"{args.name}_tuning.csv")
    else:
        tune_jobs = [(a, *arrays[a], m, k, args.tune_replicates, [i, j, 0])
                     for i, a in enumerate(agents) for m in METHODS for j, k in enumerate(KAPPAS)]
        with Pool(args.workers) as pool:
            tuning = pd.DataFrame([r for rows in pool.imap(run, tune_jobs, chunksize=4) for r in rows])
        tuning.to_csv(RESULTS / f"{args.name}_tuning.csv", index=False)

    log = tuning.assign(log=np.log(tuning["relative_compute"]))
    final_jobs = []
    for i, a in enumerate(agents):
        others = log[log["agent"] != a].groupby(["method", "kappa"])["log"].mean()
        for m in METHODS:
            k = float(others.loc[m].idxmin())
            final_jobs.append((a, *arrays[a], m, k, args.replicates, [i, 1]))
    with Pool(args.workers) as pool:
        res = pd.DataFrame([r for rows in pool.imap(run, final_jobs) for r in rows])
    res.to_csv(RESULTS / f"{args.name}.csv", index=False)

    geo = lambda s: float(np.exp(np.log(s).mean()))
    table = res.groupby("method", sort=False).agg(
        geo_mean=("relative_compute", geo), median=("relative_compute", "median"),
        worst=("relative_compute", "max"), over_full=("relative_compute", lambda s: int((s > 1).sum())),
        coverage=("coverage", "mean"), worst_coverage=("coverage", "min"),
        tokens=("cost_fraction", "median"))
    best_step0 = res[res["method"] == "stratified active PPI"].set_index("agent")["relative_compute"]
    ours = res[res["method"] == "in-run, stratified"].set_index("agent")["relative_compute"]
    ratio = ours / best_step0
    print(table.round(3).to_string())
    print(f"\nin-run, stratified vs stratified active PPI, per agent: geo-mean ratio {geo(ratio):.3f}, "
          f"cheaper on {(ratio < 1).sum()} of {len(ratio)} agents")
    print(f"wrote {RESULTS / (args.name + '.csv')}")


if __name__ == "__main__":
    main()
