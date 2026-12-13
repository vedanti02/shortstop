"""Early stopping against the strongest step-0 baselines, on the 37 held-out Verified agents.

    python predictor/baselines.py                 # after cost_aware.py has written its inputs
    python predictor/baselines.py --inputs data/predictor/cost_aware_seed1_inputs.pkl \\
        --name baselines_seed1 --workers 4        # another input set, under its own name
    python predictor/baselines.py --inputs data/predictor/cost_aware_temporal_inputs.pkl \\
        --split temporal --name baselines_temporal --workers 4
    python predictor/baselines.py --name baselines_v2 --summarize    # the tables of a saved run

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

Two step-0 methods from the literature weight f0 by a factor lambda fitted on the finished runs
instead; they are coverage/literature_baselines.py's implementations, variances unchanged:

    PPI++                   exactly round(q n) runs finished, chosen uniformly, with the
                            power-tuned lambda and the paper's plug-in variance (Angelopoulos,
                            Duchi & Zrnic, 2023, arXiv 2311.01453)
    stratified PPI++        the same within five strata of f0, proportional allocation, one
                            lambda per stratum (Fisch et al., 2024, arXiv 2406.04291); the
                            residual variance divides by m - 2, as for any fitted regression

For PPI, PPI++ and stratified PPI++ the tuned parameter is the share q = clip(kappa, 0.05, 1).

Stopping inside a run (ours, runtime.py's learned-remaining-cost policy):

    in-run                  P_k = kappa sqrt(f_k (1 - f_k) / r_k), running minimum, floor 0.05
    in-run, stratified      the same with equal-chance strata of 50 (runtime.py's balanced design)

Every row also has relative_compute_actual: the compute for the same width from the actual spread
of the estimates over the replicates, as in balanced.py and literature_baselines.py. An interval
that is too narrow lowers relative_compute but not relative_compute_actual.

Options: --split temporal tunes each agent's kappa on the agents submitted earlier only (names
start with the date) and leaves out agents with fewer than --min-tune-agents of them in the
inputs; use it with inputs from cost_aware.py --split temporal. --tune-on actual picks kappa by
relative_compute_actual instead. --tuning reads the kappa grid of an earlier run. --summarize
prints the tables of a saved run; with --pool it pools several runs agent by agent (e.g. the
training seeds), and --agents-of keeps only the agents another run scored.

Output: predictor/results/<name>.csv (one row per agent and method, at its held-out kappa) and
predictor/results/<name>_tuning.csv (every kappa); the default name is baselines. The run ends
with the paired comparison of in-run, stratified with stratified active PPI and with the better
PPI++ variant: geometric-mean ratio over agents, 95% bootstrap interval, wins and sign test.
"""

from __future__ import annotations

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from scipy.stats import t as student_t

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "coverage"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import literature_baselines as lit
import stopping
from balanced import FLOOR, Z, equal_chance_draws, proven_variance, reach_for
from cost_aware import pad, training_agents
from experiments import pad_runs

RESULTS = Path(__file__).parent / "results"
POWER_TUNED = ["PPI++", "stratified PPI++"]  # literature_baselines.py's estimators
METHODS = ["PPI", "active PPI", "stratified active PPI", "in-run", "in-run, stratified",
           *POWER_TUNED]
KAPPAS = np.geomspace(0.02, 2.0, 12)
BLOCK = 50
OURS, BEST_STEP0 = "in-run, stratified", "stratified active PPI"


def reach_of(F, cost, r_rel, method: str, kappa: float) -> np.ndarray:
    """Reach probabilities (n, T): P_k, the chance a run reaches step k + 1."""
    if method == "PPI":
        return np.full_like(F[:, :-1], np.clip(kappa, FLOOR, 1.0))
    if method in ("active PPI", "stratified active PPI"):
        f0 = np.clip(F[:, 0], 1e-4, 1 - 1e-4)
        p1 = np.clip(kappa * np.sqrt(f0 * (1 - f0) / r_rel[:, 0]), FLOOR, 1.0)
        return np.repeat(p1[:, None], F.shape[1] - 1, axis=1)
    return reach_for(F, cost, r_rel, "cost-aware", kappa)


def power_tuned(F, cost, method: str, share: float, idx, rng):
    """PPI++ or stratified PPI++ on the resampled tasks idx (R, n), finishing a share of the runs:
    estimates (R,), their variances (R,) and the tokens paid per task (R, n)."""
    y, f0 = F[idx, -1], F[idx, 0]
    if method == "stratified PPI++":
        est, var, finished = lit.stratified_ppi(y, f0, share, rng)
    else:
        finished = lit.uniform_labels(idx.shape, share, rng)
        if finished.all():  # share 1: the plain mean, PPI++'s limit as the unfinished runs vanish
            est, var = y.mean(axis=1), y.var(axis=1, ddof=1) / idx.shape[1]
        else:
            est, var = lit.ppi_plus(y, f0, finished)
    return est, var, np.where(finished, cost.sum(axis=1)[idx], 0.0)


def run(job) -> list[dict]:
    """job = (agent, F, cost, r_rel, method, kappa, replicates, seed): one row per method."""
    agent, F, cost, r_rel, method, kappa, replicates, seed = job
    rng = np.random.default_rng(seed)
    n, y = len(F), F[:, -1]
    target, var_y, full_cost = y.mean(), y.var(), cost.sum(axis=1).mean()
    paid_table = np.concatenate([np.zeros((n, 1)), np.cumsum(cost, axis=1)], axis=1)
    idx = rng.integers(0, n, (replicates, n))
    if method in POWER_TUNED:
        mean, v, paid = power_tuned(F, cost, method, float(np.clip(kappa, FLOOR, 1.0)), idx, rng)
        df = np.full(replicates, np.inf)
    else:
        reach = reach_of(F, cost, r_rel, method, kappa)
        if method.startswith("stratified") or method.endswith("stratified"):
            if method == "stratified active PPI":
                reach = reach.copy()
                reach[:, 1:] = 1.0  # capped at the stratum's common P_1 below: finish or not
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
             # the same from the actual spread of the estimates: a narrow interval does not lower it
             "relative_compute_actual": float(mean.var() * n * paid.mean() / (var_y * full_cost)),
             "coverage": float((np.abs(mean - target) <= half).mean()),
             "bias": float(mean.mean() - target), "cost_fraction": float(paid.mean() / full_cost)}]


def held_out_kappas(tuning: pd.DataFrame, agents: list[str], methods: list[str], split: str = "loao",
                    min_agents: int = 1, metric: str = "relative_compute") -> dict[str, dict[str, float]]:
    """{agent: {method: kappa}}: for each agent, the kappa with the lowest geometric-mean compute
    over the agents it may be tuned on (cost_aware.training_agents: every other agent, or the
    earlier ones). Agents with fewer than min_agents of them in `agents` are left out."""
    log = tuning.assign(log=np.log(tuning[metric]))
    chosen = {}
    for a in agents:
        pool = training_agents(a, agents, split)
        if len(pool) < min_agents:
            continue
        others = log[log["agent"].isin(pool)].groupby(["method", "kappa"])["log"].mean()
        chosen[a] = {m: float(others.loc[m].idxmin()) for m in methods}
    return chosen


def geo(s) -> float:
    return float(np.exp(np.log(np.asarray(s, dtype=float)).mean()))


def method_table(res: pd.DataFrame) -> pd.DataFrame:
    """Per method: geometric-mean compute over agents (reported width, and actual spread when the
    file has it), median and worst agent, agents above full runs, coverage and median tokens."""
    agg = {"agents": ("agent", "nunique"), "geo_mean": ("relative_compute", geo)}
    if "relative_compute_actual" in res:
        agg["actual"] = ("relative_compute_actual", geo)
    agg |= {"median": ("relative_compute", "median"), "worst": ("relative_compute", "max"),
            "over_full": ("relative_compute", lambda s: int((s > 1).sum())),
            "coverage": ("coverage", "mean"), "worst_coverage": ("coverage", "min"),
            "tokens": ("cost_fraction", "median")}
    return res.groupby("method", sort=False).agg(**agg)


def paired(res: pd.DataFrame, ours: str, ref: str, col: str = "relative_compute",
           draws: int = 20_000, seed: int = 0) -> dict:
    """Per-agent compute ratio ours / ref: geometric mean, 95% percentile bootstrap interval over
    agents, the number of agents where ours is cheaper, and a two-sided sign test."""
    wide = res.pivot(index="agent", columns="method", values=col)
    lr = np.log(wide[ours] / wide[ref]).dropna().to_numpy()
    boot = np.exp(np.random.default_rng(seed).choice(lr, (draws, len(lr))).mean(axis=1))
    wins, losses = int((lr < 0).sum()), int((lr > 0).sum())
    return {"ours": ours, "versus": ref, "compute": col, "ratio": float(np.exp(lr.mean())),
            "ci_low": float(np.percentile(boot, 2.5)), "ci_high": float(np.percentile(boot, 97.5)),
            "cheaper": wins, "agents": len(lr), "sign_p": float(binomtest(wins, wins + losses).pvalue)}


def comparisons(res: pd.DataFrame, ours: str = OURS) -> pd.DataFrame:
    """`ours` against stratified active PPI and against the better PPI++ variant (the lower
    geometric mean under the same compute measure), for each compute measure in the file."""
    present = set(res["method"])
    rows = []
    for col in ["relative_compute", "relative_compute_actual"]:
        if col not in res:
            continue
        refs = [m for m in [BEST_STEP0] if m in present]
        variants = [m for m in POWER_TUNED if m in present]
        if variants:
            refs.append(min(variants, key=lambda m: geo(res.loc[res["method"] == m, col])))
        rows += [paired(res, ours, r, col) for r in refs if ours in present]
    return pd.DataFrame(rows)


def report(res: pd.DataFrame) -> None:
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(method_table(res).round(3).to_string())
        print()
        print(comparisons(res).round(4).to_string(index=False))


def pool_runs(runs: list[pd.DataFrame]) -> pd.DataFrame:
    """Several runs on the same agents (e.g. training seeds) as one: per agent and method, the
    geometric mean of each compute measure over the runs, and the mean coverage and tokens."""
    both = pd.concat(runs, ignore_index=True)
    agg = {"kappa": ("kappa", "median"), "relative_compute": ("relative_compute", geo)}
    if "relative_compute_actual" in both:
        agg["relative_compute_actual"] = ("relative_compute_actual", geo)
    agg |= {"coverage": ("coverage", "mean"), "bias": ("bias", "mean"),
            "cost_fraction": ("cost_fraction", "mean")}
    return both.groupby(["agent", "method"], sort=False).agg(**agg).reset_index()


def load_arrays(path: Path) -> dict:
    """{agent: (F, cost, r_rel)} from cost_aware.py's inputs; r_rel is the predicted remaining
    cost relative to its mean at step 0 over the agent's runs."""
    inputs = pd.read_pickle(path)
    arrays = {}
    for agent, g in inputs.groupby("agent", sort=True):
        F, cost = pad_runs(g)
        r_hat = pad(g, "r_hat", 1.0)
        arrays[agent] = (F, cost, r_hat / r_hat[:, 0].mean())
    return arrays


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--inputs", type=Path, default=Path("data/predictor/cost_aware_inputs.pkl"))
    parser.add_argument("--name", default="baselines")
    parser.add_argument("--methods", nargs="+", default=METHODS, metavar="METHOD",
                        help="a subset of METHODS, each quoted ('in-run, stratified' has a comma)")
    parser.add_argument("--split", choices=["loao", "temporal"], default="loao",
                        help="tune each agent's kappa on every other agent, or on earlier agents only")
    parser.add_argument("--min-tune-agents", type=int, default=5,
                        help="temporal: agents with fewer earlier agents to tune on are left out")
    parser.add_argument("--tune-on", choices=["reported", "actual"], default="reported",
                        help="compute measure that picks kappa")
    parser.add_argument("--tune-replicates", type=int, default=300)
    parser.add_argument("--replicates", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--reuse-tuning", action="store_true", help="read <name>_tuning.csv instead of tuning again")
    parser.add_argument("--tuning", type=Path, help="read this tuning CSV instead of tuning again")
    parser.add_argument("--summarize", action="store_true", help="only print the tables of <name>.csv")
    parser.add_argument("--pool", nargs="+", default=[], metavar="NAME",
                        help="with --summarize: pool these runs with <name> agent by agent (pool_runs)")
    parser.add_argument("--agents-of", metavar="NAME",
                        help="with --summarize: only the agents scored in run NAME")
    args = parser.parse_args()

    if args.summarize:
        res = pool_runs([pd.read_csv(RESULTS / f"{n}.csv") for n in [args.name, *args.pool]])
        if args.agents_of:
            res = res[res["agent"].isin(pd.read_csv(RESULTS / f"{args.agents_of}.csv")["agent"])]
        report(res)
        return
    methods = list(args.methods)
    if unknown := set(methods) - set(METHODS):
        parser.error(f"unknown methods {sorted(unknown)}; choose from {METHODS}")
    arrays = load_arrays(args.inputs)
    agents = sorted(arrays)

    if args.tuning or args.reuse_tuning:
        tuning = pd.read_csv(args.tuning or RESULTS / f"{args.name}_tuning.csv")
        tuning = tuning[tuning["method"].isin(methods) & tuning["agent"].isin(agents)]
    else:
        tune_jobs = [(a, *arrays[a], m, k, args.tune_replicates, [i, j, 0])
                     for i, a in enumerate(agents) for m in methods for j, k in enumerate(KAPPAS)]
        with Pool(args.workers) as pool:
            tuning = pd.DataFrame([r for rows in pool.imap(run, tune_jobs, chunksize=4) for r in rows])
        tuning.to_csv(RESULTS / f"{args.name}_tuning.csv", index=False)

    metric = "relative_compute" if args.tune_on == "reported" else "relative_compute_actual"
    min_agents = args.min_tune_agents if args.split == "temporal" else 1
    kappas = held_out_kappas(tuning, agents, methods, args.split, min_agents, metric)
    for a in sorted(set(agents) - set(kappas)):
        print(f"left out {a}: fewer than {min_agents} earlier agents to tune kappa on")
    final_jobs = [(a, *arrays[a], m, kappas[a][m], args.replicates, [i, 1])
                  for i, a in enumerate(agents) if a in kappas for m in methods]
    with Pool(args.workers) as pool:
        res = pd.DataFrame([r for rows in pool.imap(run, final_jobs) for r in rows])
    res.to_csv(RESULTS / f"{args.name}.csv", index=False)
    report(res)
    print(f"wrote {RESULTS / (args.name + '.csv')}")


if __name__ == "__main__":
    main()
