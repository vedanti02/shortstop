"""The test check, built to transfer: scaffold-invariant inputs, refitted online, with a guard.

    python -I predictor/test_check_online.py                 # after replay_checks.py and test_check.py's data
    python -I predictor/test_check_online.py --replicates 500 --name test_check_online

Inputs (scaffold-invariant): the step-0 prediction f0 (task difficulty) and the latest test
check's verdict (none / pass / fail, test_check.py's causal schedule). Nothing about steps,
tokens or action types. One logistic model gives the prediction after step k:

    f_k = sigmoid(a + b logit(f0) + c pass_k + d fail_k)

and the policy is baselines.py's in-run rule on it, P_k = kappa sqrt(f_k (1 - f_k) / r_0)
(running minimum, floor 0.05), with r_0 the step-0 remaining-cost prediction (relative), so
the cost side is also a step-0 quantity.

Three versions:
    plain            (a, b, c, d) fitted on the mini-swe-agent training agents, then fixed
    adaptive         the runs of the batch are processed in a random order; before run i starts,
                     (a, b, c, d) are refitted (every --refit runs) on the runs finished so far:
                     a logistic regression weighted by 1 / P(finished) (the runs that finished are
                     a biased sample), penalized toward the plain fit with the weight of --prior
                     runs. Exploration: run i's reach probabilities are at least min(1, B / i)
                     (B = --burn), so the first runs finish and the batch learns from them;
                     the plain fit, shrunk toward P = 1 early in the batch.
    adaptive+guard   as adaptive, and at each refit the relative compute of the current policy is
                     estimated on the finished runs (their whole paths are known: exact variance
                     and cost over the stopping randomness, stopping.exact_moments, weighted by
                     1 / P(finished)); if it is at least 1, the next runs are finished in full.

Run i's probabilities depend only on runs finished before it, so its estimate est_i (the
roulette estimate) has conditional mean equal to the population solve rate given the past
(tasks are draws from the agent's tasks, as in every simulation here): the est_i - theta are a
martingale difference sequence. The interval is mean(est) +/- 1.96 sqrt(sum (est_i - mean)^2) / n
(martingale CLT, as in Zrnic & Candes's active statistical inference). Coverage is checked in
simulation (tasks resampled with replacement, as coverage/experiments.py does).

Baselines given the same information, also refitted online when "(online)": PPI and active PPI
with f0 recalibrated online by sigmoid(a + b logit(f0)) on the finished runs, same exploration,
same interval. The fixed baselines (PPI, active PPI, stratified active PPI) are in test_check.py.

Kappa per method: the best on the training agents (held out: the other replayed agents; for
Nebius: all mini-swe-agent agents), from the same simulation, among the kappas whose intervals
cover at least 93% of the time there. Checks are priced as in
test_check.py (--token-price), compute relative to full runs without checks.

Output: predictor/results/<name>.csv (one row per batch, method; with the kappa used) and
<name>_tuning.csv
"""

from __future__ import annotations

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "coverage"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import stopping
from balanced import FLOOR, Z
from test_check import CHECK_RATE, FAIL, MIN_COVERAGE, PASS, assemble, geo, lg, load_base
from tool_ab_check import calibrate

RESULTS = Path(__file__).parent / "results"
KAPPAS = np.geomspace(0.05, 5.0, 12)
METHODS = {  # name: (uses the check, adapts, guard, policy)
    "PPI (online)": (False, True, False, "constant"),
    "active PPI (online)": (False, True, False, "step 0"),
    "check, plain": (True, False, False, "in-run"),
    "check, adaptive": (True, True, False, "in-run"),
    "check, adaptive+guard": (True, True, True, "in-run"),
}


def features(run: dict, check: bool) -> np.ndarray:
    """(n_steps, 4) rows [1, logit f0, pass, fail]; without the check the last two are 0."""
    n = len(run["f"])
    X = np.zeros((n, 4))
    X[:, 0], X[:, 1] = 1.0, lg(run["f"][0])
    if check:
        st = run["state_resolved"]
        X[:, 2], X[:, 3] = st == PASS, st == FAIL
    return X


def prepare(runs: list[dict], check: bool, price: float | None) -> list[tuple]:
    out = []
    for r in runs:
        cost = r["cost"].astype(float).copy()
        if check and price:
            cost[:-1] += r["secs_resolved"][1:] / 3600 * CHECK_RATE / price * 1e6
        out.append((features(r, check), float(r["y"]), cost, float(r["r_rel"][0]), float(r["cost"].sum())))
    return out


def fit(X: np.ndarray, y: np.ndarray, w: np.ndarray, prior: np.ndarray, lam: float, iters: int = 25) -> np.ndarray:
    """Weighted logistic regression penalized by lam / 2 |theta - prior|^2 (Newton steps); unused
    columns (all zero) stay at the prior."""
    theta = prior.copy()
    H0 = lam * np.eye(len(prior))
    for _ in range(iters):
        p = expit(X @ theta)
        g = X.T @ (w * (p - y)) + lam * (theta - prior)
        H = (X * (w * p * (1 - p))[:, None]).T @ X + H0 + 1e-6 * np.eye(len(prior))
        step = np.linalg.solve(H, g)
        theta -= step
        if np.abs(step).max() < 1e-6:
            break
    return theta


def fit_prior(runs: list[tuple]) -> np.ndarray:
    """The plain fit: every row of every training run, each run weighted equally."""
    X = np.concatenate([x for x, *_ in runs])
    y = np.concatenate([np.full(len(x), yy) for x, yy, *_ in runs])
    w = np.concatenate([np.full(len(x), 1.0 / len(x)) for x, *_ in runs])
    return fit(X, y, w, np.zeros(4), lam=1e-3)


def path(theta: np.ndarray, run: tuple, kappa: float, policy: str, floor_explore: float,
         full: bool) -> tuple[np.ndarray, np.ndarray]:
    """F (n + 1: predictions after 0..n - 1 steps, then Y) and reach (n) for one run."""
    X, y, _cost, r0, _ = run
    f = expit(X @ theta)
    F = np.append(f, y)
    if full:
        return F, np.ones(len(f))
    fc = np.clip(f, 1e-4, 1 - 1e-4)
    if policy == "constant":
        target = np.full(len(f), kappa)
    elif policy == "step 0":
        target = np.full(len(f), kappa * np.sqrt(fc[0] * (1 - fc[0]) / r0))
        target[1:] = 1.0  # finished or not, decided before step 1
    else:
        target = kappa * np.sqrt(fc * (1 - fc) / r0)
    reach = np.clip(np.maximum(target, floor_explore), FLOOR, 1.0)
    if policy == "step 0":
        reach[1:] = reach[0]
    return F, np.minimum.accumulate(reach)


def guard_says_stop(theta, labelled, kappa, policy) -> bool:
    """True if the current policy's estimated relative compute on the finished runs is >= 1."""
    w = np.array([wt for *_, wt in labelled])
    ys = np.array([run[1] for run, _ in labelled])
    var_y = np.average((ys - np.average(ys, weights=w)) ** 2, weights=w)
    if var_y <= 0:
        return False
    v, c, full = [], [], []
    for run, _ in labelled:
        F, reach = path(theta, run, kappa, policy, 0.0, False)
        var, cost = stopping.exact_moments(F[None, :], run[2][None, :], reach[None, :])
        v.append(var[0])
        c.append(cost[0])
        full.append(run[4])
    rel = (var_y + np.average(v, weights=w)) * np.average(c, weights=w) / (var_y * np.average(full, weights=w))
    return bool(rel >= 1.0)


def simulate(job) -> dict:
    """job = (label, batch, runs, method, kappa, prior, replicates, seed, burn, refit, lam)."""
    label, batch, runs, method, kappa, prior, reps, seed, burn, refit, lam = job
    _check, adapt, guard, policy = METHODS[method]
    rng = np.random.default_rng(seed)
    n = len(runs)
    ys = np.array([r[1] for r in runs])
    target, var_y = ys.mean(), ys.var()
    full_cost = np.mean([r[4] for r in runs])
    means, halves, paid_all, guarded = np.empty(reps), np.empty(reps), np.empty(reps), 0
    for rep in range(reps):
        order = rng.integers(0, n, n)
        u = rng.random(n)
        theta, labelled, stop_all = prior.copy(), [], False
        est, paid = np.empty(n), np.empty(n)
        for i, j in enumerate(order):
            if adapt and i % refit == 0 and labelled:
                X = np.concatenate([run[0] for run, _ in labelled])
                y = np.concatenate([np.full(len(run[0]), run[1]) for run, _ in labelled])
                wr = np.array([wt for _, wt in labelled])
                wr = wr * len(wr) / wr.sum()
                w = np.concatenate([np.full(len(run[0]), wt / len(run[0])) for (run, _), wt in zip(labelled, wr)])
                theta = fit(X, y, w, prior, lam)
                if guard and len(labelled) >= 10:
                    stop_all = guard_says_stop(theta, list(zip([r for r, _ in labelled], wr)), kappa, policy)
            explore = min(1.0, burn / (i + 1)) if adapt else 0.0
            run = runs[j]
            F, reach = path(theta, run, kappa, policy, explore, guard and stop_all)
            guarded += bool(guard and stop_all)
            s = int((reach > u[i]).sum())
            est[i] = stopping.estimate_table(F[None, :], reach[None, :])[0, s]
            paid[i] = np.concatenate([[0.0], np.cumsum(run[2])])[s]
            if s == len(reach):
                labelled.append((run, 1.0 / reach[-1]))
        means[rep] = est.mean()
        halves[rep] = Z * np.sqrt(((est - est.mean()) ** 2).sum()) / n
        paid_all[rep] = paid.mean()
    return {"label": label, "batch": batch, "method": method, "kappa": kappa, "true_rate": target,
            "relative_compute": float((halves.mean() / Z) ** 2 * n * paid_all.mean() / (var_y * full_cost)),
            "coverage": float((np.abs(means - target) <= halves).mean()),
            "bias": float(means.mean() - target), "cost_fraction": float(paid_all.mean() / full_cost),
            "guarded_share": guarded / (reps * n)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--every", type=int, default=1)
    parser.add_argument("--token-price", type=float, default=1.0)
    parser.add_argument("--tune-replicates", type=int, default=150)
    parser.add_argument("--replicates", type=int, default=500)
    parser.add_argument("--burn", type=float, default=5.0)
    parser.add_argument("--refit", type=int, default=5)
    parser.add_argument("--prior", type=float, default=20.0, help="prior weight, in runs")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--name", default="test_check_online")
    args = parser.parse_args()
    pd.set_option("display.width", 200)

    groups = assemble("msa", args.every)
    agents = sorted(groups)
    neb_base = load_base("nebius")
    evals = {a: (groups[a], [b for b in agents if b != a]) for a in agents}
    for cal, base in {"as trained": neb_base, "cross-fit": calibrate(neb_base, "cross-fit")[0]}.items():
        for runs in assemble("nebius", args.every, base).values():
            evals[f"nebius ({cal})"] = (runs, agents)

    prep = {m: {a: prepare(g, METHODS[m][0], args.token_price) for a, (g, _) in evals.items()} for m in METHODS}
    train = {m: {a: prepare(groups[a], METHODS[m][0], args.token_price) for a in agents} for m in METHODS}

    def prior_for(m, names):
        return fit_prior([r for b in names for r in train[m][b]])

    common = (args.burn, args.refit, args.prior)
    tune_jobs = []
    for i, a in enumerate(agents):  # tuning: each agent with the prior fitted on the others
        for m in METHODS:
            pr = prior_for(m, [b for b in agents if b != a])
            tune_jobs += [("tune", a, train[m][a], m, k, pr, args.tune_replicates, [i, j, 7], *common)
                          for j, k in enumerate(KAPPAS)]
    with Pool(args.workers) as pool:
        tuning = pd.DataFrame(pool.map(simulate, tune_jobs, chunksize=2))
    tuning.to_csv(RESULTS / f"{args.name}_tuning.csv", index=False)
    log = tuning.assign(log=np.log(tuning["relative_compute"]))

    jobs = []
    for i, (a, (_, held_in)) in enumerate(sorted(evals.items())):
        for m in METHODS:
            g = log[log["batch"].isin(held_in) & (log["method"] == m)].groupby("kappa")
            best = g["log"].mean().where(g["coverage"].mean() >= MIN_COVERAGE)  # valid intervals only
            k = float(best.idxmin()) if best.notna().any() else float(KAPPAS.max())
            jobs.append(("final", a, prep[m][a], m, k, prior_for(m, held_in),
                         args.replicates, [i, 8], *common))
    with Pool(args.workers) as pool:
        res = pd.DataFrame(pool.map(simulate, jobs))
    res.to_csv(RESULTS / f"{args.name}.csv", index=False)

    within = res[~res["batch"].str.startswith("nebius")]
    print(f"Within scaffold ({len(agents)} held-out agents): geometric mean compute, mean coverage")
    t = within.groupby("method", sort=False).agg(geo_mean=("relative_compute", geo), worst=("relative_compute", "max"),
                                                 coverage=("coverage", "mean"), worst_cov=("coverage", "min"),
                                                 guarded=("guarded_share", "mean"))
    print(t.round(3).to_string())
    print("\nCross scaffold (Nebius OpenHands runs; prior and kappa from mini-swe-agent only)")
    print(res[res["batch"].str.startswith("nebius")][["batch", "method", "kappa", "relative_compute", "coverage",
                                                       "bias", "guarded_share"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
