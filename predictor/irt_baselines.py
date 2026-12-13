"""IRT-based benchmark compression (tinyBenchmarks, TITRATE) against random sampling and ours.

    python -I predictor/irt_baselines.py --replicates 2000 --tracking   # 13-27 min, 2 workers
    python -I predictor/irt_baselines.py --replicates 2000 --crossfit \
        --reuse-irt predictor/results/irt_baselines.csv --tag _crossfit   # ours + learned strength
    python -I predictor/irt_baselines.py --agents 2 --draws 100 --out /tmp/irt_smoke  # smoke test

The question: at the same tokens, how far is an IRT-based estimate of a held-out agent's SWE-bench
Verified score from its true score on all 500 tasks, and is it biased for newer or stronger
agents? Our estimator stops runs at random and reweights, so it is unbiased by construction.

Every method below is our implementation of a published idea, not the authors' code. The item
model is a 2PL, P(agent solves task j) = sigmoid(a_j (theta - b_j)), fitted by joint MAP on the
training agents only, with theta ~ N(0, 1) and b ~ N(0, 3^2). The training agents are the other
36 (loao) or the agents submitted earlier (temporal, as in coverage/standin_predictor.py: agents
with fewer than 5 earlier ones are skipped, which leaves 31). Whatever a method tunes, it tunes by
replaying itself on the training agents, each left out of its own fit.

tinyBenchmarks (Maia Polo et al. 2024, arXiv 2402.14992). Discriminations log a ~ N(0, 0.5^2), as
in irt_check.py. The agent's ability is fitted on the tasks it ran (near-MLE: prior N(0, 3^2)).
The IRT model has one dimension, not the paper's several: with 36 agents a 2PL adds next to
nothing over the solve rate (irt_check.py).
    selection   random       n tasks drawn uniformly (Verified has no subscenarios to stratify by)
                anchor       k-means with k = n on the tasks' outcomes over the training agents;
                             the task nearest each centre, weighted by its cluster's share of the
                             tasks (Anchor Points; tinyBenchmarks' correctness clustering)
                anchor-IRT   the same on each task's IRT parameters (a_j, a_j b_j)
    estimators  mean         the plain mean (random) or the cluster-weighted mean (anchors)
                IRT          the mean predicted probability over all 500 tasks
                p-IRT        the outcomes of the tasks run, predicted probabilities for the rest
                gp-IRT       lambda * mean + (1 - lambda) * p-IRT, with lambda set to minimize the
                             squared error in replay (the paper sets it from p-IRT's estimated bias
                             and the mean's variance, with the same aim)

TITRATE-style (ICLR 2027 submission 15900, under review; predictor/LITERATURE.md). A 2PL whose
discriminations are pulled toward 1 (penalty (a - 1)^2 / (2 * 0.5^2)) and clipped to [0.4, 2.5];
ability MAP with prior N(0, 1). The next task is always the unused one with the most Fisher
information a^2 p (1 - p) at the current ability. The estimate fills in the unrun tasks as p-IRT
does, minus the mean error measured in replay after the same number of tasks. Its error bound is
c * se, with se^2 = (sum_unrun p (1 - p) + (sum_unrun a p (1 - p))^2 / information) / 500^2. At a
fixed budget, c is the replay's 95% conformal quantile of |error| / se, and the bound is the
method's interval. The stopping version stops at the first n >= 10 with bound <= eps = 4 points,
with c the smallest multiplier that puts 95% of the replayed agents within eps.

References.
    random            the plain mean of n uniform tasks, with the finite-population interval
    IRT + correction  (our addition) the mean IRT prediction plus the mean residual on n uniform
                      tasks: prediction-powered inference with an IRT predictor (the AIPW of
                      Zhang, Dorner & Hardt 2025), with the finite-population interval
    ours              in-run stopping with equal-chance strata of 50 (balanced.py; the "in-run,
                      stratified" of baselines.py, the headline) on the held-out gold LightGBM
                      predictions, with the learned-remaining-cost policy: cost_aware_inputs.pkl
                      (loao) and cost_aware_temporal_inputs.pkl (temporal; written by
                      cost_aware.py --split temporal, whose cost model saw only earlier agents).
                      A file without r_hat (predictions_gold_temporal.pkl) gets the tracking
                      policy. --tracking adds the tracking policy on both splits. It is simulated
                      on the agent's fixed 500 tasks at a grid of token shares, then
                      interpolated to each method's per-agent share.
    ours + cross-fitted shift
                      (--crossfit) the same batches, re-scored as worst_case.py's "in-run,
                      stratified, cross-fitted shift": each stratum's runs get the predictor
                      shifted by the agent's strength, fitted on the other strata's finished runs.
                      The stopping decisions and tokens are unchanged, and so are the draws, so
                      the comparison with ours is paired. The interval is the proven one, without
                      and with the scaled model floor, whose scale is the median of
                      worst_case.model_scale_ratio over the other agents (loao) or the earlier
                      ones (temporal; 1, the unscaled floor, when there are none).

Errors are against the agent's score on all 500 tasks (its realized full-run score), and tokens
are the share of the agent's full-run tokens spent. Our interval is reported two ways: as in the
paper (it also covers the agent's expected score, so it is cautious here), and for the realized
score only (the design part of balanced.proven_variance, without the task-sampling term).

Output (predictor/results/): irt_baselines.csv (one row per split, agent, method and budget, with
ours at the same tokens), irt_baselines_summary.csv (one row per split, method and budget) and
irt_baselines_ours.csv (ours per split, agent, policy and token share); with --tag, the same names
with the tag (irt_baselines_crossfit*.csv, whose ours_cf_* and ours_cf_floor_* columns are the
cross-fitted variants). --reuse-irt takes the IRT methods' rows from an earlier run: they are
deterministic given the seeds.
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import t as student_t

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "coverage"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import stopping
import worst_case as wc
from balanced import equal_chance_uniforms, later_step_table, proven_variance, reach_for
from experiments import pad_runs
from literature_baselines import anchor_tasks

RESULTS = Path(__file__).resolve().parent / "results"
BUDGETS = (25, 50, 100, 112, 200)
EPS = 0.04               # TITRATE's tolerance and the "within 4 points" threshold
N_MIN = 10               # TITRATE-style stopping looks at the bound from this many tasks on
TB_SD = 3.0              # tinyBenchmarks' ability prior: near-MLE
MIN_TRAIN = 5            # as coverage/standin_predictor.py and train_lgbm.py
Z = 1.96
BLOCK = 50               # equal-chance strata, as baselines.py
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS")
STOP_GRID = np.geomspace(0.25, 25, 100)  # multipliers tried for the stopping rule
SHARE_GRID = (0.06, 0.07, 0.08, 0.10, 0.12, 0.15, 0.18, 0.22, 0.26, 0.30, 0.35, 0.40, 0.50,
              0.60, 0.75)


# --- the item model --------------------------------------------------------------------------


def fit_2pl(Y: np.ndarray, titrate: bool = False, sd_theta: float = 1.0, sd_b: float = 3.0,
            sd_a: float = 0.5, a_range: tuple[float, float] = (0.4, 2.5)):
    """Joint MAP 2PL on a complete 0/1 matrix (agents x tasks): (theta, a, b).

    tinyBenchmarks-style (titrate=False): log a ~ N(0, sd_a^2), as irt_check.fit.
    TITRATE-style: a penalty (a - 1)^2 / (2 sd_a^2), with a clipped to a_range.
    """
    n, m = Y.shape

    def objective(x):
        theta, b, s = x[:n], x[n:n + m], x[n + m:]
        a = s if titrate else np.exp(s)
        z = a[None, :] * (theta[:, None] - b[None, :])
        r = Y - expit(z)  # d loglik / d z
        value = -(Y * z - np.logaddexp(0, z)).sum()
        value += (theta**2).sum() / (2 * sd_theta**2) + (b**2).sum() / (2 * sd_b**2)
        g_theta = -(r * a[None, :]).sum(1) + theta / sd_theta**2
        g_b = (r * a[None, :]).sum(0) + b / sd_b**2
        g_a = -(r * (theta[:, None] - b[None, :])).sum(0)
        if titrate:
            value += ((s - 1) ** 2).sum() / (2 * sd_a**2)
            g_s = g_a + (s - 1) / sd_a**2
        else:
            value += (s**2).sum() / (2 * sd_a**2)
            g_s = g_a * a + s / sd_a**2
        return value, np.concatenate([g_theta, g_b, g_s])

    x0 = np.concatenate([np.zeros(n + m), np.ones(m) if titrate else np.zeros(m)])
    bounds = [(None, None)] * (n + m) + [a_range if titrate else (None, None)] * m
    res = minimize(objective, x0, jac=True, method="L-BFGS-B", bounds=bounds,
                   options={"maxiter": 10_000})
    theta, b, s = res.x[:n], res.x[n:n + m], res.x[n + m:]
    return theta, (s if titrate else np.exp(s)), b


def predict(theta, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """P(solve) for abilities theta (any shape) on every task: shape theta.shape + (tasks,)."""
    return expit(a * (np.asarray(theta, dtype=float)[..., None] - b))


def ability(y: np.ndarray, seen: np.ndarray, a: np.ndarray, b: np.ndarray, mu: float = 0.0,
            sd: float = 1.0, theta0=None, iters: int = 100) -> np.ndarray:
    """MAP ability per row, from the outcomes y on the tasks marked in seen (both (D, tasks), or y
    (tasks,)), item parameters fixed, prior N(mu, sd^2). Newton's method; the log posterior is
    strictly concave in theta."""
    seen = np.atleast_2d(seen).astype(float)
    y = np.broadcast_to(y, seen.shape)
    theta = np.full(len(seen), mu, dtype=float) if theta0 is None else np.array(theta0, dtype=float)
    for _ in range(iters):
        p = predict(theta, a, b)
        grad = (seen * a * (y - p)).sum(1) - (theta - mu) / sd**2
        hess = (seen * a**2 * p * (1 - p)).sum(1) + 1 / sd**2
        step = np.clip(grad / hess, -1.0, 1.0)
        theta = theta + step
        if np.abs(step).max() < 1e-10:
            break
    return theta


def fill_in(y: np.ndarray, seen: np.ndarray, p: np.ndarray) -> np.ndarray:
    """p-IRT: the outcomes of the tasks run and the predictions for the rest, averaged over all."""
    return np.where(seen, y, p).mean(axis=-1)


def best_lambda(err_mean: np.ndarray, err_pirt: np.ndarray) -> float:
    """gp-IRT's weight on the mean: the lambda in [0, 1] minimizing
    sum (lambda err_mean + (1 - lambda) err_pirt)^2 over replayed evaluations."""
    d = np.asarray(err_pirt) - np.asarray(err_mean)
    den = float((d**2).sum())
    return float(np.clip((np.asarray(err_pirt) * d).sum() / den, 0.0, 1.0)) if den > 0 else 0.5


def random_ranks(tasks: int, draws: int, rng) -> np.ndarray:
    """(draws, tasks) ranks of the tasks in a random order: rank < n is a uniform n-subset, and
    the subsets of one draw are nested across budgets."""
    return rng.random((draws, tasks)).argsort(axis=1).argsort(axis=1)


def anchors(X: np.ndarray, k: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """literature_baselines.anchor_tasks without its warning when X has fewer than k distinct
    rows (a few training agents): then fewer than k anchors are run."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return anchor_tasks(X, k, seed)


# --- TITRATE-style adaptive testing ----------------------------------------------------------


def titrate_path(y: np.ndarray, a: np.ndarray, b: np.ndarray, n_max: int | None = None,
                 mu: float = 0.0, sd: float = 1.0):
    """Run tasks one at a time, each the unused one with the most information at the current
    ability. Returns the order and, after each task, the fill-in estimate (before the replay bias
    is taken off) and its standard error: arrays indexed by (tasks run - 1)."""
    N = len(a)
    n_max = n_max or N
    used = np.zeros(N, dtype=bool)
    theta = np.array([mu])
    order, raw, se = np.empty(n_max, dtype=int), np.empty(n_max), np.empty(n_max)
    for t in range(n_max):
        p = predict(theta[0], a, b)
        info = np.where(used, -np.inf, a**2 * p * (1 - p))
        j = int(np.argmax(info))
        used[j], order[t] = True, j
        theta = ability(y, used[None, :], a, b, mu, sd, theta0=theta)
        p = predict(theta[0], a, b)
        q, rest = p * (1 - p), ~used
        raw[t] = (y[used].sum() + p[rest].sum()) / N
        precision = 1 / sd**2 + (a[used] ** 2 * q[used]).sum()
        se[t] = np.sqrt(q[rest].sum() + (a[rest] * q[rest]).sum() ** 2 / precision) / N
    return order, raw, se


def conformal_quantile(scores: np.ndarray, level: float = 0.95) -> float:
    """The ceil(level (J + 1))-th smallest of J scores (the largest if that exceeds J)."""
    s = np.sort(np.asarray(scores, dtype=float))
    k = int(np.ceil(level * (len(s) + 1)))
    return float(s[min(k, len(s)) - 1])


def stop_index(se: np.ndarray, c: float, eps: float = EPS, n_min: int = N_MIN) -> np.ndarray:
    """Per row of se (runs x tasks run - 1): the index of the first n >= n_min with c se <= eps;
    the last index (every task run, se = 0) if none."""
    ok = c * np.atleast_2d(se) <= eps
    ok[:, : n_min - 1] = False
    ok[:, -1] = True
    return ok.argmax(axis=1)


def calibrate_stop(err: np.ndarray, se: np.ndarray, beta: np.ndarray, eps: float = EPS,
                   level: float = 0.95, grid: np.ndarray = STOP_GRID) -> float:
    """The smallest c in grid for which, with it and every larger c, at least `level` of the
    replayed agents stop within eps of their score (err, se: replayed agents x tasks run - 1)."""
    rows = np.arange(len(err))
    share = []
    for c in grid:
        t = stop_index(se, c, eps)
        share.append(float((np.abs(err[rows, t] - beta[t]) <= eps + 1e-12).mean()))
    ok = np.minimum.accumulate(np.array(share)[::-1])[::-1] >= level
    return float(grid[ok.argmax()]) if ok.any() else float(grid[-1])


# --- one held-out agent: the IRT methods -----------------------------------------------------


def metrics(est, truth: float, half=None) -> dict:
    err = np.atleast_1d(np.asarray(est, dtype=float)) - truth
    out = {"bias": err.mean(), "mse": (err**2).mean(), "mae": np.abs(err).mean(),
           "within_4": (np.abs(err) <= EPS + 1e-12).mean(), "draws": len(err),
           "coverage": np.nan, "half_width": np.nan}
    if half is not None:
        half = np.broadcast_to(np.asarray(half, dtype=float), err.shape)
        out["coverage"], out["half_width"] = (np.abs(err) <= half).mean(), half.mean()
    return out


def replay(Y: np.ndarray, train: np.ndarray, budgets, draws: int, seeds: int, rng) -> dict:
    """Each training agent left out of the fit in turn: gp-IRT's lambda per selection and budget,
    and TITRATE's mean error, multipliers and stopping multiplier."""
    errors = {(sel, n): ([], []) for sel in ("random", "anchor", "anchor-IRT") for n in budgets}
    E, SE = [], []
    for jj, j in enumerate(train):
        rest = np.delete(train, jj)
        _, a1, b1 = fit_2pl(Y[rest])
        _, a2, b2 = fit_2pl(Y[rest], titrate=True)
        y = Y[j]
        truth = y.mean()
        rank = random_ranks(len(y), draws, rng)
        for n in budgets:
            seen = rank < n
            p = predict(ability(y, seen, a1, b1, sd=TB_SD), a1, b1)
            errors["random", n][0].append((seen * y).sum(1) / n - truth)
            errors["random", n][1].append(fill_in(y, seen, p) - truth)
        for sel, X in (("anchor", Y[rest].T), ("anchor-IRT", np.column_stack([a1, a1 * b1]))):
            for n in budgets:
                seen, wmean = np.zeros((seeds, len(y)), dtype=bool), np.empty(seeds)
                for s in range(seeds):
                    idx, w = anchors(X, n, s)
                    seen[s, idx], wmean[s] = True, (w * y[idx]).sum()
                p = predict(ability(y, seen, a1, b1, sd=TB_SD), a1, b1)
                errors[sel, n][0].append(wmean - truth)
                errors[sel, n][1].append(fill_in(y, seen, p) - truth)
        _, raw, se = titrate_path(y, a2, b2)
        E.append(raw - truth)
        SE.append(se)
    lam = {key: best_lambda(np.concatenate(m), np.concatenate(p)) for key, (m, p) in errors.items()}
    E, SE = np.array(E), np.array(SE)
    beta = E.mean(axis=0)
    c_fixed = {n: conformal_quantile(np.abs(E[:, n - 1] - beta[n - 1]) / SE[:, n - 1])
               for n in budgets}
    return {"lambda": lam, "beta": beta, "c_fixed": c_fixed, "c_stop": calibrate_stop(E, SE, beta)}


def evaluate_irt(job) -> list[dict]:
    """job = (split, agent index, training indices, Y, cost, budgets, draws, seeds, replay draws,
    replay seeds, seed): one row per method and budget for the held-out agent."""
    split, i, train, Y, C, budgets, draws, seeds, replay_draws, replay_seeds, seed = job
    rng = np.random.default_rng(seed)
    train = np.asarray(train)
    y, cost, N = Y[i], C[i], Y.shape[1]
    truth = y.mean()
    _, a_tb, b_tb = fit_2pl(Y[train])
    _, a_ti, b_ti = fit_2pl(Y[train], titrate=True)
    tuned = replay(Y, train, budgets, replay_draws, replay_seeds, rng)
    rows = []

    def add(method, n, est, seen, half=None, **extra):
        seen = np.atleast_2d(seen)
        share = (seen * cost).sum(1) / cost.sum()
        rows.append({"split": split, "agent_index": i, "method": method, "budget": n,
                     "tasks": seen.sum(1).mean(), "token_share": share.mean(),
                     **metrics(est, truth, half), **extra})

    rank = random_ranks(N, draws, rng)
    for n in budgets:
        seen = rank < n
        mean = (seen * y).sum(1) / n
        s2 = (seen * (y - mean[:, None]) ** 2).sum(1) / (n - 1)
        add("random: mean", n, mean, seen, Z * np.sqrt((1 - n / N) * s2 / n))
        p = predict(ability(y, seen, a_tb, b_tb, sd=TB_SD), a_tb, b_tb)
        pirt, lam = fill_in(y, seen, p), tuned["lambda"]["random", n]
        add("random: IRT", n, p.mean(1), seen)
        add("random: p-IRT", n, pirt, seen)
        add("random: gp-IRT", n, lam * mean + (1 - lam) * pirt, seen, gp_lambda=lam)
        r = y - p
        r_mean = (seen * r).sum(1) / n
        r_var = (seen * (r - r_mean[:, None]) ** 2).sum(1) / (n - 2)  # one fitted parameter
        add("random: IRT + correction", n, p.mean(1) + r_mean, seen,
            Z * np.sqrt((1 - n / N) * r_var / n))

    for sel, X in (("anchor", Y[train].T), ("anchor-IRT", np.column_stack([a_tb, a_tb * b_tb]))):
        for n in budgets:
            seen, wmean = np.zeros((seeds, N), dtype=bool), np.empty(seeds)
            for s in range(seeds):
                idx, w = anchors(X, n, s)
                seen[s, idx], wmean[s] = True, (w * y[idx]).sum()
            p = predict(ability(y, seen, a_tb, b_tb, sd=TB_SD), a_tb, b_tb)
            pirt, lam = fill_in(y, seen, p), tuned["lambda"][sel, n]
            add(f"{sel}: weighted mean", n, wmean, seen)
            add(f"{sel}: IRT", n, p.mean(1), seen)
            add(f"{sel}: p-IRT", n, pirt, seen)
            add(f"{sel}: gp-IRT", n, lam * wmean + (1 - lam) * pirt, seen, gp_lambda=lam)

    order, raw, se = titrate_path(y, a_ti, b_ti)
    beta = tuned["beta"]

    def run_first(n):
        seen = np.zeros(N, dtype=bool)
        seen[order[:n]] = True
        return seen

    for n in budgets:
        c = tuned["c_fixed"][n]
        add("TITRATE-style", n, raw[n - 1] - beta[n - 1], run_first(n), c * se[n - 1],
            multiplier=c, replay_bias=beta[n - 1])
    t = int(stop_index(se, tuned["c_stop"])[0])
    add("TITRATE-style, stop at 4 points", "stop", raw[t] - beta[t], run_first(t + 1),
        tuned["c_stop"] * se[t], multiplier=tuned["c_stop"], replay_bias=beta[t])
    print(f"{split} {i}: done", flush=True)
    return rows


# --- ours on the fixed 500 tasks ------------------------------------------------------------


def equal_chance_reach(F: np.ndarray, cost: np.ndarray, r_rel: np.ndarray, policy: str,
                       kappa: float, block: int = BLOCK) -> tuple[np.ndarray, np.ndarray]:
    """The policy's reach probabilities and, for these fixed tasks, the equal-chance ones that
    balanced.equal_chance_draws uses: P_1 the stratum's common m / N, later steps capped at it."""
    reach = reach_for(F, cost, r_rel, policy, kappa)
    _, _, p_common = equal_chance_uniforms(reach[None, :, 0], F[None, :, 0], block,
                                           np.random.default_rng(0))
    reach_eq = np.minimum(reach, p_common[0][:, None])
    reach_eq[:, 0] = p_common[0]
    return reach, reach_eq


def expected_share(F, cost, r_rel, policy: str, kappa: float) -> float:
    """Expected tokens as a share of finishing every run: sum of cost_k P(reach step k)."""
    _, reach_eq = equal_chance_reach(F, cost, r_rel, policy, kappa)
    return float((cost * reach_eq).sum() / cost.sum())


def kappa_for_share(F, cost, r_rel, policy: str, share: float, lo: float = 1e-4,
                    hi: float = 1e3) -> float:
    """Bisection (in log kappa) for the kappa whose expected token share is `share`."""
    if expected_share(F, cost, r_rel, policy, lo) >= share:
        return lo
    if expected_share(F, cost, r_rel, policy, hi) <= share:
        return hi
    for _ in range(40):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if expected_share(F, cost, r_rel, policy, mid) < share else (lo, mid)
    return float(np.sqrt(lo * hi))


def ours_draws(F, cost, r_rel, policy: str, kappa: float, replicates: int, rng,
               block: int = BLOCK, chunk: int = 100, lengths=None, floor_scale=None) -> dict:
    """Equal-chance in-run stopping replicated on the same tasks: per replicate, the score's error
    against the full-run score, tokens paid, and the half-widths of the proven interval and of
    its realized-score part.

    With floor_scale (and the runs' lengths), the same batches are also scored by worst_case.py's
    cross-fitted shift: each stratum's runs are re-scored with the predictor shifted by the
    agent's strength, fitted on the other strata's finished runs (each weighted by one over its
    chance of finishing). The stopping decisions, and so the tokens, do not change. Its interval
    is the proven one (worst_case.strata_variance), without and with the model floor scaled by
    floor_scale; keys err_cf, half_cf[_floor][_realized]."""
    n, y = len(F), F[:, -1]
    T = cost.shape[1]
    reach, reach_eq = equal_chance_reach(F, cost, r_rel, policy, kappa, block)
    table, omega_table = stopping.estimate_table(F, reach_eq), later_step_table(F, reach_eq)
    paid_table = np.concatenate([np.zeros((n, 1)), np.cumsum(cost, axis=1)], axis=1)
    tasks = np.arange(n)
    out = {"err": [], "paid": [], "half": [], "half_realized": []}
    crossfit = floor_scale is not None
    if crossfit:
        real = np.arange(T)[None, :] < np.asarray(lengths)[:, None]
        posthoc = wc.Variant(posthoc="shift")
        out.update({k: [] for k in ("err_cf", "half_cf", "half_cf_realized", "half_cf_floor",
                                    "half_cf_floor_realized")})
    for s in range(0, replicates, chunk):
        r = min(chunk, replicates - s)
        f0 = np.tile(F[:, 0], (r, 1))
        u, stratum, _ = equal_chance_uniforms(np.tile(reach[:, 0], (r, 1)), f0, block, rng)
        steps = stopping.sample_stop_steps(reach_eq[None], u)
        est = table[tasks, steps]
        var, df = proven_variance(est, f0, steps >= 1, stratum, omega_table[tasks, steps], n)
        mean = est.mean(axis=1)
        theta = np.clip(mean, 0, 1)
        q = student_t.ppf(0.975, df)
        out["err"].append(mean - y.mean())
        out["paid"].append(paid_table[tasks, steps].sum(axis=1) / cost.sum())
        out["half"].append(q * np.sqrt(np.maximum(var, 0)))
        out["half_realized"].append(q * np.sqrt(np.maximum(var - theta * (1 - theta) / n, 0)))
        if crossfit:
            started = steps >= 1
            ri, ji = np.nonzero(started)
            done = np.where(steps >= T, 1 / reach_eq[:, -1], 0.0)  # finished: 1 / P(finish)
            g0, G, _ = wc.crossfit(F, real, y, np.tile(tasks, (r, 1)), ri, ji, done, stratum,
                                   posthoc)
            e, omega = g0.copy(), np.zeros((r, n))
            e[ri, ji] = wc.estimates_at(G, reach_eq[ji], steps[ri, ji])
            omega[ri, ji] = later_step_table(G, reach_eq[ji])[np.arange(len(ji)), steps[ri, ji]]
            mean = e.mean(axis=1)
            theta = np.clip(mean, 0, 1)
            out["err_cf"].append(mean - y.mean())
            p1 = np.tile(reach_eq[:, 0], (r, 1))
            for key, scale in (("half_cf", 0.0), ("half_cf_floor", floor_scale)):
                v, d = wc.strata_variance(e, g0, started, stratum, omega, p1, scale)
                q = student_t.ppf(0.975, np.maximum(d, 1.0))
                out[key].append(q * np.sqrt(theta * (1 - theta) / n + v / n**2))
                out[key + "_realized"].append(q * np.sqrt(v / n**2))
    return {k: np.concatenate(v) for k, v in out.items()}


CROSSFIT = ", cross-fitted shift"
FLOORED = ", cross-fitted shift + scaled model floor"


def evaluate_ours(job) -> list[dict]:
    """job = (split, agent, F, cost, r_rel, lengths, policy, replicates, seed, floor_scale): ours
    at a grid of token shares, from the least our floor allows up to 75%. With floor_scale (not
    None), also the cross-fitted shift on the same draws, as policies policy + CROSSFIT (proven
    interval) and policy + FLOORED (with the scaled model floor)."""
    split, agent, F, cost, r_rel, lengths, policy, replicates, seed, floor_scale = job
    rng = np.random.default_rng(seed)
    lowest = expected_share(F, cost, r_rel, policy, 1e-4)
    variants = {policy: ("err", "half")}
    if floor_scale is not None:
        variants.update({policy + CROSSFIT: ("err_cf", "half_cf"),
                         policy + FLOORED: ("err_cf", "half_cf_floor")})
    rows = []
    for target in [lowest] + [s for s in SHARE_GRID if s > 1.02 * lowest]:
        kappa = kappa_for_share(F, cost, r_rel, policy, target)
        d = ours_draws(F, cost, r_rel, policy, kappa, replicates, rng, lengths=lengths,
                       floor_scale=floor_scale)
        for name, (e, h) in variants.items():
            err = d[e]
            rows.append({"split": split, "agent": agent, "policy": name, "kappa": kappa,
                         "target_share": target, "token_share": d["paid"].mean(),
                         "bias": err.mean(), "mse": (err**2).mean(), "mae": np.abs(err).mean(),
                         "within_4": (np.abs(err) <= EPS + 1e-12).mean(),
                         "coverage": (np.abs(err) <= d[h]).mean(),
                         "coverage_realized": (np.abs(err) <= d[h + "_realized"]).mean(),
                         "half_width": d[h].mean(),
                         "half_width_realized": d[h + "_realized"].mean(), "replicates": len(err),
                         "floor_scale": np.nan if floor_scale is None else floor_scale})
    print(f"{split} ours {policy} {agent}: done", flush=True)
    return rows


OURS_LOG = ("mse", "mae", "half_width", "half_width_realized")
OURS_LINEAR = ("bias", "within_4", "coverage", "coverage_realized")


def ours_at(curve: pd.DataFrame, share: float) -> dict:
    """One agent's simulated points, interpolated (in log share) to a token share. Below our
    lowest share (or above the highest) it is the nearest point, flagged."""
    c = curve.sort_values("token_share").drop_duplicates("token_share")
    x = np.log(c["token_share"].to_numpy())
    s = float(np.clip(np.log(share), x[0], x[-1]))
    out = {"token_share": float(np.exp(s)), "at_lowest": bool(np.log(share) < x[0] - 1e-9),
           "at_highest": bool(np.log(share) > x[-1] + 1e-9)}
    for col in OURS_LOG:
        out[col] = float(np.exp(np.interp(s, x, np.log(c[col].to_numpy()))))
    for col in OURS_LINEAR:
        out[col] = float(np.interp(s, x, c[col].to_numpy()))
    return out


# --- data, summaries and the driver ---------------------------------------------------------


def load(inputs: Path):
    """Agents (sorted: names start with the submission date), tasks, outcomes and run tokens
    (agents x tasks), and the prediction rows."""
    d = pd.read_pickle(inputs)
    Y = d[d["k"] == 0].pivot(index="agent", columns="task_id", values="outcome").sort_index()
    Y = Y[sorted(Y.columns)]
    C = d.groupby(["agent", "task_id"])["next_cost"].sum().unstack().loc[Y.index, Y.columns]
    return list(Y.index), list(Y.columns), Y.to_numpy(dtype=float), C.to_numpy(dtype=float), d


def training_sets(agents: list[str], split: str) -> dict[int, list[int]]:
    out = {}
    for i, a in enumerate(agents):
        if split == "loao":
            train = [j for j in range(len(agents)) if j != i]
        else:  # only agents submitted earlier
            train = [j for j, b in enumerate(agents) if b[:8] < a[:8]]
        if len(train) >= MIN_TRAIN:
            out[i] = train
    return out


def groups(agents: list[str], Y: np.ndarray, train_sets: dict) -> pd.DataFrame:
    """Per scored agent: its date and score, and whether it is among the newest (the last
    submission date), the strongest quarter (of the scored agents), or the frontier (above every
    agent its model was fitted on)."""
    scored = sorted(train_sets)
    score = Y.mean(axis=1)
    top = set(sorted(scored, key=lambda i: -score[i])[: round(len(scored) / 4)])
    last = max(agents[i][:8] for i in scored)
    return pd.DataFrame([{"agent_index": i, "agent": agents[i], "date": agents[i][:8],
                          "true_score": score[i], "newest": agents[i][:8] == last,
                          "strongest": i in top,
                          "frontier": score[i] > score[train_sets[i]].max()} for i in scored])


def summarize(rows: pd.DataFrame, prefix: str = "") -> dict:
    """Over agents: token share, errors, biases by group, the worst agent, within 4, coverage."""
    rmse = np.sqrt(rows[f"{prefix}mse"])
    worst = int(rmse.to_numpy().argmax())
    out = {f"{prefix}token_share": rows[f"{prefix}token_share"].mean(),
           f"{prefix}mae": rows[f"{prefix}mae"].mean(),
           f"{prefix}rmse": float(np.sqrt(rows[f"{prefix}mse"].mean())),
           f"{prefix}bias": rows[f"{prefix}bias"].mean()}
    for g in ("newest", "strongest", "frontier"):
        sel = rows[g].to_numpy(dtype=bool)
        out[f"{prefix}bias_{g}"] = rows[f"{prefix}bias"][sel].mean() if sel.any() else np.nan
    out.update({f"{prefix}worst_rmse": float(rmse.iloc[worst]),
                f"{prefix}worst_agent": rows["agent"].iloc[worst],
                f"{prefix}within_4": rows[f"{prefix}within_4"].mean(),
                f"{prefix}coverage": rows[f"{prefix}coverage"].mean(),
                f"{prefix}half_width": rows[f"{prefix}half_width"].mean()})
    return out


def ours_inputs(path: Path):
    """Per agent: (F, cost, r_rel, run lengths) and the policy. With a learned remaining cost r_hat
    (the inputs cost_aware.py writes), the learned-remaining-cost policy, with r_hat relative to
    its mean at step 0 as in baselines.py; without one, tracking (r_rel = 1)."""
    d = pd.read_pickle(path)
    out = {}
    for agent, g in d.groupby("agent", sort=True):
        F, cost = pad_runs(g)
        r_rel = np.ones_like(cost)
        if "r_hat" in d.columns:
            runs = [x.sort_values("k")["r_hat"].to_numpy()
                    for _, x in g.groupby("task_id", sort=True)]
            for j, r in enumerate(runs):
                r_rel[j, : len(r)] = r
            r_rel = r_rel / r_rel[:, 0].mean()
        lengths = g.groupby("task_id", sort=True).size().to_numpy()
        out[agent] = (F, cost, r_rel, lengths)
    return out, ("+ predicted cost" if "r_hat" in d.columns else "tracking")


def floor_scales(arrays: dict, split: str) -> dict[str, float]:
    """The model floor's scale per agent, from other agents only, as worst_case.py: the median of
    worst_case.model_scale_ratio over the other agents (loao), or over the earlier agents with
    predictions (temporal); 1 (the unscaled floor) when there are none."""
    ratios = {a: wc.model_scale_ratio(v[0]) for a, v in arrays.items()}
    out = {}
    for a in ratios:
        if split == "loao":
            others = [ratios[b] for b in ratios if b != a]
        else:
            others = [ratios[b] for b in ratios if b[:8] < a[:8]]
        out[a] = float(np.median(others)) if others else 1.0
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--inputs", type=Path, default=Path("data/predictor/cost_aware_inputs.pkl"))
    parser.add_argument("--temporal-inputs", type=Path,
                        default=Path("data/predictor/cost_aware_temporal_inputs.pkl"))
    parser.add_argument("--split", choices=["loao", "temporal", "both"], default="both")
    parser.add_argument("--draws", type=int, default=1000, help="random draws per agent and budget")
    parser.add_argument("--seeds", type=int, default=10, help="k-means seeds per agent and budget")
    parser.add_argument("--replay-draws", type=int, default=100)
    parser.add_argument("--replay-seeds", type=int, default=2)
    parser.add_argument("--replicates", type=int, default=1000, help="our stopping draws per point")
    parser.add_argument("--agents", type=int,
                        help="only the first this many scored agents (a smoke test)")
    parser.add_argument("--tracking", action="store_true",
                        help="also simulate ours with the tracking policy")
    parser.add_argument("--crossfit", action="store_true",
                        help="also score ours with worst_case.py's cross-fitted shift")
    parser.add_argument("--reuse-irt", type=Path,
                        help="take the IRT methods' rows from this irt_baselines CSV (they are "
                             "deterministic given the seeds) and simulate only ours")
    parser.add_argument("--tag", default="", help="added to the output names, e.g. _crossfit")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args()

    agents, _, Y, C, _ = load(args.inputs)
    splits = ["loao", "temporal"] if args.split == "both" else [args.split]
    jobs, ours_jobs, info, headline = [], [], [], {}
    for s, split in enumerate(splits):
        train_sets = training_sets(agents, split)
        if args.agents:
            train_sets = {i: train_sets[i] for i in sorted(train_sets)[: args.agents]}
        info.append(groups(agents, Y, train_sets).assign(split=split))
        jobs += [(split, i, train, Y, C, BUDGETS, args.draws, args.seeds, args.replay_draws,
                  args.replay_seeds, [s, i]) for i, train in sorted(train_sets.items())]
        arrays, policy = ours_inputs(args.inputs if split == "loao" else args.temporal_inputs)
        headline[split] = policy
        scales = floor_scales(arrays, split) if args.crossfit else {}
        policies = [policy] + (["tracking"] if args.tracking and policy != "tracking" else [])
        for i in sorted(train_sets):
            F, cost, r_rel, lengths = arrays[agents[i]]
            ours_jobs += [(split, agents[i], F, cost, r_rel, lengths, p, args.replicates,
                           [s, i, 7 + k], scales.get(agents[i]) if p == policy else None)
                          for k, p in enumerate(policies)]
    info = pd.concat(info, ignore_index=True)
    if args.reuse_irt:
        res = pd.read_csv(args.reuse_irt, dtype={"budget": str})
        res = res[[c for c in res.columns if not c.startswith("ours_") and c != "rmse"]]
        res = res.merge(info[["split", "agent"]], on=["split", "agent"])
        jobs = []

    for var in THREAD_VARS:  # one thread per worker: other jobs share the machine
        os.environ[var] = "1"
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        ours = pd.DataFrame([r for rows in pool.imap_unordered(evaluate_ours, ours_jobs)
                             for r in rows])
        if jobs:
            res = pd.DataFrame([r for rows in pool.imap_unordered(evaluate_irt, jobs)
                                for r in rows])
            res = info.merge(res, on=["split", "agent_index"]).drop(columns="agent_index")
    args.out.mkdir(parents=True, exist_ok=True)
    ours = ours.sort_values(["split", "policy", "agent", "target_share"])
    ours.to_csv(args.out / f"irt_baselines{args.tag}_ours.csv", index=False)

    variants = [("ours", ""), ("ours_cf", CROSSFIT), ("ours_cf_floor", FLOORED)]
    matched = []
    for row in res.itertuples():
        mine = ours[(ours["split"] == row.split) & (ours["agent"] == row.agent)]
        out = {}
        for prefix, suffix in variants:
            curve = mine[mine["policy"] == headline[row.split] + suffix]
            if len(curve):
                out.update({f"{prefix}_{k}": v for k, v in ours_at(curve, row.token_share).items()})
        if (mine["policy"] == "tracking").any():  # like for like across splits
            tracking = ours_at(mine[mine["policy"] == "tracking"], row.token_share)
            out.update({f"ours_tracking_{k}": tracking[k]
                        for k in ("mse", "mae", "bias", "within_4")})
        matched.append(out)
    res = pd.concat([res.reset_index(drop=True), pd.DataFrame(matched)], axis=1)
    present = [prefix for prefix, _ in variants if f"{prefix}_mse" in res]
    res["rmse"] = np.sqrt(res["mse"])
    for prefix in present:
        res[f"{prefix}_rmse"] = np.sqrt(res[f"{prefix}_mse"])
    res["budget"] = res["budget"].astype(str)
    res.to_csv(args.out / f"irt_baselines{args.tag}.csv", index=False)

    summary = []
    for (split, method, budget), g in res.groupby(["split", "method", "budget"], sort=False):
        row = {"split": split, "method": method, "budget": budget, "agents": len(g),
               "tasks": g["tasks"].mean(), **summarize(g),
               "token_share_min": g["token_share"].min(),
               "token_share_max": g["token_share"].max()}
        for prefix in present:
            row.update({**summarize(g, f"{prefix}_"),
                        f"{prefix}_coverage_realized": g[f"{prefix}_coverage_realized"].mean(),
                        f"{prefix}_half_width_realized": g[f"{prefix}_half_width_realized"].mean(),
                        f"{prefix}_agents_at_lowest": int(g[f"{prefix}_at_lowest"].sum())})
            if prefix == "ours":
                row["ours_policy"] = headline[split]
        if "ours_tracking_mse" in g:
            row.update({"ours_tracking_rmse": float(np.sqrt(g["ours_tracking_mse"].mean())),
                        "ours_tracking_mae": g["ours_tracking_mae"].mean(),
                        "ours_tracking_within_4": g["ours_tracking_within_4"].mean()})
        summary.append(row)
    summary = pd.DataFrame(summary)
    summary.to_csv(args.out / f"irt_baselines{args.tag}_summary.csv", index=False)

    cols = ["token_share", "mae", "rmse", "bias", "bias_newest", "bias_strongest", "worst_rmse",
            "within_4", "coverage"] + [f"{p}_{k}" for p in present for k in ("rmse", "within_4")]
    show = summary[["split", "method", "budget", "tasks", *cols]].copy()
    show[cols] = 100 * show[cols]
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        print(show.round(2).to_string(index=False))
    print(f"wrote {args.out}/irt_baselines{args.tag}.csv, _summary.csv and _ours.csv")


if __name__ == "__main__":
    main()
