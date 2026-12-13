"""Error bars on small batches: floors, a weight cap and seven interval types, n = 50 to 500 tasks.

    python predictor/small_batch.py                          # everything, 2 workers
    python predictor/small_batch.py --sizes 100 --agents 4 --replicates 100:500 --name pilot
    python predictor/small_batch.py --summary-only           # tables from small_batch.csv again
    python predictor/small_batch.py --sizes 100 --seed 1 --skip-slow --name small_batch_seed1
                                                             # n = 100 again on fresh draws

Question. The 95% intervals are mean +/- 1.96 sd / sqrt(n) (runtime.py's `standard` design,
coverage/THEORY.md Theorem 2a) or the `balanced` design's proven variance with a t quantile
(balanced.proven_variance, THEORY_BALANCED.md Theorem B4). Both are asymptotic. On a small batch
few runs start, a handful of heavily weighted runs dominate and the estimate is skewed. Which
floor, weight cap and interval keep the coverage on 50 to 500 tasks, and at what compute?

Simulation, as in balanced.py: for each of the 37 held-out Verified agents (gold LightGBM
predictions and learned remaining cost from cost_aware.py), each replicate draws n of its 500
tasks with replacement, so the target is the agent's rate on all 500 (Theorem 2a's population
setting); coverage of the batch's own full-run rate is also recorded. The policy is the
learned-remaining-cost policy of runtime.py, P_k = running min of clip(kappa sqrt(f (1 - f) / r),
floor, 1), with kappa tuned for each floor on the other 36 agents (the exact standard-design
compute, as cost_aware.py tunes it). Designs:

    standard    independent stopping uniforms
    balanced    equal-chance strata of 50 (balanced.equal_chance_uniforms); n = 50 is one stratum

Levers:

    floor       0.05 (the default), 0.1, 0.2: every weight 1 / P_k is at most 1 / floor, and
                every run's estimate lies in [1 - 1 / floor, 1 / floor]
    weight cap  the estimate uses min(1 / P_k, W) instead of 1 / P_k, W = 15, 10 or 5 when it binds.
                Stopping is unchanged, so the cost is too. Biased: runs that continue below
                P = 1 / W count less than they should, which pulls the score towards the
                predictor's guesses. Estimates then lie in [1 - W, W].

Intervals (each 95%, two-sided):

    standard design, on the n per-run estimates (independent and identically distributed):
      normal                 mean +/- 1.96 sd / sqrt(n): the runtime's (current)
      t                      Student t with n - 1 df
      t, started df          Student t with (runs started - 1) df: most of the variance comes
                             from the started runs, as in the balanced interval's df
      bootstrap percentile   2,000 resamples of the n estimates
      bootstrap-t            the same resamples, studentized
      empirical Bernstein    Maurer and Pontil (2009), Theorem 4, delta / 2 per side, with the
                             range [a, b] from the floor (or the cap)
      betting                Waudby-Smith and Ramdas (2024, JRSS-B), the hedged capital process
                             (theta = 1/2) with predictable plug-in bets for a fixed n,
                             lambda_t = sqrt(2 log(2 / alpha) / (n sigma_hat^2_{t-1})) truncated at
                             c / m and c / (1 - m) with c = 1/2, and the running intersection, on
                             the estimates rescaled from [a, b] to [0, 1]
    balanced design (its per-run estimates are dependent within a stratum, so the intervals
    above do not apply as they stand):
      proven t               balanced.proven_variance with t, sum (m - 1) df: the runtime's (current)
      proven normal          the same variance with 1.96

Metrics per agent: coverage (and misses below and above), mean width, compute for the reported
width and the actual compute (variance of the estimate over replicates; also with the squared bias
added, for the capped estimates), both times tokens paid and relative to full runs as in
balanced.py, the bias, and how often the estimate lands more than 0.25 from the target.

Output: predictor/results/<name>.csv (one row per agent, n, design, floor, cap and interval),
<name>_kappas.csv (the tuned kappa per floor and agent) and <name>_summary.csv (over agents).
"""

from __future__ import annotations

import argparse
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "coverage"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import stopping
from balanced import equal_chance_uniforms, later_step_table, proven_variance
from experiments import pad_runs

RESULTS = Path(__file__).parent / "results"
FLOORS = (0.05, 0.1, 0.2)
CAPS = (15.0, 10.0, 5.0)
SIZES = (50, 100, 200, 500)
KAPPAS = np.geomspace(0.01, 3.0, 40)  # cost_aware.py's grid
BLOCK = 50
ALPHA = 0.05
Z = 1.96
BOOT = 2000
BET_C = 0.5
DESIGNS = ("standard", "balanced")
STANDARD_INTERVALS = ("normal", "t", "t, started df", "bootstrap percentile", "bootstrap-t",
                      "empirical Bernstein", "betting")
BALANCED_INTERVALS = ("proven t", "proven normal")
CURRENT = {"standard": "normal", "balanced": "proven t"}


# --- the policy, the estimate and its later-step noise ----------------------------------------


def pad(g: pd.DataFrame, col: str, fill: float) -> np.ndarray:
    """cost_aware.pad: one row per run (sorted by task id), padded with fill."""
    runs = [x.sort_values("k")[col].to_numpy() for _, x in g.groupby("task_id", sort=True)]
    out = np.full((len(runs), max(len(r) for r in runs)), fill)
    for i, r in enumerate(runs):
        out[i, : len(r)] = r
    return out


def reach_probs(F: np.ndarray, cost: np.ndarray, r_rel: np.ndarray, kappa: float,
                floor: float) -> np.ndarray:
    """The learned-remaining-cost policy (balanced.reach_for's "cost-aware") with any floor."""
    f = np.clip(F[:, :-1], 1e-4, 1 - 1e-4)
    target = np.where(cost > 0, kappa * np.sqrt(f * (1 - f) / r_rel), 1.0)
    return np.minimum.accumulate(np.clip(target, floor, 1.0), axis=1)


def exact_compute(F: np.ndarray, cost: np.ndarray, reach: np.ndarray) -> float:
    """Variance x expected cost of the standard design relative to full runs, exactly
    (optimal_policy.relative_compute)."""
    var, expected_cost = stopping.exact_moments(F, cost, reach)
    y = F[:, -1]
    return float((y.var() + var.mean()) * expected_cost.mean() / (y.var() * cost.sum(axis=1).mean()))


def estimate_table(F: np.ndarray, reach: np.ndarray, cap: float | None = None) -> np.ndarray:
    """table[:, s]: the estimate of a run stopped after step s. With a cap, each weight 1 / P_k
    becomes min(1 / P_k, cap) (biased); without, this is stopping.estimate_table."""
    weight = 1 / reach if cap is None else np.minimum(1 / reach, cap)
    inc = np.diff(F, axis=1) * weight
    return np.concatenate([F[:, :1], F[:, :1] + np.cumsum(inc, axis=1)], axis=1)


def later_step_table_capped(F: np.ndarray, reach: np.ndarray, cap: float | None) -> np.ndarray:
    """table[:, s]: for a run that started and stopped after step s, an unbiased estimate of
    Var(correction | started) for the estimator with weights w_k = min(1 / P_k, cap):

        omega_hat = sum_{j=2..s} (q_{j-1} - q_j) (C_s - C_{j-1})^2,

    with q_j = P_j / P_1 and C_s = sum_{k=2..s} w_k (f_k - f_{k-1}). Given a start the run
    reaches step j with probability q_j, so each pair of reached steps k, l is reweighted by
    1 / q_max(k, l), and (q_max - q_k q_l) / q_max = 1 - q_min(k, l) sums to the form above.
    It plays the part of balanced.later_step_table (the same expectation for cap None), so
    balanced.proven_variance stays conservative for the capped estimator's own mean."""
    n = len(F)
    weight = 1 / reach if cap is None else np.minimum(1 / reach, cap)
    a = np.diff(F, axis=1) * weight
    a[:, 0] = 0.0  # the sums start at k = 2
    C = np.cumsum(a, axis=1)
    q = reach / reach[:, :1]
    d = np.zeros_like(q)
    d[:, 1:] = q[:, :-1] - q[:, 1:]
    C_prev = np.zeros_like(C)
    C_prev[:, 1:] = C[:, :-1]
    D, E, G = np.cumsum(d, axis=1), np.cumsum(d * C_prev, axis=1), np.cumsum(d * C_prev ** 2, axis=1)
    return np.concatenate([np.zeros((n, 1)), C ** 2 * D - 2 * C * E + G], axis=1)


def estimate_range(floor: float, cap: float | None) -> tuple[float, float]:
    """Every run's estimate lies in [1 - w, w], w the largest weight (coverage/THEORY.md, Lemma 1)."""
    w = 1 / floor if cap is None else min(1 / floor, cap)
    return 1.0 - w, w


# --- intervals on the per-run estimates x (replicates, n) of the standard design ---------------


def t_interval(x: np.ndarray, df) -> tuple[np.ndarray, np.ndarray]:
    mean, se = x.mean(axis=1), x.std(axis=1, ddof=1) / np.sqrt(x.shape[1])
    half = student_t.ppf(1 - ALPHA / 2, df) * se
    return mean - half, mean + half


def normal_interval(x: np.ndarray, q: float = Z) -> tuple[np.ndarray, np.ndarray]:
    mean, se = x.mean(axis=1), x.std(axis=1, ddof=1) / np.sqrt(x.shape[1])
    return mean - q * se, mean + q * se


def bootstrap_intervals(x: np.ndarray, rng, boot: int = BOOT, chunk: int = 100):
    """Percentile and bootstrap-t intervals from the same `boot` resamples of each row, drawn as
    multinomial counts (fresh for each chunk of rows). Returns ((lo, hi), (lo, hi))."""
    R, n = x.shape
    mean, se = x.mean(axis=1), x.std(axis=1, ddof=1) / np.sqrt(n)
    out = np.empty((4, R))
    q = [ALPHA / 2, 1 - ALPHA / 2]
    for s in range(0, R, chunk):
        xs = x[s:s + chunk]
        W = rng.multinomial(n, np.full(n, 1 / n), size=boot).astype(float).T / n  # (n, boot)
        m1, m2 = xs @ W, (xs ** 2) @ W
        se_star = np.sqrt(np.maximum(m2 - m1 ** 2, 0.0) * n / (n - 1) / n)
        out[0:2, s:s + chunk] = np.quantile(m1, q, axis=1)
        t_star = (m1 - mean[s:s + chunk, None]) / np.maximum(se_star, 1e-12)
        t_lo, t_hi = np.quantile(t_star, q, axis=1)
        out[2, s:s + chunk] = mean[s:s + chunk] - t_hi * se[s:s + chunk]
        out[3, s:s + chunk] = mean[s:s + chunk] - t_lo * se[s:s + chunk]
    return (out[0], out[1]), (out[2], out[3])


def bernstein_interval(x: np.ndarray, lower: float, upper: float) -> tuple[np.ndarray, np.ndarray]:
    """Maurer and Pontil (2009), Theorem 4, for values in [lower, upper], each side at alpha / 2:
    mean +/- (sqrt(2 V ln(4 / alpha) / n) + 7 (upper - lower) ln(4 / alpha) / (3 (n - 1)))."""
    n, L = x.shape[1], np.log(4 / ALPHA)
    half = np.sqrt(2 * x.var(axis=1, ddof=1) * L / n) + 7 * (upper - lower) * L / (3 * (n - 1))
    mean = x.mean(axis=1)
    return mean - half, mean + half


def betting_interval(x: np.ndarray, lower: float, upper: float, c: float = BET_C,
                     iters: int = 36) -> tuple[np.ndarray, np.ndarray]:
    """Waudby-Smith and Ramdas (2024), hedged capital confidence interval for the mean of values
    in [lower, upper], in the order given (each row a sequence of independent draws).

    On z = (x - lower) / (upper - lower) in [0, 1] and a candidate mean m:
        K+_t(m) = prod_{i <= t} (1 + min(lam_i, c / m) (z_i - m))
        K-_t(m) = prod_{i <= t} (1 - min(lam_i, c / (1 - m)) (z_i - m))
    with the predictable plug-in bets for a fixed n, lam_i = sqrt(2 log(2 / alpha) /
    (n sigma2_{i-1})), sigma2_t = (1/4 + sum_{i <= t} (z_i - mu_i)^2) / (t + 1) and
    mu_t = (1/2 + sum_{i <= t} z_i) / (t + 1). The interval keeps the m at which
    max(K+_t, K-_t) / 2 stayed below 1 / alpha for every t <= n (the running intersection, valid
    by Ville's inequality). K+ falls and K- rises with m, so the two ends are found by bisection.
    """
    R, n = x.shape
    z = (x - lower) / (upper - lower)
    t = np.arange(1, n + 1)
    mu = (0.5 + np.cumsum(z, axis=1)) / (t + 1)
    sigma2 = (0.25 + np.cumsum((z - mu) ** 2, axis=1)) / (t + 1)
    sigma2_prev = np.concatenate([np.full((R, 1), 0.25), sigma2[:, :-1]], axis=1)
    lam = np.sqrt(2 * np.log(2 / ALPHA) / (n * sigma2_prev))
    bar = np.log(2 / ALPHA)

    def stays_below(m: np.ndarray, sign: int) -> np.ndarray:
        cap = c / m if sign > 0 else c / (1 - m)
        bet = np.minimum(lam, cap[:, None])
        log_k = np.cumsum(np.log1p(sign * bet * (z - m[:, None])), axis=1)
        return log_k.max(axis=1) < bar

    lo, hi = np.zeros(R), np.ones(R)  # lower end: the smallest m with K+ below the bar
    for _ in range(iters):
        mid = (lo + hi) / 2
        ok = stays_below(mid, +1)
        hi, lo = np.where(ok, mid, hi), np.where(ok, lo, mid)
    lower_end = hi
    lo, hi = np.zeros(R), np.ones(R)  # upper end: the largest m with K- below the bar
    for _ in range(iters):
        mid = (lo + hi) / 2
        ok = stays_below(mid, -1)
        lo, hi = np.where(ok, mid, lo), np.where(ok, hi, mid)
    return lower + (upper - lower) * lower_end, lower + (upper - lower) * lo


def standard_intervals(est: np.ndarray, started: np.ndarray, floor: float, cap: float | None,
                       rng, boot: int = BOOT, slow: bool = True) -> dict:
    """The standard design's intervals; slow=False leaves out the bootstrap, Bernstein and betting."""
    n = est.shape[1]
    out = {"normal": normal_interval(est),
           "t": t_interval(est, n - 1),
           "t, started df": t_interval(est, np.maximum(started.sum(axis=1) - 1, 1))}
    if slow:
        a, b = estimate_range(floor, cap)
        out["bootstrap percentile"], out["bootstrap-t"] = bootstrap_intervals(est, rng, boot)
        out["empirical Bernstein"] = bernstein_interval(est, a, b)
        out["betting"] = betting_interval(est, a, b)
    return out


def balanced_intervals(est, f0, started, strata, omega) -> dict:
    n = est.shape[1]
    var, df = proven_variance(est, f0, started, strata, omega, n)
    sd, mean = np.sqrt(np.maximum(var, 0.0)), est.mean(axis=1)
    q = student_t.ppf(1 - ALPHA / 2, df)
    return {"proven t": (mean - q * sd, mean + q * sd), "proven normal": (mean - Z * sd, mean + Z * sd)}


# --- the simulation ------------------------------------------------------------------------------


def chunk_size(n: int, T: int) -> int:
    """Replicates per chunk, so that a chunk's (replicates, n, T) arrays stay near 2.5 million."""
    return max(1, 2_500_000 // (n * T))


def standard_draws(F, reach, idx, paid_table, rng, caps):
    """Independent stopping: estimates per cap, tokens paid and stop steps, each (R, n)."""
    R, n = idx.shape
    tables = {cap: estimate_table(F, reach, cap) for cap in caps}
    u = rng.random((R, n))
    steps = np.empty((R, n), dtype=int)
    for s in range(0, R, chunk_size(n, F.shape[1])):
        ii = idx[s:s + chunk_size(n, F.shape[1])]
        steps[s:s + len(ii)] = stopping.sample_stop_steps(reach[ii], u[s:s + len(ii)])
    est = {cap: tables[cap][idx, steps] for cap in caps}
    return est, paid_table[idx, steps], steps


def balanced_draws(F, reach, idx, paid_table, rng, caps, floor, block=BLOCK):
    """Equal-chance strata (balanced.equal_chance_draws with a floor and caps): estimates and
    later-step noise per cap, tokens paid, stratum ids and stop steps, each (R, n)."""
    R, n = idx.shape
    est = {cap: np.empty((R, n)) for cap in caps}
    omega = {cap: np.empty((R, n)) for cap in caps}
    paid, strata, steps_all = np.empty((R, n)), np.empty((R, n), dtype=int), np.empty((R, n), dtype=int)
    size = chunk_size(n, F.shape[1])
    for s in range(0, R, size):
        ii = idx[s:s + size]
        r = len(ii)
        u, st, p_common = equal_chance_uniforms(reach[ii, 0], F[ii, 0], block, rng, floor)
        reach_eq = np.minimum(reach[ii], p_common[..., None])
        reach_eq[..., 0] = p_common
        steps = stopping.sample_stop_steps(reach_eq, u)
        flat_F, flat_reach = F[ii].reshape(r * n, -1), reach_eq.reshape(r * n, -1)
        at, flat_steps = np.arange(r * n), steps.reshape(-1)
        for cap in caps:
            est[cap][s:s + r] = estimate_table(flat_F, flat_reach, cap)[at, flat_steps].reshape(r, n)
            om = later_step_table(flat_F, flat_reach) if cap is None else \
                later_step_table_capped(flat_F, flat_reach, cap)
            omega[cap][s:s + r] = om[at, flat_steps].reshape(r, n)
        paid[s:s + r], strata[s:s + r], steps_all[s:s + r] = paid_table[ii, steps], st, steps
    return est, omega, paid, strata, steps_all


def caps_for(floor: float, caps=CAPS) -> list:
    """No cap, and every cap that binds at this floor (below the largest weight 1 / floor)."""
    return [None, *[c for c in caps if c < 1 / floor - 1e-9]]


def simulate(job) -> list[dict]:
    """job = (agent, seed, F, cost, r_rel, kappas {floor: kappa}, n, replicates, boot, floors,
    caps[, slow]). One row per design, floor, cap and interval. slow=False (default True) leaves
    out the bootstrap, Bernstein and betting intervals."""
    agent, seed, F, cost, r_rel, kappas, n, replicates, boot, floors, caps = job[:11]
    slow = job[11] if len(job) > 11 else True
    y = F[:, -1]
    target, var_y, full_cost = y.mean(), y.var(), cost.sum(axis=1).mean()
    paid_table = np.concatenate([np.zeros((len(F), 1)), np.cumsum(cost, axis=1)], axis=1)
    idx = np.random.default_rng([seed, n, 0]).integers(0, len(F), (replicates, n))
    batch_rate = y[idx].mean(axis=1)  # the batch's own full-run rate
    rows = []
    for d, design in enumerate(DESIGNS):
        for floor in floors:
            reach = reach_probs(F, cost, r_rel, kappas[floor], floor)
            cap_list = caps_for(floor, caps)
            rng = np.random.default_rng([seed, n, d, 1])  # the same draws for every floor
            if design == "standard":
                est, paid, steps = standard_draws(F, reach, idx, paid_table, rng, cap_list)
            else:
                est, omega, paid, strata, steps = balanced_draws(F, reach, idx, paid_table, rng,
                                                                 cap_list, floor)
            started = steps >= 1
            for cap in cap_list:
                if design == "standard":
                    boot_rng = np.random.default_rng([seed, n, 2])
                    intervals = standard_intervals(est[cap], started, floor, cap, boot_rng, boot, slow)
                else:
                    intervals = balanced_intervals(est[cap], F[idx, 0], started, strata, omega[cap])
                mean = est[cap].mean(axis=1)
                err = mean - target
                cell = {"agent": agent, "true_rate": target, "n": n, "design": design, "floor": floor,
                        "cap": np.nan if cap is None else cap, "kappa": kappas[floor],
                        "bias": float(err.mean()),
                        "skew": float(((err - err.mean()) ** 3).mean() / max(err.std(), 1e-12) ** 3),
                        "far_025": float((np.abs(err) > 0.25).mean()),
                        "relative_compute_actual": float(mean.var() * paid.mean() / (var_y / n * full_cost)),
                        "relative_compute_mse": float((err ** 2).mean() * paid.mean() / (var_y / n * full_cost)),
                        "cost_fraction": float(paid.mean() / full_cost),
                        "started": float(started.sum(axis=1).mean())}
                for name, (lo, hi) in intervals.items():
                    half = (hi - lo) / 2
                    rows.append({**cell, "interval": name,
                                 "coverage": float(((lo <= target) & (target <= hi)).mean()),
                                 "miss_below": float((hi < target).mean()),
                                 "miss_above": float((lo > target).mean()),
                                 "coverage_batch": float(((lo <= batch_rate) & (batch_rate <= hi)).mean()),
                                 "width": float((hi - lo).mean()),
                                 "width_01": float((np.clip(hi, 0, 1) - np.clip(lo, 0, 1)).mean()),
                                 "relative_compute_reported": float((half.mean() / Z) ** 2 * n * paid.mean()
                                                                    / (var_y * full_cost))})
    return rows


# --- tuning, the summary and the command line ------------------------------------------------------


def load_arrays(path: Path) -> dict:
    """{agent: (F, cost, r_rel)} as balanced.py and baselines.py build them."""
    inputs = pd.read_pickle(path)
    arrays = {}
    for agent, g in inputs.groupby("agent", sort=True):
        F, cost = pad_runs(g)
        r_hat = pad(g, "r_hat", 1.0)
        arrays[agent] = (F, cost, r_hat / r_hat[:, 0].mean())
    return arrays


def tune_kappas(arrays: dict, floors=FLOORS, kappas=KAPPAS) -> pd.DataFrame:
    """For each floor and agent, the kappa that minimizes the geometric mean of the exact
    standard-design compute over the other agents (cost_aware.policies' rule, any floor)."""
    rows = []
    agents = sorted(arrays)
    for floor in floors:
        logs = np.array([[np.log(exact_compute(F, cost, reach_probs(F, cost, r, k, floor))) for k in kappas]
                         for F, cost, r in (arrays[a] for a in agents)])
        for i, a in enumerate(agents):
            j = int(np.argmin(np.delete(logs, i, axis=0).mean(axis=0)))
            rows.append({"floor": floor, "agent": a, "kappa": float(kappas[j]),
                         "relative_compute_exact": float(np.exp(logs[i, j]))})
    return pd.DataFrame(rows)


def geo(s) -> float:
    return float(np.exp(np.log(s).mean()))


def summarize(res: pd.DataFrame) -> pd.DataFrame:
    """Over agents, per n, design, floor, cap and interval."""
    res = res.assign(cap=res["cap"].fillna(0))  # 0: no cap
    s = res.groupby(["n", "design", "floor", "cap", "interval"], sort=False).agg(
        agents=("agent", "size"), coverage=("coverage", "mean"), worst_coverage=("coverage", "min"),
        below_94=("coverage", lambda c: int((c < 0.94).sum())),
        miss_below=("miss_below", "mean"), miss_above=("miss_above", "mean"),
        coverage_batch=("coverage_batch", "mean"), worst_coverage_batch=("coverage_batch", "min"),
        width=("width", "mean"), width_01=("width_01", "mean"),
        reported=("relative_compute_reported", geo), worst_reported=("relative_compute_reported", "max"),
        actual=("relative_compute_actual", geo), mse=("relative_compute_mse", geo),
        max_abs_bias=("bias", lambda b: b.abs().max()), mean_abs_bias=("bias", lambda b: b.abs().mean()),
        far_025=("far_025", "mean"), worst_far_025=("far_025", "max"), skew=("skew", "median"),
        cost_fraction=("cost_fraction", "mean"), started=("started", "mean"))
    return s.reset_index()


def noise_floor(replicates: int, agents: int = 37, coverage: float = 0.95, draws: int = 20000) -> float:
    """Expected worst simulated coverage over `agents` agents whose true coverage is all `coverage`."""
    rng = np.random.default_rng(0)
    return float((rng.binomial(replicates, coverage, (draws, agents)).min(axis=1) / replicates).mean())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--inputs", type=Path, default=Path("data/predictor/cost_aware_inputs.pkl"))
    parser.add_argument("--name", default="small_batch")
    parser.add_argument("--sizes", default=",".join(map(str, SIZES)))
    parser.add_argument("--replicates", default="50:2000,100:6000,200:2000,500:2000",
                        help="replicates per batch size, size:count pairs")
    parser.add_argument("--boot", type=int, default=BOOT)
    parser.add_argument("--agents", help="a pilot: only the first this many agents, or those whose "
                                         "names contain one of these comma-separated pieces")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0,
                        help="moves every random stream (0: the published run); a check on fresh draws")
    parser.add_argument("--skip-slow", action="store_true",
                        help="leave out the bootstrap, Bernstein and betting intervals")
    parser.add_argument("--summary-only", action="store_true", help="summarize <name>.csv again")
    args = parser.parse_args()
    out = RESULTS / f"{args.name}.csv"

    if not args.summary_only:
        for var in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
            os.environ[var] = "1"  # one core per worker (spawned workers read this at import)
        arrays = load_arrays(args.inputs)
        agents = sorted(arrays)
        if args.agents and args.agents.isdigit():
            agents = agents[: int(args.agents)]
        elif args.agents:
            agents = [a for a in agents if any(p in a for p in args.agents.split(","))]
        kappa_path = RESULTS / f"{args.name}_kappas.csv"
        tuned = tune_kappas(arrays)  # on all 37 agents, whatever --agents is
        tuned.to_csv(kappa_path, index=False)
        print(tuned.groupby("floor").agg(kappa=("kappa", "median"), kappa_min=("kappa", "min"),
                                         kappa_max=("kappa", "max"),
                                         compute=("relative_compute_exact", geo)).round(4).to_string())
        reps = dict(tuple(map(int, p.split(":"))) for p in args.replicates.split(","))
        sizes = [int(s) for s in args.sizes.split(",")]
        jobs = []
        for n in sizes:  # the slow sizes first
            for i, a in enumerate(sorted(arrays)):
                if a in agents:
                    k = {fl: float(tuned[(tuned["floor"] == fl) & (tuned["agent"] == a)]["kappa"].iloc[0])
                         for fl in FLOORS}
                    jobs.append((a, i + 1000 * args.seed, *arrays[a], k, n, reps[n], args.boot, FLOORS,
                                 CAPS, not args.skip_slow))
        jobs.sort(key=lambda j: -j[6] * j[7])
        rows = []
        with Pool(args.workers) as pool:
            for k, r in enumerate(pool.imap_unordered(simulate, jobs), 1):
                rows += r
                print(f"{k}/{len(jobs)} done: {r[0]['agent']} n={r[0]['n']}", flush=True)
        res = pd.DataFrame(rows).sort_values(["n", "agent", "design", "floor", "cap"], kind="stable")
        res.to_csv(out, index=False)
        print(f"wrote {out}")

    res = pd.read_csv(out)
    summary = summarize(res)
    summary.to_csv(RESULTS / f"{args.name}_summary.csv", index=False)
    cols = ["n", "design", "floor", "cap", "interval", "coverage", "worst_coverage", "below_94",
            "miss_below", "miss_above", "width", "reported", "actual", "max_abs_bias", "far_025"]
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        print(summary[cols].round(4).to_string(index=False))
    print(f"wrote {RESULTS / (args.name + '_summary.csv')}")


if __name__ == "__main__":
    main()
