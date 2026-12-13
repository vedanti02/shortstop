"""The final recipe, evaluated end to end: one method instead of separately tuned parts.

    python -I predictor/final_recipe.py sweep --testbed verified   # the recipe at every size and floor
    python -I predictor/final_recipe.py sweep --testbed temporal   # kappa from earlier agents only
    python -I predictor/final_recipe.py sweep --testbed rebench    # SWE-rebench's 36 configurations
    python -I predictor/final_recipe.py main                       # the paper's main table
    python -I predictor/final_recipe.py paired                     # A/B differences, a spot check
    python -I predictor/final_recipe.py summary                    # the tables of final_recipe.md

The recipe (decided by the user, Dec 12):

    design      the balanced design: equal-chance strata of 50 (balanced.equal_chance_uniforms),
                with the learned-remaining-cost policy P_k = running min of
                clip(kappa sqrt(f (1 - f) / r), p_min, 1) (runtime.py's)
    estimate    after the batch, the cross-fitted logit shift of worst_case.py: each stratum's
                shift is fitted on the other strata's finished runs, weighted by one over their
                chance of finishing, and every run is re-scored with its own stop step and reach
                probabilities (worst_case.crossfit). With one stratum (50 tasks) there is nothing
                to fit it on, and the estimate is the plain one.
    interval    balanced.proven_variance with the scaled model floor: each stratum's variance is
                at least c sum (1 / P_1 - 1) g0 (1 - g0), c the median over the agents it may be
                tuned on of worst_case.model_scale_ratio (0.61 on Verified), t on sum (m - 1) df
    p_min       the floor depends on the batch size (small_batch.md, worst_case.md)

Every setting is run with and without the cross-fit and the floor, on the same draws:

    balanced          the plain estimate and the proven interval (runtime.py's balanced design)
    balanced + floor  the plain estimate, the interval with the scaled model floor
    cross-fit         the cross-fitted estimate, the proven interval
    recipe            the cross-fitted estimate, the interval with the scaled model floor

Batches are drawn as in small_batch.py: n of an agent's tasks with replacement, seed
[agent index, n, 0], and the balanced draws from seed [agent index, n, 1, 1], so the plain
"balanced" rows reproduce small_batch.csv exactly at its kappa. The target is the agent's rate on
all its tasks. kappa is tuned for each variant, floor and batch size on the other agents (the
earlier ones on the temporal split, at least 5 of them), minimizing the geometric mean of the
reported compute over a grid of kappas (baselines.py's grid from 0.16 to 2 at p_min 0.05, five values
shifted up with higher floors), on separate replicates that every kappa shares.

Testbeds: Verified leave-one-agent-out (cost_aware_inputs.pkl), Verified temporal
(cost_aware_temporal_inputs.pkl, 31 agents of which 25 have 5 earlier ones) and SWE-rebench
(cost_aware_rebench_inputs.pkl, 36 configurations).

Output: predictor/results/final_recipe_<testbed>.csv (one row per agent, size, floor and variant),
final_recipe_<testbed>_tuning.csv (every kappa), final_recipe_main.csv, final_recipe_paired.csv
and final_recipe_summary.csv.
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "coverage"))
sys.path.insert(0, str(HERE))
import baselines as bl
import small_batch as sb
import stopping
import worst_case as wc
from balanced import FLOOR, Z, equal_chance_uniforms, later_step_table
from cost_aware import training_agents

RESULTS = HERE / "results"
DATA = HERE.parent / "data" / "predictor"
TESTBEDS = {"verified": (DATA / "cost_aware_inputs.pkl", "loao"),
            "temporal": (DATA / "cost_aware_temporal_inputs.pkl", "temporal"),
            "rebench": (DATA / "cost_aware_rebench_inputs.pkl", "loao")}
SIZES = (50, 100, 200, 500)
P_MINS = (0.05, 0.1, 0.2)
GRID = np.geomspace(0.02, 2.0, 12)  # baselines.py's kappa grid
# 0.16-2, 0.25-1.3, 0.37-2. Until Dec 13 the 0.05 grid stopped at 0.87 (GRID[5:10]), and at 50 and
# 100 tasks every agent's tuned kappa with the model floor was that top value.
KAPPA_GRID = {0.05: GRID[5:12], 0.1: GRID[6:11], 0.2: GRID[7:12]}
REPLICATES = {50: 6000, 100: 6000, 200: 3000, 500: 2000}
TUNE_REPLICATES = {50: 1000, 100: 600, 200: 300, 500: 300}
MIN_TUNE_AGENTS = 5  # temporal split: as train_lgbm.py and baselines.py
VARIANTS = {"balanced": ("plain", False), "balanced + floor": ("plain", True),
            "cross-fit": ("cross-fit", False), "recipe": ("cross-fit", True)}
FAR = 0.25


# --- one agent, batch size, floor and kappa: every variant on the same draws ------------------


def recipe_draws(arrays, n: int, p_min: float, kappa: float, R: int, seeds, scale: float) -> dict:
    """R balanced batches of n tasks with the plain and the cross-fitted estimate. seeds =
    (batch seed, draw seed). Returns the estimates per estimator, the variance per variant,
    the degrees of freedom, tokens paid per task, the shift per replicate and run counts."""
    F, cost, r_rel, lengths = arrays
    N, T = cost.shape
    y = F[:, -1]
    paid_table = np.concatenate([np.zeros((N, 1)), np.cumsum(cost, axis=1)], axis=1)
    idx = np.random.default_rng(seeds[0]).integers(0, N, (R, n))
    rng = np.random.default_rng(seeds[1])
    real = np.arange(T)[None, :] < lengths[:, None]
    est = {k: np.empty((R, n)) for k in ("plain", "cross-fit")}
    var = {k: np.zeros(R) for k in VARIANTS}
    df, paid, shift = np.zeros(R), np.empty((R, n)), np.zeros(R)
    started_n, finished_n = np.zeros(R), np.zeros(R)
    post = wc.Variant(posthoc="shift")
    chunk = sb.chunk_size(n, F.shape[1])  # small_batch.balanced_draws' chunks: the same draws
    for s in range(0, R, chunk):
        rr = slice(s, min(R, s + chunk))
        tasks = idx[rr]
        g0 = F[tasks, 0]
        gc = np.clip(g0, wc.LO, wc.HI)
        wanted = kappa * np.sqrt(gc * (1 - gc) / r_rel[tasks, 0])
        p1 = np.clip(np.where(cost[tasks, 0] > 0, wanted, 1.0), p_min, 1.0)
        u, stratum, p_used = equal_chance_uniforms(p1, g0, wc.BLOCK, rng, p_min)
        started = u < p_used
        ri, ji = np.nonzero(started)
        ts = tasks[ri, ji]
        reach = wc.policy_reach(F[ts], cost[ts], r_rel[ts], kappa, p_min)
        used = np.minimum(reach, p_used[ri, ji][:, None])
        used[:, 0] = p_used[ri, ji]
        steps = (used > u[ri, ji][:, None]).sum(-1)
        spent = np.zeros(tasks.shape)
        spent[ri, ji] = paid_table[ts, steps]
        paid[rr] = spent
        done = np.zeros(tasks.shape)
        done[ri, ji] = np.where(steps >= T, 1 / used[:, -1], 0.0)
        started_n[rr], finished_n[rr] = started.sum(axis=1), (done > 0).sum(axis=1)
        g0_cf, G_cf, shift_run = wc.crossfit(F, real, y, tasks, ri, ji, done, stratum, post)
        shift[rr] = shift_run.mean(axis=1)
        at = np.arange(len(ts))
        for key, step0, G in (("plain", g0, F[ts]), ("cross-fit", g0_cf, G_cf)):
            e = step0.copy()
            e[ri, ji] = wc.estimates_at(G, used, steps)
            est[key][rr] = e
            omega = np.zeros(tasks.shape)
            omega[ri, ji] = later_step_table(G, used)[at, steps]
            for name, (estimator, floor) in VARIANTS.items():
                if estimator == key:
                    v, d = wc.strata_variance(e, step0, started, stratum, omega, p_used,
                                              scale if floor else 0.0)
                    var[name][rr] = v
            df[rr] = d
    return {"idx": idx, "est": est, "var": var, "df": df, "paid": paid, "shift": shift,
            "started": started_n, "finished": finished_n}


def score(meta: dict, y: np.ndarray, full: float, n: int, mean: np.ndarray, half: np.ndarray,
          paid: np.ndarray, idx: np.ndarray) -> dict:
    """Coverage of the agent's rate on all its tasks, compute, tokens, bias and far misses."""
    target, var_y = y.mean(), y.var()
    err = mean - target
    batch = y[idx].mean(axis=1)
    return {**meta, "true_rate": target, "n": n,
            "coverage": float((np.abs(err) <= half).mean()),
            "miss_below": float((mean + half < target).mean()),
            "miss_above": float((mean - half > target).mean()),
            "coverage_batch": float((np.abs(mean - batch) <= half).mean()),
            "width": float(2 * half.mean()),
            "relative_compute": float((half.mean() / Z) ** 2 * n * paid.mean() / (var_y * full)),
            "relative_compute_actual": float(mean.var() * n * paid.mean() / (var_y * full)),
            "cost_fraction": float(paid.mean() / full),
            "bias": float(err.mean()), "bias_se": float(mean.std(ddof=1) / np.sqrt(len(mean))),
            "far_025": float((np.abs(err) > FAR).mean())}


def recipe_job(job) -> list[dict]:
    """job = (meta, arrays, n, p_min, kappa, R, seeds): one row per variant."""
    meta, arrays, n, p_min, kappa, R, seeds = job
    F, cost = arrays[0], arrays[1]
    y, full = F[:, -1], cost.sum(axis=1).mean()
    d = recipe_draws(arrays, n, p_min, kappa, R, seeds, meta["model_scale"])
    q = student_t.ppf(0.975, np.maximum(d["df"], 1.0))
    rows = []
    for name, (estimator, _) in VARIANTS.items():
        mean = d["est"][estimator].mean(axis=1)
        theta = np.clip(mean, 0, 1)
        half = q * np.sqrt(theta * (1 - theta) / n + d["var"][name] / n**2)
        rows.append({**score({**meta, "variant": name, "p_min": p_min, "kappa": kappa}, y, full, n,
                             mean, half, d["paid"], d["idx"]),
                     "started": float(d["started"].mean()), "finished": float(d["finished"].mean()),
                     "shift": float(d["shift"].mean()) if estimator == "cross-fit" else 0.0})
    return rows


# --- the testbeds -------------------------------------------------------------------------------


def setting(testbed: str) -> tuple[dict, list[str], dict, str]:
    """The testbed's arrays, its scored agents, each agent's meta (model-floor scale from the
    agents it may be tuned on) and its split."""
    path, split = TESTBEDS[testbed]
    arrays = wc.load(path)
    agents = sorted(arrays)
    ratios = {a: wc.model_scale_ratio(arrays[a][0]) for a in agents}
    meta, scored = {}, []
    for i, a in enumerate(agents):
        pool = training_agents(a, agents, split)
        if len(pool) >= (MIN_TUNE_AGENTS if split == "temporal" else 1):
            scored.append(a)
        # an unscored early agent only tunes later ones: its scale may use its own outcomes
        scale = np.median([ratios[b] for b in pool]) if pool else ratios[a]
        meta[a] = {"testbed": testbed, "agent": a, "index": i, "model_scale": float(scale)}
    return arrays, scored, meta, split


def tuning_jobs(testbed: str, arrays: dict, meta: dict, sizes, p_mins) -> list[tuple]:
    """Every agent (scored or not: earlier agents tune later ones), size, floor and kappa, on
    tuning replicates that every kappa shares (seeds [index, n, 2] and [index, n, 3])."""
    jobs = []
    for a, m in meta.items():
        for n in sizes:
            for p_min in p_mins:
                for kappa in KAPPA_GRID[p_min]:
                    jobs.append((m, arrays[a], n, p_min, float(kappa), TUNE_REPLICATES[n],
                                 ([m["index"], n, 2], [m["index"], n, 3])))
    return jobs


def chosen_kappas(tuning: pd.DataFrame, agents: list[str], scored: list[str], split: str) -> dict:
    """{(agent, n, p_min, variant): kappa}: the lowest geometric-mean reported compute over the
    agents each scored agent may be tuned on."""
    log = tuning.assign(log=np.log(tuning["relative_compute"]))
    out = {}
    for a in scored:
        pool = training_agents(a, agents, split)
        means = log[log["agent"].isin(pool)].groupby(["n", "p_min", "variant", "kappa"])["log"].mean()
        for (n, p_min, variant), s in means.groupby(level=[0, 1, 2]):
            out[(a, n, p_min, variant)] = float(s.idxmin()[3])
    return out


def run_pool(fn, jobs: list, workers: int, label: str) -> list[dict]:
    """jobs whose third and sixth items are the size and the replicates, the slow ones first."""
    print(f"{label}: {len(jobs)} jobs, {workers} workers", flush=True)
    rows = []
    jobs = sorted(jobs, key=lambda j: -j[2] * j[5])
    with Pool(workers) as pool:
        for k, part in enumerate(pool.imap_unordered(fn, jobs), 1):
            rows += part
            if k % max(1, len(jobs) // 20) == 0:
                print(f"  {k}/{len(jobs)}", flush=True)
    return rows


def sweep(testbed: str, workers: int, sizes=SIZES, p_mins=P_MINS, reuse: bool = False) -> None:
    """Tune kappa, then the final replicates at each variant's own kappa."""
    arrays, scored, meta, split = setting(testbed)
    agents = sorted(arrays)
    tune_path = RESULTS / f"final_recipe_{testbed}_tuning.csv"
    if reuse:
        tuning = pd.read_csv(tune_path)
    else:
        tuning = pd.DataFrame(run_pool(recipe_job, tuning_jobs(testbed, arrays, meta, sizes, p_mins),
                                       workers, f"{testbed} tuning"))
        tuning.to_csv(tune_path, index=False)
    kappas = chosen_kappas(tuning, agents, scored, split)
    wanted = sorted({(a, n, p, k) for (a, n, p, _), k in kappas.items()})
    jobs = [(meta[a], arrays[a], n, p, k, REPLICATES[n], ([meta[a]["index"], n, 0],
                                                          [meta[a]["index"], n, 1, 1]))
            for a, n, p, k in wanted]
    res = pd.DataFrame(run_pool(recipe_job, jobs, workers, f"{testbed} final"))
    keep = [kappas.get((r.agent, r.n, r.p_min, r.variant)) == r.kappa for r in res.itertuples()]
    res = res[keep].sort_values(["n", "p_min", "variant", "agent"], kind="stable")
    res.to_csv(RESULTS / f"final_recipe_{testbed}.csv", index=False)
    print(f"wrote {RESULTS / f'final_recipe_{testbed}.csv'}")


# --- tables -------------------------------------------------------------------------------------


def geo(s) -> float:
    return float(np.exp(np.mean(np.log(np.asarray(s, dtype=float)))))


def summarize(res: pd.DataFrame, keys=("testbed", "n", "p_min", "variant")) -> pd.DataFrame:
    """Over agents: coverage (mean, worst, agents below 94%), compute (reported and actual,
    geometric means, and the worst agent), tokens, bias and estimates more than 0.25 off."""
    res = res.assign(bias_z=(res["bias"] / res["bias_se"]).abs())
    return res.groupby(list(keys), sort=False).agg(
        agents=("agent", "nunique"), kappa=("kappa", "median"),
        coverage=("coverage", "mean"), worst_coverage=("coverage", "min"),
        below_94=("coverage", lambda c: int((c < 0.94).sum())),
        miss_below=("miss_below", "mean"), miss_above=("miss_above", "mean"),
        reported=("relative_compute", geo), actual=("relative_compute_actual", geo),
        worst_reported=("relative_compute", "max"), worst_actual=("relative_compute_actual", "max"),
        over_full=("relative_compute_actual", lambda s: int((s > 1).sum())),
        tokens=("cost_fraction", "mean"), max_abs_bias=("bias", lambda b: float(b.abs().max())),
        max_bias_z=("bias_z", "max"), far_025=("far_025", "mean"),
        worst_far_025=("far_025", "max"), width=("width", "mean")).reset_index()


# --- the paper's main table: the recipe, the step-0 methods and the old default, same batches ----


STEP0 = ("old default", "stratified active PPI", "PPI++", "stratified PPI++")
STEP0_GRID = {"stratified active PPI": GRID[4:10],  # kappa 0.11 to 0.87
              "PPI++": np.array([0.05, 0.07, 0.1, 0.15, 0.2, 0.3]),  # share of runs finished
              "stratified PPI++": np.array([0.05, 0.07, 0.1, 0.15, 0.2, 0.3])}
MAIN_SIZES = (100, 500)
CROSSFIT_FROM = 200  # the final rule: the cross-fitted shift only from 200 tasks per batch
OLD_DEFAULT = "standard design, floor 0.05, the runtime's kappa, normal interval"


def step0_job(job) -> list[dict]:
    """job = (meta, arrays, n, method, parameter, R, seeds): one row. The batches (seeds[0]) are the
    recipe's, so every method sees the same tasks.

    old default            runtime.py's standard design: independent draws, floor 0.05, the
                           learned-remaining-cost policy with kappa (cost_aware.py's tuning),
                           mean +/- 1.96 sd / sqrt(n)
    stratified active PPI  baselines.py's: P_1 = kappa sqrt(f0 (1 - f0) / r0), floor 0.05, in
                           equal-chance strata of 50; a started run finishes; proven interval
    PPI++, stratified PPI++  baselines.power_tuned (coverage/literature_baselines.py), share q"""
    meta, arrays, n, method, param, R, seeds = job
    F, cost, r_rel = arrays[0], arrays[1], arrays[2]
    N = len(F)
    y, full_run = F[:, -1], cost.sum(axis=1)
    idx = np.random.default_rng(seeds[0]).integers(0, N, (R, n))
    rng = np.random.default_rng(seeds[1])
    if method in ("PPI++", "stratified PPI++"):
        mean, v, paid = bl.power_tuned(F, cost, method, float(param), idx, rng)
        half = Z * np.sqrt(np.maximum(v, 0.0))
    elif method == "old default":
        reach = sb.reach_probs(F, cost, r_rel, param, FLOOR)
        paid_table = np.concatenate([np.zeros((N, 1)), np.cumsum(cost, axis=1)], axis=1)
        est, paid, _ = sb.standard_draws(F, reach, idx, paid_table, rng, [None])
        mean = est[None].mean(axis=1)
        half = Z * est[None].std(axis=1, ddof=1) / np.sqrt(n)
    elif method == "stratified active PPI":
        f0 = np.clip(F[idx, 0], wc.LO, wc.HI)
        p1 = np.clip(param * np.sqrt(f0 * (1 - f0) / r_rel[idx, 0]), FLOOR, 1.0)
        u, stratum, p_used = equal_chance_uniforms(p1, F[idx, 0], wc.BLOCK, rng, FLOOR)
        started = u < p_used
        e = np.where(started, F[idx, 0] + (y[idx] - F[idx, 0]) / p_used, F[idx, 0])
        paid = np.where(started, full_run[idx], 0.0)
        v, df = wc.strata_variance(e, F[idx, 0], started, stratum, np.zeros_like(e), p_used)
        mean = e.mean(axis=1)
        theta = np.clip(mean, 0, 1)
        half = student_t.ppf(0.975, np.maximum(df, 1.0)) * np.sqrt(theta * (1 - theta) / n + v / n**2)
    else:
        raise ValueError(method)
    row = score({**meta, "variant": method, "p_min": FLOOR, "kappa": float(param)}, y,
                float(full_run.mean()), n, mean, half, paid, idx)
    return [row]


def old_default_kappas(arrays: dict, scored: list[str], split: str) -> dict[str, float]:
    """cost_aware.py's tuning at floor 0.05 (small_batch.tune_kappas): for each scored agent, the
    kappa with the lowest geometric mean of the exact standard-design compute over the agents it
    may be tuned on."""
    agents = sorted(arrays)
    logs = {b: np.array([np.log(sb.exact_compute(F, cost, sb.reach_probs(F, cost, r, k, FLOOR)))
                         for k in sb.KAPPAS]) for b, (F, cost, r, _) in arrays.items()}
    return {a: float(sb.KAPPAS[int(np.argmin(np.mean([logs[b] for b in
                                                     training_agents(a, agents, split)], axis=0)))])
            for a in scored}


def main_table(testbed: str, workers: int, sizes=MAIN_SIZES) -> None:
    """Tune each step-0 method on the other agents (the earlier ones on the temporal split) at
    each size, on the recipe's tuning batches; then score it on the recipe's final batches."""
    arrays, scored, meta, split = setting(testbed)
    agents = sorted(arrays)
    code = {m: i for i, m in enumerate(STEP0)}
    tune = [(meta[a], arrays[a], n, m, float(p), TUNE_REPLICATES[n],
             ([meta[a]["index"], n, 2], [meta[a]["index"], n, 30 + code[m]]))
            for a in agents for n in sizes for m in STEP0_GRID for p in STEP0_GRID[m]]
    tuning = pd.DataFrame(run_pool(step0_job, tune, workers, f"{testbed} step-0 tuning"))
    tuning.to_csv(RESULTS / f"final_recipe_main_{testbed}_tuning.csv", index=False)
    log = tuning.assign(log=np.log(tuning["relative_compute"]))
    old_kappa = old_default_kappas(arrays, scored, split)
    jobs = []
    for a in scored:
        pool = training_agents(a, agents, split)
        means = log[log["agent"].isin(pool)].groupby(["n", "variant", "kappa"])["log"].mean()
        i = meta[a]["index"]
        for n in sizes:
            for m in STEP0_GRID:
                p = float(means.loc[(n, m)].idxmin())
                jobs.append((meta[a], arrays[a], n, m, p, REPLICATES[n],
                             ([i, n, 0], [i, n, 40 + code[m]])))
            jobs.append((meta[a], arrays[a], n, "old default", old_kappa[a], REPLICATES[n],
                         ([i, n, 0], [i, n, 40 + code["old default"]])))
    res = pd.DataFrame(run_pool(step0_job, jobs, workers, f"{testbed} step-0 final"))
    res.to_csv(RESULTS / f"final_recipe_main_{testbed}.csv", index=False)
    print(f"wrote {RESULTS / f'final_recipe_main_{testbed}.csv'}")


# --- A/B differences with the recipe in both arms: a spot check with paired_ab.py's worlds ----


STARTED_BINS = [0, 10, 20, 30, 40, 50, 60, 80, 100, 150, 1000]  # paired_ab.py's


def arm_for(arm, kappa: float, p_min: float):
    """paired_ab.Arm.build with the floor p_min: the learned-remaining-cost policy, P_1 from the
    step-0 prediction alone (so arms that share f0 and r0 share P_1), running minimum."""
    import paired_ab as pab

    F, cost, r_rel = arm.F, arm.cost, arm.r_rel
    reach = wc.policy_reach(F, cost, r_rel, kappa, p_min)
    f0 = np.clip(F[:, 0], wc.LO, wc.HI)
    reach[:, 0] = np.clip(kappa * np.sqrt(f0 * (1 - f0) / r_rel[:, 0]), p_min, 1.0)
    reach = np.minimum.accumulate(reach, axis=1)
    return pab.Arm(F, cost, reach, stopping.estimate_table(F, reach), arm.paid, r_rel)


def real_steps(arm) -> np.ndarray:
    """The steps a run really took: up to its last step with tokens (padding costs nothing)."""
    T = arm.cost.shape[1]
    last = np.where(arm.cost > 0, np.arange(T)[None, :], -1).max(axis=1)
    return np.arange(T)[None, :] <= last[:, None]


def crossfit_shared(arms, reals, tasks, ri, ji, dones, stratum):
    """One cross-fitted shift for both arms: each stratum's shift is fitted on both arms' finished
    runs in the other strata (the arms share f0), so a task that did not start still contributes
    exactly 0 to the difference. Returns the shared calibrated step-0 predictions and each arm's
    calibrated trajectories of the started runs."""
    fold = stratum % wc.CROSSFIT_FOLDS
    f0 = arms[0].F[tasks, 0]
    shift = np.zeros(tasks.shape)
    for phi in np.unique(fold):
        w = np.concatenate([np.where(fold != phi, d, 0.0) for d in dones], axis=1)
        y = np.concatenate([arm.y[tasks] for arm in arms], axis=1)
        a_phi, _ = wc.fit_calibration(np.concatenate([f0, f0], axis=1), y, w,
                                      wc.Variant(calib="shift"))
        shift = np.where(fold == phi, a_phi[:, None], shift)
    ones = np.ones(tasks.shape)
    g0 = wc.move(f0, "shift", shift, ones)
    Gs = [wc.calibrated(arm.F[tasks[ri, ji]], real[tasks[ri, ji]], "shift", shift[ri, ji],
                        ones[ri, ji]) for arm, real in zip(arms, reals)]
    return g0, Gs


def paired_recipe(world, idx: np.ndarray, seed: int, p_min: float, kappa: float,
                  block: int = 50) -> dict:
    """Both arms under the recipe with shared balanced draws: the arms share f0 and r0, hence P_1,
    the strata and the uniforms. Each arm's estimate is cross-fitted on its own finished runs in the
    other strata (worst_case.crossfit), so a task that did not start contributes g0_B - g0_A, the
    difference of the two arms' calibrated step-0 predictions, instead of exactly 0. Returns the
    per-task differences (plain and cross-fitted), tokens, P_1 and the started runs."""
    A, B = arm_for(world.a, kappa, p_min), arm_for(world.b, kappa, p_min)
    R, n = idx.shape
    T = A.cost.shape[1]
    rng = np.random.default_rng([seed, 12])
    post = wc.Variant(posthoc="shift")
    real = {"a": real_steps(A), "b": real_steps(B)}
    keys = ("plain_a", "plain_b", "cf_a", "cf_b", "sh_a", "sh_b", "paid_a", "paid_b")
    out = {k: np.zeros((R, n)) for k in keys}
    started_all, p_all = np.zeros((R, n), dtype=bool), np.zeros((R, n))
    for s in range(0, R, 25):
        ii = idx[s:s + 25]
        rows = slice(s, s + len(ii))
        u, stratum, p_common = equal_chance_uniforms(A.reach[ii, 0], A.F[ii, 0], block, rng, p_min)
        started = u < p_common
        started_all[rows], p_all[rows] = started, p_common
        ri, ji = np.nonzero(started)
        ts = ii[ri, ji]
        kept = {}
        for arm, key in ((A, "a"), (B, "b")):
            used = np.minimum(arm.reach[ts], p_common[ri, ji][:, None])
            used[:, 0] = p_common[ri, ji]
            steps = (used > u[ri, ji][:, None]).sum(-1)
            paid = np.zeros(ii.shape)
            paid[ri, ji] = arm.paid[ts, steps]
            done = np.zeros(ii.shape)
            done[ri, ji] = np.where(steps >= T, 1 / used[:, -1], 0.0)
            plain = arm.F[ii, 0].copy()
            plain[ri, ji] = wc.estimates_at(arm.F[ts], used, steps)
            g0, G, _ = wc.crossfit(arm.F, real[key], arm.y, ii, ri, ji, done, stratum, post)
            cf = g0.copy()
            cf[ri, ji] = wc.estimates_at(G, used, steps)
            out[f"plain_{key}"][rows], out[f"cf_{key}"][rows], out[f"paid_{key}"][rows] = plain, cf, paid
            kept[key] = (used, steps, done)
        g0, Gs = crossfit_shared((A, B), (real["a"], real["b"]), ii, ri, ji,
                                 (kept["a"][2], kept["b"][2]), stratum)
        for key, G in zip("ab", Gs):
            e = g0.copy()
            e[ri, ji] = wc.estimates_at(G, kept[key][0], kept[key][1])
            out[f"sh_{key}"][rows] = e
    full = (A.full + B.full)[idx].sum(axis=1)
    return {"plain": out["plain_b"] - out["plain_a"], "cross-fit": out["cf_b"] - out["cf_a"],
            "shared shift": out["sh_b"] - out["sh_a"],
            "tokens": (out["paid_a"] + out["paid_b"]).sum(axis=1) / full, "p1": p_all,
            "started": started_all}


def paired_job(job) -> list[dict]:
    """job = (world, n, R, seed, p_min, kappa): paired_ab.py's balanced design with shared draws as
    it was (floor 0.05, the runtime's kappa, the plain estimate), and the recipe in both arms
    (plain and cross-fitted), on the same batches (paired_ab.simulate's: seed [seed, 0]). Rows per
    design and interval with paired_ab.score's metrics, and rows per bin of tasks started in both
    arms for the normal and pseudo-pair intervals (paired_ab.started's analysis)."""
    import paired_ab as pab

    world, n, R, seed, p_min, kappa = job
    rng = np.random.default_rng([seed, 0])
    idx = rng.choice(len(world.w), size=(R, n), p=world.w)
    d = world.d[idx]
    batch_truth = d.mean(axis=1)
    boot_rng = np.random.default_rng([seed, 5])
    ref = pab.per_task_intervals(d, 1.0, boot_rng, binary=True, boot=False)["Bonett-Price"]
    reference = np.where(ref[1] > 0, 1, np.where(ref[2] < 0, -1, 0))
    info = {**world.describe(), "n": n, "replicates": R, "p_min": p_min, "kappa": kappa}
    rows, bins = [], []
    before = pab.balanced_shared(world, idx, seed, 50)
    rec = paired_recipe(world, idx, seed, p_min, kappa)
    c2 = 1 / rec["p1"].mean(axis=1) ** 2
    designs = {"balanced, shared (before)": (before.values, before.tokens, before.c2,
                                             before.started),
               "recipe floor, plain": (rec["plain"], rec["tokens"], c2, rec["started"]),
               "recipe, shift per arm": (rec["cross-fit"], rec["tokens"], c2, rec["started"]),
               "recipe, shared shift": (rec["shared shift"], rec["tokens"], c2, rec["started"])}
    for name, (values, tokens, cc, started) in designs.items():
        ivs = pab.per_task_intervals(values, cc, boot_rng, boot=False)
        if name.startswith("balanced") and before.variance is not None:
            se = np.sqrt(np.maximum(before.variance, 0.0))
            q = student_t.ppf(0.975, before.df)
            m = values.mean(axis=1)
            ivs["design-based"] = (m, m - q * se, m + q * se)
        both = started.sum(axis=1)
        for interval in ("normal", "pseudo-pair", "design-based"):
            if interval not in ivs:
                continue
            est, lo, hi = ivs[interval]
            rows.append({**info, "design": name, "interval": interval,
                         "started_both": float(both.mean()),
                         **pab.score(world, n, est, lo, hi, tokens, batch_truth, reference)})
            if name.startswith("recipe,") and interval in ("normal", "pseudo-pair"):
                covers = (lo <= world.delta) & (world.delta <= hi)
                excl = (lo > 0) | (hi < 0)
                b = pd.cut(both, STARTED_BINS, right=False)
                g = pd.DataFrame({"bin": b, "covers": covers, "excludes_0": excl}).groupby(
                    "bin", observed=True).agg(tests=("covers", "size"), covers=("covers", "sum"),
                                              excludes_0=("excludes_0", "sum")).reset_index()
                bins += [{**info, "design": name, "interval": interval, "bin": str(r.bin),
                          "tests": int(r.tests), "covers": int(r.covers),
                          "excludes_0": int(r.excludes_0)} for r in g.itertuples()]
    return rows + [{**b, "kind": "bins"} for b in bins]


# --- running it ---------------------------------------------------------------------------------


def parse_rule(text: str) -> dict[int, float]:
    """'50:0.2,100:0.1,500:0.05' -> {50: 0.2, 100: 0.1, 500: 0.05}: p_min by batch size."""
    return {int(k): float(v) for k, v in (p.split(":") for p in text.split(","))}


def p_min_for(rule: dict[int, float], n: int) -> float:
    """The rule's floor for n tasks: that of the largest listed size not above n (else the smallest)."""
    below = [s for s in rule if s <= n]
    return rule[max(below)] if below else rule[min(rule)]


def rule_kappa(n: int, p_min: float, testbed: str = "verified") -> float:
    """The recipe's kappa for a floor and size: the median over agents of the tuned kappa, at the
    nearest size of the sweep, of the variant the recipe uses at n tasks (`recipe` from
    CROSSFIT_FROM tasks, `balanced + floor` below, as in main_rows)."""
    res = pd.read_csv(RESULTS / f"final_recipe_{testbed}.csv")
    variant = "recipe" if n >= CROSSFIT_FROM else "balanced + floor"
    r = res[(res["variant"] == variant) & np.isclose(res["p_min"], p_min)]
    nearest = min(r["n"].unique(), key=lambda s: abs(np.log(s / n)))
    return float(r[r["n"] == nearest]["kappa"].median())


def paired(workers: int, rule: dict[int, float], sizes=(100, 500),
           threshold_sizes=(100, 200, 300, 400, 500), per_bin: int = 8) -> None:
    """paired_ab.py's worlds (Qwen tool A/B and 72 Verified pairs), the same batches as its main
    runs (seeds 100 i + j; 2,000 and 500 replicates), and for the warning threshold 300 tests per
    world at five sizes (seeds 7000 + 10 i + j, as paired_ab.py started)."""
    import paired_ab as pab

    settings = pab.runtime_settings()
    worlds = {"qwen": pab.qwen_worlds(settings["kappa"]),
              "verified": pab.verified_worlds(settings["kappa"], per_bin)}
    reps = {"qwen": 2000, "verified": 500}
    jobs = []
    for dataset, ws in worlds.items():
        for i, w in enumerate(ws):
            for j, n in enumerate(sizes):
                p = p_min_for(rule, n)
                jobs.append((w, n, reps[dataset], 100 * i + j, p, rule_kappa(n, p)))
            for j, n in enumerate(threshold_sizes):
                p = p_min_for(rule, n)
                jobs.append((w, n, 300, 7000 + 10 * i + j, p, rule_kappa(n, p)))
    jobs.sort(key=lambda j: -j[1] * j[2])
    print(f"paired: {len(jobs)} jobs, {workers} workers", flush=True)
    rows = []
    with Pool(workers) as pool:
        for k, part in enumerate(pool.imap_unordered(paired_job, jobs), 1):
            rows += part
            if k % 50 == 0:
                print(f"  {k}/{len(jobs)}", flush=True)
    res = pd.DataFrame(rows)
    main_rows = res[(res["kind"] != "bins") & (res["replicates"] != 300)]
    # keep "kind" (natural, symmetrized or tilted): paired_ab.summarize groups the worlds by it
    main_rows.drop(columns=["bin", "tests", "covers"], errors="ignore").to_csv(
        RESULTS / "final_recipe_paired.csv", index=False, float_format="%.6g")
    bins = res[(res["kind"] == "bins") & (res["replicates"] == 300)]
    bins[["dataset", "pair", "kind", "delta", "n", "p_min", "design", "interval", "bin", "tests",
          "covers", "excludes_0"]].to_csv(RESULTS / "final_recipe_paired_bins.csv", index=False)
    print(f"wrote {RESULTS / 'final_recipe_paired.csv'} and final_recipe_paired_bins.csv")


def paired_tables() -> None:
    """The spot check's tables: per world group, and coverage by tasks started in both arms."""
    import paired_ab as pab

    res = pd.read_csv(RESULTS / "final_recipe_paired.csv")
    res = res.assign(zero_share=np.nan, compute_baseline_alone=np.nan)
    s = pab.summarize(res)
    s.to_csv(RESULTS / "final_recipe_paired_summary.csv", index=False, float_format="%.6g")
    keep = s["interval"].isin(["normal", "pseudo-pair", "design-based"])
    cols = ["dataset", "group", "n", "design", "interval", "coverage", "worst_coverage",
            "excludes_0", "right_sign", "tokens", "compute_actual", "compute_reported"]
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        print(s[keep][cols].round(3).to_string(index=False))
    b = pd.read_csv(RESULTS / "final_recipe_paired_bins.csv")
    b = b.assign(differ=b["delta"].abs() > 0.015, null=b["delta"].abs() < 1e-9)
    out = []
    for (dataset, design, interval, bin_), g in b.groupby(["dataset", "design", "interval", "bin"],
                                                         sort=False):
        d, z = g[g["differ"]], g[g["null"]]
        out.append({"dataset": dataset, "design": design, "interval": interval, "bin": bin_,
                    "tests_differ": int(d["tests"].sum()),
                    "coverage": d["covers"].sum() / max(d["tests"].sum(), 1),
                    "tests_null": int(z["tests"].sum()),
                    "false_positive": z["excludes_0"].sum() / max(z["tests"].sum(), 1)})
    out = pd.DataFrame(out)
    out["lo"] = out["bin"].str.extract(r"\[(\d+)").astype(int)
    out = out.sort_values(["dataset", "design", "interval", "lo"]).drop(columns="lo")
    out.to_csv(RESULTS / "final_recipe_paired_started.csv", index=False, float_format="%.6g")
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        print(out.round(3).to_string(index=False))


def main_rows(testbed: str, rule: dict[int, float]) -> pd.DataFrame:
    """The main table's rows on one testbed: the recipe at the rule's floor (with the cross-fitted
    shift from CROSSFIT_FROM tasks, `balanced + floor` below), runtime.py's balanced design as the
    paper has it (floor 0.05, plain estimate), and the step-0 methods and the old default, all on
    the same batches."""
    sweep_res = pd.read_csv(RESULTS / f"final_recipe_{testbed}.csv")
    step0 = pd.read_csv(RESULTS / f"final_recipe_main_{testbed}.csv")
    parts = []
    for n in sorted(step0["n"].unique()):
        p = p_min_for(rule, n)
        variant = "recipe" if n >= CROSSFIT_FROM else "balanced + floor"
        rec = sweep_res[(sweep_res["n"] == n) & (sweep_res["variant"] == variant)
                        & np.isclose(sweep_res["p_min"], p)]
        bal = sweep_res[(sweep_res["n"] == n) & (sweep_res["variant"] == "balanced")
                        & np.isclose(sweep_res["p_min"], FLOOR)]
        parts += [rec.assign(method=f"final recipe (p_min {p:g})"),
                  bal.assign(method="balanced, p_min 0.05 (the paper's design)"),
                  step0[step0["n"] == n].assign(method=step0["variant"])]
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("what", choices=["sweep", "main", "paired", "summary"])
    parser.add_argument("--testbed", nargs="+", default=["verified"], choices=sorted(TESTBEDS))
    parser.add_argument("--sizes", default=",".join(map(str, SIZES)))
    parser.add_argument("--p-mins", default=",".join(map(str, P_MINS)))
    parser.add_argument("--replicates", help="final replicates per size, e.g. 50:4000,100:4000")
    parser.add_argument("--rule", default="50:0.05",
                        help="p_min by batch size for the main table and the paired check, e.g. "
                             "50:0.2,100:0.1,500:0.05 (default: the final rule, 0.05 at every size)")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--reuse-tuning", action="store_true")
    args = parser.parse_args()
    for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
        os.environ[v] = "1"  # one core per worker
    if args.replicates:
        REPLICATES.update(parse_rule(args.replicates))
    rule = parse_rule(args.rule)
    if args.what == "sweep":
        for testbed in args.testbed:
            sweep(testbed, args.workers, [int(s) for s in args.sizes.split(",")],
                  [float(p) for p in args.p_mins.split(",")], args.reuse_tuning)
        return
    if args.what == "main":
        for testbed in args.testbed:
            main_table(testbed, args.workers)
        return
    if args.what == "paired":
        paired(args.workers, rule)
        paired_tables()
        return
    parts = [pd.read_csv(RESULTS / f"final_recipe_{t}.csv") for t in TESTBEDS
             if (RESULTS / f"final_recipe_{t}.csv").exists()]
    s = summarize(pd.concat(parts, ignore_index=True))
    s.to_csv(RESULTS / "final_recipe_summary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        print(s.round(4).to_string(index=False))
    tables = [main_rows(t, rule) for t in TESTBEDS if (RESULTS / f"final_recipe_main_{t}.csv").exists()]
    if tables:
        m = summarize(pd.concat(tables, ignore_index=True), keys=("testbed", "n", "method"))
        m.to_csv(RESULTS / "final_recipe_main_summary.csv", index=False)
        with pd.option_context("display.width", 250, "display.max_rows", 500):
            print(m.round(4).to_string(index=False))
    if (RESULTS / "final_recipe_paired.csv").exists():
        paired_tables()


if __name__ == "__main__":
    main()
