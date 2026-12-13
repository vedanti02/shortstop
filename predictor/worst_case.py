"""A worst-case guarantee for stopping inside a run: calibrate the predictor to the agent, unbiased.

    python -I predictor/worst_case.py                          # Verified, every variant (2 workers)
    python -I predictor/worst_case.py --testbed rebench        # SWE-rebench stress test
    python -I predictor/worst_case.py --methods "phased, shift"  # some variants; others are kept
    python -I predictor/worst_case.py --diagnose               # exact per-agent numbers
    python -I predictor/worst_case.py --mechanism              # why calibration costs coverage

The problem (baselines.py): the stratified in-run design needs 45.3% of full-run compute on the 37
held-out Verified agents, but 1.40x for its worst agent (qwen2.5-coder-32b, 9% resolved), and the
unstratified design 3.09x. The predictor guesses about 0.6 for every agent, so a weak agent's
errors are large, and its uncertainty f (1 - f) points the reach probabilities at the wrong runs.
PPI++ never costs much more than full runs because its fitted weight shrinks such a predictor.

Every variant keeps each run's estimate exactly unbiased: whatever is learned about the agent is
fixed independently of the run's own lottery (coverage/THEORY.md, Lemma 1 and Theorem 2b).

    in-run, stratified           the baseline: baselines.py's "in-run, stratified" (equal-chance
                                 strata of 50, the learned-remaining-cost policy, floor 0.05,
                                 balanced.proven_variance), reproduced draw for draw
    in-run, stratified, floor x  the same with a higher reach floor: a simple baseline
    in-run                       independent draws (baselines.py's "in-run"), for reference
    sequential, shift            online_calibration.py's method (C2) with the cost-aware policy:
                                 independent draws, the shift refitted after every 10 tasks
    phased, <calibration>        tasks in random order, in phases of 50, 50, 100 and the rest; each
                                 phase is its own balanced batch whose predictor is calibrated on
                                 the runs finished in the earlier phases (the first phase uses the
                                 predictor as trained). The stopping decisions use the calibration.
    in-run, stratified,          the baseline batch, unchanged; afterwards each stratum's runs are
      cross-fitted <calibration> re-scored with the predictor calibrated on the other strata's
                                 finished runs (10 folds: one stratum each for 500 tasks). Only
                                 the estimate changes, not the stopping decisions.
    in-run, cross-fitted shift   the same for independent draws, folds by position in the order
    oracle shift, stratified     the baseline with the shift fitted on the agent's own outcomes on
                                 all its tasks: a bound, not a method

Calibrations, all fitted on finished runs, each weighted by one over its chance of finishing (the
runs that finish are not a random sample), with a mild prior:

    shift        g = expit(logit f + a): the agent's Rasch ability, as in online_calibration.py
                 (prior a ~ N(0, 2^2))
    shift+slope  g = expit(c + a + b (logit f - c)), b in [0, 1], c = logit 0.6: power tuning in
                 logit form. b < 1 shrinks a predictor that cannot tell this agent's tasks apart;
                 b = 0 makes it a constant, and the policy then decides only from the remaining
                 cost (priors a ~ N(0, 2^2), b ~ N(1, 0.25^2); turning around c, the predictor's
                 usual guess, keeps the shift's prior from pulling the slope down)
    scale        g = lambda f, lambda in [0, 1]: PPI++'s power-tuning weight on the predictions,
                 fitted by weighted least squares through the origin (prior lambda ~ N(1, 1))

The reach probabilities follow the predictions the decisions use: kappa sqrt(g (1 - g) / r),
running minimum, floor. Options: a safe first phase (stratified subsampling: constant prediction,
every run of a stratum starts with chance 0.1 and runs to the end), which cannot cost much more
than full runs whatever the agent.

Intervals, each reported as its own method:
    proven       balanced.proven_variance, summed over phases (below)
    naive        mean +/- 1.96 sd / sqrt(n), for independent draws (Theorems 2a and 2b)
    design       theta (1 - theta) / n plus each run's unbiased stopping variance
                 (run_variance_table)
    + model floor    each stratum's variance estimate is at least c sum (1 / P_1 - 1) g0 (1 - g0),
                     the step-0 variance the calibrated predictions imply; it does not wait for a
                     rare surprise to be observed. c = 1, or ("scaled") the median over the other
                     agents of how cautious the calibrated predictor is where it is sure
                     (model_scale_ratio; 0.61 on Verified). Only widens the interval.

Why phases, not a shift refitted before every task inside one balanced batch: THEORY_BALANCED.md
requires each run's reach probabilities to depend only on its own history and on information fixed
before the batch. Within a phase that holds, so Proposition B3 applies to each phase given the
earlier ones. The phases' errors are martingale differences, so the score is exactly unbiased, and
the variance of the mean is Var(Y) / n plus the sum of the phases' conditional design variances,
each estimated conservatively by the proven formula:

    V = theta (1 - theta) / n + (1 / n^2) sum over phases and their strata of V_g,
    t with sum (m_g - 1) degrees of freedom.

The cross-fitted estimate is exactly unbiased because each stratum's calibration depends only on
the other strata's lotteries; its interval ignores the second-order dependence between strata
through the shared shift, so its coverage is asymptotic, like PPI++'s.

Protocol, as in baselines.py: data/predictor/cost_aware_inputs.pkl (held-out gold LightGBM
predictions and learned remaining cost); each replicate resamples the agent's tasks with
replacement, in random order; kappa is tuned per variant and interval on the other agents (leave
one agent out) on separate replicates (seeds [agent, kappa index, 0], 300 replicates, kappa 0.16 to
0.87); the final run uses seed [agent, 1] with 1,000 replicates, the same resampled tasks for every
variant and as baselines.py. Compute is (half-width / 1.96)^2 n paid / (var y full cost) for the
reported interval, and mean.var() n paid / (var y full cost) for the actual spread.

Output: predictor/results/worst_case[_rebench].csv (one row per agent and method),
worst_case[_rebench]_tuning.csv (every kappa), worst_case[_rebench]_summary.csv,
worst_case[_rebench]_diagnosis.csv (--diagnose) and worst_case_mechanism.csv (--mechanism).
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
from scipy.special import expit, logit
from scipy.stats import t as student_t

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "coverage"))
sys.path.insert(0, str(HERE))
import stopping
from balanced import FLOOR, Z, equal_chance_uniforms, later_step_table
from experiments import pad_runs

RESULTS = HERE / "results"
DATA = HERE.parent / "data" / "predictor"
INPUTS = {"verified": DATA / "cost_aware_inputs.pkl",
          "rebench": DATA / "cost_aware_rebench_inputs.pkl"}
LO, HI = 1e-4, 1 - 1e-4  # predictions are kept inside [LO, HI], as in runtime.py
KAPPAS = np.geomspace(0.02, 2.0, 12)  # baselines.py's grid and seeds; tuning uses a part of it
TUNE_FROM, TUNE_TO = 5, 10  # kappa 0.16 to 0.87, around every optimum seen (baselines.py: 0.37)
BLOCK = 50
NEWTON_STEPS = 8
LINE_CENTER = float(logit(0.6))  # the predictor's typical step-0 guess, whatever the agent


@dataclass(frozen=True)
class Variant:
    """One design. phases: sizes of all phases but the last (which takes the rest); () = one
    phase. calib: none | shift | line | scale | oracle, the predictor the stopping decisions use.
    first: raw | safe (the first phase's design). decide: in-run (stop inside a run) or one-shot
    (decide before step 1 and finish every started run: active PPI). posthoc: "" | shift | line, a
    calibration of the estimate's predictor only, cross-fitted after a one-phase batch.
    intervals: the interval estimators reported, each its own method."""
    design: str = "balanced"
    phases: tuple = ()
    calib: str = "none"
    floor: float = FLOOR
    first: str = "raw"
    q: float = 0.1
    sd_shift: float = 2.0
    sd_slope: float = 0.25
    sd_scale: float = 1.0
    intervals: tuple = ("proven",)
    posthoc: str = ""
    decide: str = "in-run"


PHASED = (50, 50, 100)
SEQUENTIAL = (10,) * 49  # independent draws, refitted after every 10 tasks
SCALED = ("proven", "proven + scaled model floor")
VARIANTS = {
    "in-run, stratified": Variant(intervals=SCALED),
    "in-run, stratified, floor 0.1": Variant(floor=0.1),
    "in-run, stratified, floor 0.2": Variant(floor=0.2),
    "in-run": Variant(design="independent", intervals=("naive",)),
    "sequential, shift": Variant(design="independent", phases=SEQUENTIAL, calib="shift",
                                 intervals=("naive", "design", "design + scaled model floor")),
    "sequential, shift, prior sd 0.5": Variant(design="independent", phases=SEQUENTIAL,
                                               calib="shift", sd_shift=0.5, intervals=("naive",)),
    "sequential, shift, warm-up 50": Variant(design="independent", phases=(50,) + (10,) * 44,
                                             calib="shift", intervals=("naive",)),
    "phased, shift": Variant(phases=PHASED, calib="shift", intervals=(
        "proven", "proven + model floor", "proven + scaled model floor")),
    "phased, shift, 100/100": Variant(phases=(100, 100), calib="shift", intervals=SCALED),
    "phased, shift+slope": Variant(phases=PHASED, calib="line", intervals=SCALED),
    "phased, scale": Variant(phases=PHASED, calib="scale", intervals=SCALED),
    "phased, shift, safe first phase": Variant(phases=PHASED, calib="shift", first="safe",
                                               intervals=SCALED),
    "phased, shift, floor 0.1": Variant(phases=PHASED, calib="shift", floor=0.1, intervals=SCALED),
    "oracle shift, stratified": Variant(calib="oracle", intervals=SCALED),
    "in-run, stratified, cross-fitted shift": Variant(posthoc="shift", intervals=SCALED),
    "in-run, stratified, cross-fitted shift+slope": Variant(posthoc="line", intervals=SCALED),
    "in-run, cross-fitted shift": Variant(design="independent", posthoc="shift",
                                          intervals=("naive", "design + scaled model floor")),
    # step-0 designs (baselines.py's "stratified active PPI": P_1 = kappa sqrt(f0 (1 - f0) / r0) in
    # equal-chance strata, and a started run always finishes), plain and cross-fitted
    "stratified active PPI": Variant(decide="one-shot", intervals=SCALED),
    "stratified active PPI, cross-fitted shift": Variant(decide="one-shot", posthoc="shift",
                                                         intervals=SCALED),
}


# --- inputs ----------------------------------------------------------------------------------


def pad(g: pd.DataFrame, col: str, fill: float) -> np.ndarray:
    """cost_aware.pad, copied: one row per run (tasks sorted), steps padded with fill."""
    runs = [x.sort_values("k")[col].to_numpy() for _, x in g.groupby("task_id", sort=True)]
    T = max(len(r) for r in runs)
    out = np.full((len(runs), T), fill)
    for i, r in enumerate(runs):
        out[i, : len(r)] = r
    return out


def load(path: Path) -> dict[str, tuple[np.ndarray, ...]]:
    """agent -> (F, cost, r_rel, lengths), as baselines.py builds them."""
    inputs = pd.read_pickle(path)
    arrays = {}
    for agent, g in inputs.groupby("agent", sort=True):
        F, cost = pad_runs(g)
        r_hat = pad(g, "r_hat", 1.0)
        lengths = g.groupby("task_id", sort=True).size().to_numpy()
        arrays[agent] = (F, cost, r_hat / r_hat[:, 0].mean(), lengths)
    return arrays


def logit_shift(f0, outcomes) -> float:
    """runtime.logit_shift, copied (runtime.py needs LightGBM): the shift that brings the mean
    step-0 prediction to the outcomes' mean, an all-0 or all-1 record pulled half a run inwards."""
    f0, y = np.clip(np.asarray(f0, float), LO, HI), np.asarray(outcomes, float)
    rate = float(np.clip(y.mean(), 0.5 / len(y), 1 - 0.5 / len(y)))
    return float(brentq(lambda d: expit(logit(f0) + d).mean() - rate, -30, 30))


# --- the calibrated predictor and the policy -----------------------------------------------------


def move(f: np.ndarray, calib: str, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Predictions f calibrated: lambda f for scale (lambda = a), else expit(b logit f + a), kept
    inside [LO, HI]. a and b broadcast against f."""
    f = np.clip(f, LO, HI)
    if calib == "scale":
        return np.clip(a * f, LO, HI)
    return np.clip(expit(b * logit(f) + a), LO, HI)


def calibrated(F: np.ndarray, real: np.ndarray, calib: str, a: np.ndarray,
               b: np.ndarray) -> np.ndarray:
    """F (..., T + 1) with the predictions of real steps calibrated; padded steps hold the outcome
    and are left alone. a, b have F's leading shape: shift and slope, or lambda (a) for scale."""
    out = F.copy()
    moved = move(F[..., :-1], calib, a[..., None], b[..., None])
    out[..., :-1] = np.where(real, moved, out[..., :-1])
    return out


def policy_reach(G: np.ndarray, cost: np.ndarray, r_rel: np.ndarray, kappa: float,
                 floor: float) -> np.ndarray:
    """The learned-remaining-cost policy (balanced.reach_for, any leading shape):
    min over steps so far of clip(kappa sqrt(g (1 - g) / r), floor, 1); 1 on padded steps."""
    g = np.clip(G[..., :-1], LO, HI)
    target = np.where(cost > 0, kappa * np.sqrt(g * (1 - g) / r_rel), 1.0)
    return np.minimum.accumulate(np.clip(target, floor, 1.0), axis=-1)


def fit_calibration(f0: np.ndarray, y: np.ndarray, w: np.ndarray,
                    v: Variant) -> tuple[np.ndarray, np.ndarray]:
    """The calibration of v.calib fitted per replicate on the finished runs: f0, y, w are
    (R, m), w = one over the run's chance of finishing (0 if it did not finish). The weights are
    scaled to sum to the number of finished runs, so the prior counts as much as it would against
    that many plain observations. Returns (a, b): shift and slope, or (lambda, 1) for scale."""
    R = f0.shape[0]
    count = (w > 0).sum(axis=1)
    wn = w * (count / np.maximum(w.sum(axis=1), 1e-12))[:, None]
    if v.calib == "scale":
        x = np.clip(f0, LO, HI)
        lam = ((wn * y * x).sum(1) + 1 / v.sd_scale**2) / ((wn * x * x).sum(1) + 1 / v.sd_scale**2)
        return np.clip(lam, 0.0, 1.0), np.ones(R)
    z = logit(np.clip(f0, LO, HI))
    a, b = np.zeros(R), np.ones(R)
    for _ in range(NEWTON_STEPS):  # MAP shift by Newton steps: logistic likelihood, normal prior
        p = expit(a[:, None] + z)
        res, h = wn * (y - p), wn * p * (1 - p)
        step = (res.sum(1) - a / v.sd_shift**2) / (h.sum(1) + 1 / v.sd_shift**2)
        a = np.clip(a + step, -8.0, 8.0)
    if v.calib == "shift":
        return a, b
    # shift and slope: the slope turns around LINE_CENTER, so that the shift's prior does not pull
    # it down; damped Newton steps from the shift alone (plain steps can run off to the bounds)
    z = z - LINE_CENTER
    for _ in range(2 * NEWTON_STEPS):
        p = expit(a[:, None] + LINE_CENTER + b[:, None] * z)
        res, h = wn * (y - p), wn * p * (1 - p)
        ga, haa = res.sum(1) - a / v.sd_shift**2, h.sum(1) + 1 / v.sd_shift**2
        gb, hbb = (res * z).sum(1) - (b - 1) / v.sd_slope**2, (h * z * z).sum(1) + 1 / v.sd_slope**2
        hab = (h * z).sum(1)
        det = haa * hbb - hab**2
        a = np.clip(a + np.clip((hbb * ga - hab * gb) / det, -1.0, 1.0), -8.0, 8.0)
        b = np.clip(b + np.clip((haa * gb - hab * ga) / det, -0.2, 0.2), 0.0, 1.0)
    return a + LINE_CENTER * (1 - b), b  # back to expit(b logit f + a)


# --- one phase's draws and its variance ----------------------------------------------------


def estimates_at(G: np.ndarray, reach: np.ndarray, steps: np.ndarray) -> np.ndarray:
    """Roulette estimates f0 + sum_{k <= s} (f_k - f_{k-1}) / P_k at the stop steps s."""
    inc = np.diff(G, axis=-1) / reach
    cum = np.concatenate([np.zeros(inc.shape[:-1] + (1,)), np.cumsum(inc, axis=-1)], axis=-1)
    return G[..., 0] + np.take_along_axis(cum, steps[..., None], -1)[..., 0]


def at_steps(table_fn, G: np.ndarray, reach: np.ndarray, steps: np.ndarray) -> np.ndarray:
    """table_fn(F, reach)[:, s] for each run at its stop step, any leading shape."""
    lead, T1 = G.shape[:-1], G.shape[-1]
    table = table_fn(G.reshape(-1, T1), reach.reshape(-1, T1 - 1))
    return table[np.arange(table.shape[0]), steps.reshape(-1)].reshape(lead)


def run_variance_table(F: np.ndarray, reach: np.ndarray) -> np.ndarray:
    """table[:, s]: for a run stopped after step s, an unbiased estimate of its own stopping
    variance sum_k (1 / P_k - 1 / P_{k-1}) (Y - f_{k-1})^2 (coverage/THEORY.md, Lemma 2). It is
    balanced.later_step_table with the sums starting at k = 1 instead of 2, by the same telescoping
    argument (THEORY_BALANCED.md, Lemma B2)."""
    n = len(F)
    f_prev, delta = F[:, :-1], np.diff(F, axis=1)
    w = 1 / reach - 1 / np.concatenate([np.ones((n, 1)), reach[:, :-1]], axis=1)
    W, Q = np.cumsum(w, axis=1), np.cumsum(w * f_prev, axis=1)
    term = delta / reach * ((delta + 2 * f_prev) * W - 2 * Q)
    return np.concatenate([np.zeros((n, 1)), np.cumsum(term, axis=1)], axis=1)


def balanced_phase(G, reach, sort_f0, block, rng, floor):
    """Equal-chance strata within one phase (balanced.equal_chance_draws for per-replicate
    predictions G (R, m, T + 1) and reach (R, m, T)): estimates, stop steps, omega_hat, stratum
    ids and the reach probabilities used (P_1 the stratum's common value, later steps capped)."""
    u, stratum, p_common = equal_chance_uniforms(reach[..., 0], sort_f0, block, rng, floor)
    used = np.minimum(reach, p_common[..., None])
    used[..., 0] = p_common
    steps = (used > u[..., None]).sum(-1)
    omega = at_steps(later_step_table, G, used, steps)
    return estimates_at(G, used, steps), steps, omega, stratum, used


def model_variance(g0: np.ndarray, p1: np.ndarray) -> np.ndarray:
    """(1 / P_1 - 1) g0 (1 - g0): a run's step-0 stopping variance if its outcome were a coin with
    chance g0. Known for every run, started or not, so it does not wait for a rare surprise to be
    observed."""
    g = np.clip(g0, 0.0, 1.0)
    return (1 / p1 - 1) * g * (1 - g)


def model_scale_ratio(F: np.ndarray) -> float:
    """How over-cautious the agent-calibrated step-0 prediction is where it is confident:
    sum (Y - g0)^2 / sum g0 (1 - g0) over the runs with g0 outside [0.2, 0.8], with g0 shifted
    to the agent's own solve rate. The model floor of an agent uses the median of this ratio over
    the other agents (pre-batch information, like kappa)."""
    y = F[:, -1]
    g = np.clip(expit(logit(np.clip(F[:, 0], LO, HI)) + logit_shift(F[:, 0], y)), LO, HI)
    sure = (g < 0.2) | (g > 0.8)
    return float(((y - g) ** 2)[sure].sum() / max((g * (1 - g))[sure].sum(), 1e-12))


def strata_variance(est, g0, started, stratum, omega, p1, model_scale: float = 0.0):
    """Sum over the phase's strata of V_g = (1 - f) m s^2 + gamma sum omega_hat
    (balanced.proven_variance without its theta (1 - theta) / n term), per replicate, and
    sum (m_g - 1). With model_scale c > 0, each V_g is at least c times the sum over the stratum
    of (1 / P_1 - 1) g0 (1 - g0): the step-0 variance the calibrated predictions imply."""
    total, df = np.zeros(len(est)), np.zeros(len(est))
    c = est - g0
    for h in range(int(stratum.max()) + 1):
        in_h = stratum == h
        sel = started & in_h
        m, N = sel.sum(axis=1), in_h.sum(axis=1)
        f = m / N
        mean_c = np.where(sel, c, 0.0).sum(axis=1) / m
        s2 = np.where(sel, (c - mean_c[:, None]) ** 2, 0.0).sum(axis=1) / (m - 1)
        gamma = f + (m - f) / ((m - 1) * (N - 1))
        v = (1 - f) * m * s2 + gamma * np.where(sel, omega, 0.0).sum(axis=1)
        if model_scale > 0:
            v = np.maximum(v, model_scale * np.where(in_h, model_variance(g0, p1), 0.0).sum(axis=1))
        total += v
        df += m - 1
    return total, df


# --- one agent, one variant, one kappa -------------------------------------------------------


def phase_sizes(v: Variant, n: int) -> list[int]:
    """The variant's phase sizes for n tasks; the last phase takes the rest."""
    sizes = list(v.phases)
    while sizes and sum(sizes) >= n:  # small task sets: drop phases that leave nothing for the last
        sizes.pop()
    return sizes + [n - sum(sizes)]


CROSSFIT_FOLDS = 10


def crossfit(F, real, y, tasks, ri, ji, done, stratum, v: Variant):
    """Cross-fitting of the estimate's predictor, for one block of replicates of a one-phase batch
    whose stopping decisions used the predictor as trained. The folds are the strata (stratum
    number mod 10, so one stratum per fold for 500 tasks) under balanced draws, or the positions
    in the random order mod 10 under independent draws, so no run shares a lottery with another
    fold. Each fold's predictor is calibrated (v.posthoc) on the other folds' finished runs,
    weighted by one over their chance of finishing. Returns every run's calibrated step-0
    prediction, the started runs' calibrated trajectories, and the shift each run got.

    Each run's estimate then uses a predictor fixed by lotteries independent of its own, so it
    stays exactly unbiased (coverage/THEORY.md, Lemma 1: the predictions need only be fixed before
    each step given the run; the reach probabilities are the ones the run was stopped with)."""
    if stratum is not None:
        fold = stratum % CROSSFIT_FOLDS
    else:
        fold = np.broadcast_to(np.arange(tasks.shape[1]) % CROSSFIT_FOLDS, tasks.shape)
    fit_v = Variant(calib=v.posthoc, sd_shift=v.sd_shift, sd_slope=v.sd_slope)
    shift, slope = np.zeros(tasks.shape), np.ones(tasks.shape)
    for phi in np.unique(fold):
        others = np.where(fold != phi, done, 0.0)
        a_phi, b_phi = fit_calibration(F[tasks, 0], y[tasks], others, fit_v)
        shift = np.where(fold == phi, a_phi[:, None], shift)
        slope = np.where(fold == phi, b_phi[:, None], slope)
    g0 = move(F[tasks, 0], v.posthoc, shift, slope)
    Gs = calibrated(F[tasks[ri, ji]], real[tasks[ri, ji]], v.posthoc, shift[ri, ji], slope[ri, ji])
    return g0, Gs, shift


def simulate(job) -> list[dict]:
    """job = (meta, (F, cost, r_rel, lengths), variant name, kappa, replicates, seed).

    Only the runs that start need their trajectories: the others are scored by their step-0
    prediction and cost nothing. Step 0 is computed for every run, the draws are made, and the
    calibration, policy and estimate of later steps are computed for the started runs only (about
    one run in seven), with the same arithmetic per run and the same random draws as computing
    them for every run."""
    meta, (F, cost, r_rel, lengths), name, kappa, R, seed = job
    v = VARIANTS[name]
    balanced = v.design == "balanced"
    rng = np.random.default_rng(seed)
    n, T = cost.shape
    y = F[:, -1]
    target, var_y, full = y.mean(), y.var(), cost.sum(axis=1).mean()
    paid_table = np.concatenate([np.zeros((n, 1)), np.cumsum(cost, axis=1)], axis=1)
    idx = rng.integers(0, n, (R, n))  # resampled tasks, in the order they run
    real = np.arange(T)[None, :] < lengths[:, None]
    est, paid, fin_w = np.empty((R, n)), np.empty((R, n)), np.zeros((R, n))
    parts = {k: np.zeros(R) for k in v.intervals}
    df, model = np.zeros(R), np.zeros(R)
    a, b = np.zeros(R), np.ones(R)
    posthoc_shift = np.full(R, np.nan)
    if v.posthoc and (len(phase_sizes(v, n)) > 1 or v.calib != "none"):
        raise ValueError("a cross-fitted estimate needs one batch whose decisions use the "
                         "predictor as trained")
    if v.calib == "oracle":
        a = np.full(R, logit_shift(F[:, 0], y))
    sizes = phase_sizes(v, n)
    bounds = np.cumsum([0] + sizes)
    track = {}
    # replicates per block: 50 as in baselines.py, so that its rows are reproduced draw for draw;
    # only the started runs' trajectories are held, so long runs (SWE-rebench: 517 steps) fit too
    chunk = 50
    for p in range(len(sizes)):
        lo, hi = bounds[p], bounds[p + 1]
        if p > 0 and v.calib in ("shift", "line", "scale"):
            a, b = fit_calibration(F[idx[:, :lo], 0], y[idx[:, :lo]], fin_w[:, :lo], v)
        if p == 1:
            track["calib_after_first_phase"] = float(a.mean())
        safe = p == 0 and v.first == "safe"
        for s in range(0, R, chunk):
            rr = slice(s, min(R, s + chunk))
            tasks = idx[rr, lo:hi]
            # step 0, every run: the prediction, the chance to start, the draws
            if safe:  # stratified subsampling: constant prediction, one chance q to run to the end
                g0, p1, sort_f0 = np.full(tasks.shape, 0.5), np.full(tasks.shape, v.q), F[tasks, 0]
            else:
                g0 = F[tasks, 0]
                if v.calib != "none":
                    g0 = move(g0, v.calib, a[rr, None], b[rr, None])
                gc = np.clip(g0, LO, HI)
                wanted = kappa * np.sqrt(gc * (1 - gc) / r_rel[tasks, 0])
                if v.decide == "one-shot":  # baselines.reach_of, active PPI
                    p1 = np.clip(wanted, v.floor, 1.0)
                else:
                    p1 = np.clip(np.where(cost[tasks, 0] > 0, wanted, 1.0), v.floor, 1.0)
                sort_f0 = g0
            if balanced:
                u, stratum, p_used = equal_chance_uniforms(p1, sort_f0, BLOCK, rng, v.floor)
            else:
                u, p_used = rng.random(tasks.shape), p1
            started = u < p_used
            # later steps, started runs only
            ri, ji = np.nonzero(started)
            ts = tasks[ri, ji]
            if safe:
                Gs = F[ts].copy()
                Gs[:, :-1] = np.where(real[ts], 0.5, Gs[:, :-1])
                reach = np.ones((len(ts), T))
                reach[:, 0] = v.q
            else:
                Gs = F[ts]
                if v.calib != "none":
                    Gs = calibrated(Gs, real[ts], v.calib, a[rr][ri], b[rr][ri])
                reach = policy_reach(Gs, cost[ts], r_rel[ts], kappa, v.floor)
            if v.decide == "one-shot":  # a started run finishes: every step at the start chance
                used = np.repeat(p_used[ri, ji][:, None], T, axis=1)
            else:
                used = np.minimum(reach, p_used[ri, ji][:, None]) if balanced else reach
                if balanced:
                    used[:, 0] = p_used[ri, ji]
            steps = (used > u[ri, ji][:, None]).sum(-1)
            spent = np.zeros(tasks.shape)
            spent[ri, ji] = paid_table[ts, steps]
            paid[rr, lo:hi] = spent
            done = np.zeros(tasks.shape)
            done[ri, ji] = np.where(steps >= T, 1 / used[:, -1], 0.0)
            fin_w[rr, lo:hi] = done
            if v.posthoc:  # the estimate's predictor, cross-fitted after the batch
                g0, Gs, shift_run = crossfit(F, real, y, tasks, ri, ji, done,
                                             stratum if balanced else None, v)
                posthoc_shift[rr] = shift_run.mean(axis=1)
            e = g0.copy()
            e[ri, ji] = estimates_at(Gs, used, steps)
            est[rr, lo:hi] = e
            at = np.arange(len(ts))
            if balanced:
                omega = np.zeros(tasks.shape)
                omega[ri, ji] = later_step_table(Gs, used)[at, steps]
                for k, total in parts.items():
                    scale = (meta.get("model_scale", 1.0) if k.endswith("scaled model floor")
                             else 1.0 if k.endswith("model floor") else 0.0)
                    vv, d = strata_variance(e, g0, started, stratum, omega, p_used, scale)
                    total[rr] += vv
                df[rr] += d
            else:
                if "design" in parts or "design + scaled model floor" in parts:
                    vhat = np.zeros(tasks.shape)
                    vhat[ri, ji] = run_variance_table(Gs, used)[at, steps]
                    vhat = vhat.sum(axis=1)
                    for k in ("design", "design + scaled model floor"):
                        if k in parts:
                            parts[k][rr] += vhat
                    model[rr] += model_variance(g0, p_used).sum(axis=1)
    mean = est.mean(axis=1)
    theta = np.clip(mean, 0, 1)
    actual = float(mean.var() * n * paid.mean() / (var_y * full))
    design_err = mean - y[idx].mean(axis=1)  # error against the replicate's own tasks' mean
    rows = []
    for k in v.intervals:
        if k == "naive":  # mean +/- 1.96 sd / sqrt(n): coverage/THEORY.md, Theorems 2a and 2b
            half = Z * est.std(axis=1, ddof=1) / np.sqrt(n)
        elif k == "design":  # theta (1 - theta) / n plus each run's unbiased stopping variance
            half = Z * np.sqrt(theta * (1 - theta) / n + parts[k] / n**2)
        elif k == "design + scaled model floor":  # the same, at least the model's step-0 variance
            floor_v = meta.get("model_scale", 1.0) * model
            half = Z * np.sqrt(theta * (1 - theta) / n + np.maximum(parts[k], floor_v) / n**2)
        else:
            q = student_t.ppf(0.975, np.maximum(df, 1.0))
            half = q * np.sqrt(theta * (1 - theta) / n + parts[k] / n**2)
        method = name if len(v.intervals) == 1 else f"{name} [{k}]"
        rows.append({**meta, "method": method, "variant": name, "interval": k, "kappa": kappa,
                     "true_rate": target, "tasks": n,
                     "coverage": float((np.abs(mean - target) <= half).mean()),
                     "miss_below": float((mean + half < target).mean()),
                     "miss_above": float((mean - half > target).mean()),
                     "bias": float(mean.mean() - target),
                     "bias_se": float(mean.std(ddof=1) / np.sqrt(R)),
                     "design_bias": float(design_err.mean()),
                     "design_bias_se": float(design_err.std(ddof=1) / np.sqrt(R)),
                     "relative_compute": float((half.mean() / Z) ** 2 * n * paid.mean()
                                               / (var_y * full)),
                     "relative_compute_actual": actual,
                     "cost_fraction": float(paid.mean() / full),
                     "skew": float(((mean - mean.mean()) ** 3).mean()
                                   / max(mean.std() ** 3, 1e-300)),
                     "calib_end": float(a.mean()), "posthoc_shift": float(np.mean(posthoc_shift)),
                     **track})
    return rows


# --- why the worst agent is expensive: exact numbers, no simulation ---------------------------


def ml_line(f0: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Maximum-likelihood (shift, slope) of expit(slope logit f0 + shift) on all of an agent's
    outcomes, slope in [0, 1] (runtime.logit_line's family): the calibration an oracle would use."""
    z = logit(np.clip(f0, LO, HI))

    def nll(par):
        q = np.clip(expit(par[0] + par[1] * z), 1e-12, 1 - 1e-12)
        return -float((y * np.log(q) + (1 - y) * np.log(1 - q)).sum())
    shift, slope = minimize(nll, [0.0, 1.0], bounds=[(-30, 30), (0, 1)]).x
    return float(shift), float(slope)


def exact_compute(G, cost, r_rel, kappa: float, floor: float = FLOOR, decide=None) -> float:
    """Relative compute of the in-run design with independent draws, exactly (Lemma 2 of
    coverage/THEORY.md; optimal_policy.relative_compute), for predictions G in the estimate and
    predictions decide (default G) in the stopping decisions."""
    reach = policy_reach(G if decide is None else decide, cost, r_rel, kappa, floor)
    var, expected_cost = stopping.exact_moments(G, cost, reach)
    y = G[:, -1]
    full = cost.sum(axis=1).mean()
    return float((y.var() + var.mean()) * expected_cost.mean() / (y.var() * full))


def diagnose(arrays: dict, kappa: float = float(KAPPAS[7])) -> pd.DataFrame:
    """Per agent: how wrong the predictor is about it, and the exact compute (independent draws,
    baselines.py's tuned kappa 0.37) with the predictor as trained and with an oracle
    calibration, in both the stopping decisions and the estimate or in the estimate only."""
    rows = []
    for agent, (F, cost, r_rel, lengths) in arrays.items():
        real = np.arange(cost.shape[1])[None, :] < lengths[:, None]
        y, f0, ones = F[:, -1], F[:, 0], np.ones(len(F))
        shift = logit_shift(f0, y)
        line_shift, slope = ml_line(f0, y)
        oracle = calibrated(F, real, "shift", shift * ones, ones)
        line = calibrated(F, real, "line", line_shift * ones, slope * ones)
        rows.append({"agent": agent, "true_rate": y.mean(), "mean_f0": f0.mean(),
                     "mse_f0": ((y - f0) ** 2).mean(), "var_y": y.var(), "oracle_shift": shift,
                     "oracle_line_shift": line_shift, "oracle_slope": slope,
                     "exact_as_trained": exact_compute(F, cost, r_rel, kappa),
                     "exact_oracle_shift": exact_compute(oracle, cost, r_rel, kappa),
                     "exact_oracle_shift_estimate_only": exact_compute(oracle, cost, r_rel, kappa,
                                                                       decide=F),
                     "exact_oracle_shift_and_slope": exact_compute(line, cost, r_rel, kappa),
                     "model_scale_ratio": model_scale_ratio(F)})
    return pd.DataFrame(rows).sort_values("exact_as_trained", ascending=False)


def rare_outcome_coverage(arrays: dict, agent: str, calib: str, kappa: float = float(KAPPAS[7]),
                          R: int = 2000, seed: int = 11) -> pd.DataFrame:
    """Why calibration costs coverage: one balanced batch with the predictor as trained ("none") or
    shifted to the agent's own rate ("oracle"), and the coverage of the proven interval by how many
    runs with the agent's rarer outcome (successes for a weak agent, failures for a strong one)
    happen to finish. One row per bin of that count."""
    F, cost, r_rel, lengths = arrays[agent]
    n, T = cost.shape
    y = F[:, -1]
    rng = np.random.default_rng([sorted(arrays).index(agent), seed])
    idx = rng.integers(0, n, (R, n))
    real = np.arange(T)[None, :] < lengths[:, None]
    shift = logit_shift(F[:, 0], y) if calib == "oracle" else 0.0
    rare = 1.0 if y.mean() < 0.5 else 0.0
    seen, covers, below, above = [], [], [], []
    for s in range(0, R, 50):
        tasks = idx[s:s + 50]
        G = calibrated(F[tasks], real[tasks], "shift", np.full(tasks.shape, shift),
                       np.ones(tasks.shape))
        reach = policy_reach(G, cost[tasks], r_rel[tasks], kappa, FLOOR)
        e, steps, omega, stratum, used = balanced_phase(G, reach, G[..., 0], BLOCK, rng, FLOOR)
        v, d = strata_variance(e, G[..., 0], steps >= 1, stratum, omega, used[..., 0])
        mean = e.mean(axis=1)
        theta = np.clip(mean, 0, 1)
        half = student_t.ppf(0.975, d) * np.sqrt(theta * (1 - theta) / n + v / n**2)
        seen.append(((steps >= T) & (y[tasks] == rare)).sum(axis=1))
        covers.append(np.abs(mean - y.mean()) <= half)
        below.append(mean + half < y.mean())
        above.append(mean - half > y.mean())
    d = pd.DataFrame({"seen": np.concatenate(seen), "covers": np.concatenate(covers),
                      "below": np.concatenate(below), "above": np.concatenate(above)})
    d["finished_with_rare_outcome"] = pd.cut(d["seen"], [-1, 2, 5, 9, 10**6],
                                             labels=["0-2", "3-5", "6-9", "10+"])
    out = d.groupby("finished_with_rare_outcome", observed=True).agg(
        share=("covers", "size"), coverage=("covers", "mean"), miss_below=("below", "mean"),
        miss_above=("above", "mean")).reset_index()
    out["share"] /= len(d)
    return out.assign(agent=agent, true_rate=y.mean(), calibration=calib,
                      rare_outcome="failure" if rare == 0 else "success",
                      mean_seen=d["seen"].mean(), overall_coverage=d["covers"].mean())


# --- the experiment ------------------------------------------------------------------------


def geo(s) -> float:
    return float(np.exp(np.mean(np.log(s))))


def summarize(res: pd.DataFrame) -> pd.DataFrame:
    """One row per method: geometric means over agents, the worst agent, coverage and bias."""
    out = res.assign(bias_z=(res["bias"] / res["bias_se"]).abs()).groupby("method", sort=False).agg(
        compute=("relative_compute", geo), compute_actual=("relative_compute_actual", geo),
        median=("relative_compute", "median"), worst=("relative_compute", "max"),
        worst_actual=("relative_compute_actual", "max"),
        over_full=("relative_compute_actual", lambda s: int((s > 1).sum())),
        coverage=("coverage", "mean"), worst_coverage=("coverage", "min"),
        under_93=("coverage", lambda s: int((s < 0.93).sum())),
        miss_below=("miss_below", "mean"), miss_above=("miss_above", "mean"),
        max_abs_bias=("bias", lambda s: float(s.abs().max())), max_bias_z=("bias_z", "max"),
        tokens=("cost_fraction", "median"))
    return out.reset_index()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--testbed", default="verified", choices=sorted(INPUTS))
    parser.add_argument("--methods", nargs="+", default=list(VARIANTS), help="variant names")
    parser.add_argument("--tune-replicates", type=int, default=300)
    parser.add_argument("--replicates", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=min(2, os.cpu_count() or 1))
    parser.add_argument("--reuse-tuning", action="store_true",
                        help="reuse the tuning rows already in the tuning CSV for these methods")
    parser.add_argument("--diagnose", action="store_true",
                        help="only the exact per-agent numbers (no simulation)")
    parser.add_argument("--mechanism", nargs="*", metavar="AGENT",
                        help="coverage by the number of finished rare-outcome runs, as trained "
                             "and with the oracle shift, for these agents (default: the weakest, "
                             "the median and the strongest)")
    args = parser.parse_args()

    name = "worst_case" + ("" if args.testbed == "verified" else f"_{args.testbed}")
    arrays = load(INPUTS[args.testbed])
    agents = sorted(arrays)
    if args.diagnose:
        d = diagnose(arrays)
        d.to_csv(RESULTS / f"{name}_diagnosis.csv", index=False)
        cols = ["exact_as_trained", "exact_oracle_shift", "exact_oracle_shift_estimate_only",
                "exact_oracle_shift_and_slope"]
        with pd.option_context("display.width", 250):
            print(d.round(3).to_string(index=False))
        print({c: (round(geo(d[c]), 4), round(float(d[c].max()), 3)) for c in cols})
        print(f"slope below 0.99 for {int((d['oracle_slope'] < 0.99).sum())} of {len(d)} agents")
        return
    if args.mechanism is not None:
        rates = pd.Series({a: arrays[a][0][:, -1].mean() for a in agents}).sort_values()
        picked = args.mechanism or [rates.index[0], rates.index[len(rates) // 2], rates.index[-1]]
        mech = pd.concat([rare_outcome_coverage(arrays, a, c)
                          for a in picked for c in ("none", "oracle")])
        mech.to_csv(RESULTS / f"{name}_mechanism.csv", index=False)
        with pd.option_context("display.width", 250):
            print(mech.round(3).to_string(index=False))
        return
    unknown = set(args.methods) - set(VARIANTS)
    if unknown:
        raise SystemExit(f"unknown variants: {sorted(unknown)}")
    ratios = {a: model_scale_ratio(arrays[a][0]) for a in agents}
    meta = {a: {"testbed": args.testbed, "agent": a,
                "model_scale": float(np.median([ratios[b] for b in agents if b != a]))}
            for a in agents}
    tuning_path = RESULTS / f"{name}_tuning.csv"
    old = pd.read_csv(tuning_path) if tuning_path.exists() else pd.DataFrame(columns=["variant"])
    if args.reuse_tuning:
        tuning = old[old["variant"].isin(args.methods)]
        missing = [m for m in args.methods if m not in set(tuning["variant"])]
        if missing:
            raise SystemExit(f"no tuning rows for {missing}")
    else:
        jobs = [(meta[a], arrays[a], m, float(KAPPAS[j]), args.tune_replicates, [i, j, 0])
                for m in args.methods for j in range(TUNE_FROM, TUNE_TO)
                for i, a in enumerate(agents)]
        print(f"tuning: {len(jobs)} jobs", flush=True)
        with Pool(args.workers) as pool:
            rows = [r for rs in pool.imap(simulate, jobs, chunksize=2) for r in rs]
        tuning = pd.DataFrame(rows)
        keep = old[~old["variant"].isin(args.methods)] if len(old) else old
        pd.concat([keep, tuning], ignore_index=True).to_csv(tuning_path, index=False)

    log = tuning.assign(log=np.log(tuning["relative_compute"]))
    chosen = {}
    for a in agents:  # leave one agent out: the kappa best on the other agents' geometric mean
        others = log[log["agent"] != a].groupby(["method", "kappa"])["log"].mean()
        for method in others.index.get_level_values(0).unique():
            chosen[(a, method)] = float(others.loc[method].idxmin())
    # a variant with several intervals is simulated once per kappa its intervals chose
    variant_of = dict(zip(tuning["method"], tuning["variant"]))
    final_jobs = sorted({(a, variant_of[m], k) for (a, m), k in chosen.items()})
    jobs = [(meta[a], arrays[a], v, k, args.replicates, [agents.index(a), 1])
            for a, v, k in final_jobs]
    print(f"final: {len(jobs)} jobs", flush=True)
    with Pool(args.workers) as pool:
        rows = [r for rs in pool.imap(simulate, jobs, chunksize=1) for r in rs]
    res = pd.DataFrame(rows)
    res = res[[chosen.get((r.agent, r.method)) == r.kappa for r in res.itertuples()]]
    out_path = RESULTS / f"{name}.csv"
    if out_path.exists() and set(args.methods) != set(VARIANTS):
        prev = pd.read_csv(out_path)
        res = pd.concat([prev[~prev["variant"].isin(args.methods)], res], ignore_index=True)
    res.to_csv(out_path, index=False)
    table = summarize(res)
    table.to_csv(RESULTS / f"{name}_summary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(table.round(3).to_string(index=False))
    print(f"wrote {out_path}")



if __name__ == "__main__":
    main()
