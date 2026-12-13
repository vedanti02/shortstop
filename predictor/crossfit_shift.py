"""The balanced design's cross-fitted logit shift and scaled model floor, for runtime.py.

Ported from predictor/worst_case.py (Step 6; predictor/results/worst_case.md, "For the runtime"),
so that the runtime does not import that experiment. tests/test_runtime_recipe.py checks that the
two agree on fixed inputs.

    shift = crossfit_shifts(f0, outcome, weight, stratum)   # one logit shift per run
    g = move(f, shift)                                       # a run's predictions, shifted
    var, df = floored_variance(est, g0, started, stratum, omega, p1, model_scale)

Cross-fitted shift. The batch runs with the predictor as it is. Afterwards each stratum's runs are
re-scored with the predictor shifted by the agent's strength: one logit shift (the agent's Rasch
ability), fitted on the other strata's finished runs. Each finished run is weighted by one over
its chance of finishing, because uncertain runs finish more often; the weights are scaled to sum
to the number of finished runs, and the shift has a N(0, 2^2) prior. The folds are the strata
(stratum number mod 10, as in worst_case.py: with up to 10 strata, each stratum's shift comes from
all the others). A run keeps its reach probabilities and stop step; only its predictions move, and
its outcome stays as it is. Its shift depends only on other strata's lotteries, so its estimate
stays exactly unbiased (coverage/THEORY.md, Lemma 1). With one stratum there is nothing to fit on,
and the shift is 0.

Scaled model floor. Each stratum's variance term is kept at least c times the sum over its runs of
(1 / P_1 - 1) g0 (1 - g0), with g0 the (shifted) step-0 prediction and P_1 the stratum's common
chance to start: the step-0 variance the predictions imply. It is known for every run, whether or
not a rare outcome was seen. c = 0.61 is the median over the 37 Verified agents of how cautious the
calibrated predictor is where it is confident (worst_case.model_scale_ratio). It only widens the
interval.
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit, logit

LO, HI = 1e-4, 1 - 1e-4  # predictions are kept inside [LO, HI], as in runtime.py
FOLDS = 10                # worst_case.CROSSFIT_FOLDS
PRIOR_SD = 2.0            # the shift's prior, N(0, 2^2): worst_case.Variant.sd_shift
NEWTON_STEPS = 8          # worst_case.NEWTON_STEPS
MODEL_SCALE = 0.61        # c of the scaled model floor on SWE-bench Verified (worst_case.md)


def move(f, shift):
    """Predictions f shifted by `shift` on the logit scale, kept inside [LO, HI]
    (worst_case.move with calibration "shift" and slope 1)."""
    f = np.clip(np.asarray(f, dtype=float), LO, HI)
    return np.clip(expit(1.0 * logit(f) + shift), LO, HI)


def fit_shift(f0, y, w, sd: float = PRIOR_SD) -> np.ndarray:
    """The MAP logit shift a with expit(logit f0 + a) fitted to the outcomes y, weighting each run
    by w (0 for a run that did not finish, whose y is not used), with a N(0, sd^2) prior
    (worst_case.fit_calibration, calibration "shift"). Rows of 2-D inputs are separate fits."""
    f0, y, w = (np.atleast_2d(np.asarray(x, dtype=float)) for x in (f0, y, w))
    count = (w > 0).sum(axis=1)
    wn = w * (count / np.maximum(w.sum(axis=1), 1e-12))[:, None]
    z = logit(np.clip(f0, LO, HI))
    a = np.zeros(len(f0))
    for _ in range(NEWTON_STEPS):  # Newton steps on the logistic likelihood with a normal prior
        p = expit(a[:, None] + z)
        res, h = wn * (y - p), wn * p * (1 - p)
        a = np.clip(a + (res.sum(axis=1) - a / sd**2) / (h.sum(axis=1) + 1 / sd**2), -8.0, 8.0)
    return a


def crossfit_shifts(f0, y, w, stratum, folds: int = FOLDS, sd: float = PRIOR_SD) -> np.ndarray:
    """Each run's shift, fitted on the runs of the other folds (fold = stratum mod `folds`) with
    fit_shift. Inputs are 1-D, one entry per run of the batch."""
    fold = np.asarray(stratum) % folds
    w = np.asarray(w, dtype=float)
    out = np.zeros(len(fold))
    for phi in np.unique(fold):
        out[fold == phi] = fit_shift(f0, y, np.where(fold != phi, w, 0.0), sd)[0]
    return out


def model_variance(g0, p1) -> np.ndarray:
    """(1 / P_1 - 1) g0 (1 - g0): a run's step-0 stopping variance if its outcome were a coin with
    chance g0 (worst_case.model_variance)."""
    g = np.clip(g0, 0.0, 1.0)
    return (1 / np.asarray(p1, dtype=float) - 1) * g * (1 - g)


def floored_variance(est, g0, started, stratum, omega, p1,
                     model_scale: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """balanced.proven_variance with each stratum's term floored at model_scale times the sum of
    model_variance over the stratum's runs (worst_case.strata_variance, then the interval's
    theta (1 - theta) / n + total / n^2). Arrays (R, n), one row per batch; returns the variance of
    the mean and sum (m - 1), the degrees of freedom of the t quantile."""
    est, g0, omega, p1 = (np.atleast_2d(np.asarray(x, dtype=float)) for x in (est, g0, omega, p1))
    started, stratum = np.atleast_2d(started), np.atleast_2d(stratum)
    n = est.shape[1]
    total, df = np.zeros(len(est)), np.zeros(len(est))
    c = est - g0
    for h in range(int(stratum.max()) + 1):
        in_h = stratum == h
        sel = started & in_h
        m, N = sel.sum(axis=1), in_h.sum(axis=1)
        if (m < 2).any():
            raise ValueError("every stratum needs at least 2 started runs (equal_chance_uniforms ensures it)")
        f = m / N
        mean_c = np.where(sel, c, 0.0).sum(axis=1) / m
        s2 = np.where(sel, (c - mean_c[:, None]) ** 2, 0.0).sum(axis=1) / (m - 1)
        gamma = f + (m - f) / ((m - 1) * (N - 1))
        v = (1 - f) * m * s2 + gamma * np.where(sel, omega, 0.0).sum(axis=1)
        if model_scale > 0:
            v = np.maximum(v, model_scale * np.where(in_h, model_variance(g0, p1), 0.0).sum(axis=1))
        total += v
        df += m - 1
    theta = np.clip(est.mean(axis=1), 0, 1)
    return theta * (1 - theta) / n + total / n**2, df


def rescore(f, reach, finished: bool, shift: float) -> tuple[np.ndarray, float]:
    """One run's predictions shifted, with the outcome left alone if it finished, and its estimate
    f_0 + sum_k (f_k - f_{k-1}) / P_k with the reach probabilities it was stopped with
    (worst_case.calibrated and estimates_at for one run)."""
    f = np.asarray(f, dtype=float)
    g = move(f, shift)
    if finished:
        g[-1] = f[-1]  # the outcome is not a prediction
    s = len(reach)
    if s == 0:
        return g, float(g[0])
    inc = np.diff(g[: s + 1]) / np.asarray(reach, dtype=float)
    return g, float(g[0] + np.cumsum(inc)[-1])
