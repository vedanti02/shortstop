"""Run-time interface for a live evaluation harness (e.g. Rishi's mini-swe-agent plug-in).

    rt = Runtime.load("data/predictor/runtime/all")       # made by predictor/export.py
    rt = rt.calibrate(earlier)    # optional: {task_id: 0 or 1} from earlier full runs of this agent
    plan = rt.plan(task_ids, seed=0)                       # before any run starts
    for task_id in task_ids:
        run = plan.start(task_id)
        while run.should_continue():                       # decided before every agent step
            step = ...                                     # the harness takes one agent step
            run.observe(step)                              # a shortstop.Step, or a dict of its fields
            if the run ended (the agent submitted, or a step or cost limit was reached):
                run.finish(outcome)                        # 0 or 1, from the benchmark's tests
                break
    result = plan.result()     # unbiased score, 95% interval, tokens spent, runs started

A run can also end during a step that never completes (a context overflow, a crash): call
run.finish(outcome) without observe(). The attempted step then counts as the one that reveals
the outcome; overwriting the last prediction instead would bias the estimate. result() refuses a
batch in which a started run was neither stopped nor finished.

Three interchangeable designs. They share the predictor, the cost model and the stopping policy,
and differ only in how each run's stopping uniform is drawn and which interval is reported:

    rt.plan(task_ids, design="standard")    the default
        Independent uniforms, and Vedanti's interval mean +/- 1.96 sd / sqrt(n)
        (coverage/experiments.py). Proven: coverage/THEORY.md, Theorem 2a.
    rt.plan(task_ids, design="balanced")
        Uniforms dealt evenly within strata of runs with similar step-1 reach probability, every
        run of a stratum with the same chance to start (a whole number of 1/N slices), and the
        interval of balanced.proven_variance, which adds each started run's own estimate of the
        noise from its later steps. A narrower interval for the same tokens. Proven in
        predictor/THEORY_BALANCED.md, Theorem B4 (re-derived by a second reader; not peer reviewed).
    rt.plan(task_ids, design="balanced-unproven")
        The earlier balanced design, kept for comparison: every run keeps its own step-1 reach
        probability, and the interval is balanced.design_variance with the finite-population
        correction. Not proven, and slightly too narrow in general: the correction also shrinks
        the noise from the started runs' later steps (THEORY_BALANCED.md, Section 4).

Every run's estimate is exactly unbiased under all three (coverage/THEORY.md, Lemma 1), so the
score is unbiased under each; only the interval differs.

Either design runs with either set of models: `export.py runtime` saves one success model
(data/predictor/runtime/all), `export.py runtime --seeds 3` saves three trained with different
seeds (data/predictor/runtime/all_ens3), whose predictions are averaged. Both load the same way.

Agent calibration (optional). The models expect an agent like the training agents: their mean
step-0 prediction is about 0.6 whatever the agent. rt.calibrate(outcomes) returns a copy that
moves every success prediction by one logit shift, chosen so that the mean step-0 prediction on
those tasks equals the agent's solve rate on them. Use outcomes of earlier full runs of the same
agent (other tasks than the batch are fine) and calibrate before the batch starts: the shift is
then part of the predictor, so every run's estimate stays exactly unbiased. On Rishi's Qwen runs
(the v2 data of Nov 23) it cut compute from 84-171% to 47-69% of full runs, with coverage at
94-96% (predictor/tool_ab_check.py).
For a tool A/B test, give both arms the same shift (the baseline's) and the same seed, so their
step-0 predictions and stopping draws match.

What it does, per predictor/README.md:
  - f_k: the success prediction after k steps (gold LightGBM), moved by the calibration shift.
  - r_k: the expected tokens still to be spent (remaining-cost LightGBM), relative to the batch's
    mean at step 0.
  - The reach probability for the next step is min(previous, clip(kappa sqrt(f (1 - f) / r),
    floor, 1)): the learned-remaining-cost policy.
  - result() averages the randomized-truncation estimates (shortstop.rr_estimate) and gives the
    design's interval.

The models are trained on SWE-bench Verified agents. Task features (how often those agents solved
the task, the gold patch) exist for Verified tasks; for other tasks the predictions fall back to
average task difficulty and lose accuracy, but the estimate stays unbiased.
"""

from __future__ import annotations

import dataclasses
import json
import sys
from collections.abc import Mapping
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
from scipy.special import expit, logit
from scipy.stats import t as student_t

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO / "src"))
from balanced import (
    design_variance,
    equal_chance_uniforms,
    omega_hat,
    proven_variance,
    stratified_uniforms,
)
from crossfit_shift import MODEL_SCALE, crossfit_shifts, floored_variance, rescore
from step_features import RunFeatures, gold_info

from shortstop import rr_estimate

Z = 1.96  # the normal quantile of coverage/experiments.py
LO, HI = 1e-4, 1 - 1e-4  # success predictions are kept inside [LO, HI]


def as_dict(step) -> dict:
    return dataclasses.asdict(step) if dataclasses.is_dataclass(step) else dict(step)


def shift_probabilities(f, shift: float = 0.0, slope: float = 1.0):
    """Probabilities moved to expit(slope * logit(f) + shift), kept inside [LO, HI]."""
    f = np.clip(f, LO, HI)
    return np.clip(expit(slope * logit(f) + shift), LO, HI) if (shift or slope != 1.0) else f


def logit_shift(f0, outcomes) -> float:
    """The logit shift that brings the mean of the step-0 predictions f0 to the mean of the 0/1
    outcomes of the same runs. A record of all 0s or all 1s is pulled half a run inwards, so the
    shift stays finite."""
    f0, y = np.clip(np.asarray(f0, float), LO, HI), np.asarray(outcomes, float)
    if len(y) == 0 or len(y) != len(f0) or np.any((y < 0) | (y > 1)):
        raise ValueError("need at least one outcome, each 0 or 1, one per step-0 prediction")
    rate = float(np.clip(y.mean(), 0.5 / len(y), 1 - 0.5 / len(y)))
    return float(brentq(lambda d: expit(logit(f0) + d).mean() - rate, -30, 30))


def logit_line(f0, outcomes) -> tuple[float, float]:
    """(shift, slope) of the recalibration expit(slope * logit(f0) + shift), fitted to the 0/1
    outcomes of the same runs by maximum likelihood. The slope is kept in [0, 1]: it can make the
    predictions less confident (0 replaces them by one constant), never more. A slope below 1 is
    what a predictor needs on tasks unlike its training tasks, where its confidence is unearned.
    A record of all 0s or all 1s says nothing about the slope: it stays 1 and only the shift moves."""
    f0, y = np.clip(np.asarray(f0, float), LO, HI), np.asarray(outcomes, float)
    if len(y) == 0 or len(y) != len(f0) or np.any((y < 0) | (y > 1)):
        raise ValueError("need at least one outcome, each 0 or 1, one per step-0 prediction")
    if y.min() == y.max():
        return logit_shift(f0, y), 1.0
    z = logit(f0)

    def loss(p):
        q = np.clip(expit(p[1] * z + p[0]), 1e-12, 1 - 1e-12)
        return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))

    _, b = minimize(loss, [0.0, 1.0], method="L-BFGS-B", bounds=[(-30, 30), (0.0, 1.0)]).x
    return logit_shift(expit(b * z), y), float(b)  # the shift that matches the mean exactly


def gold_table(paths: list[str]) -> pd.DataFrame | None:
    """The gold patch tables named in meta.json; relative paths are read from the repo root, so
    the runtime loads the same way from any folder. A missing table is an error: without it every
    prediction would silently lose its task features."""
    files = [p if p.is_absolute() else REPO / p for p in map(Path, paths)]
    missing = [str(p) for p in files if not p.exists()]
    if missing:
        raise FileNotFoundError(f"gold patch table missing: {', '.join(missing)}. Make it with "
                                "step 1 of 'Run it' in predictor/README.md.")
    return pd.concat([pd.read_parquet(p) for p in files]).drop_duplicates("instance_id") if files else None


class Runtime:
    def __init__(self, success, cost: lgb.Booster, meta: dict, gold: dict, shift: float = 0.0,
                 slope: float = 1.0):
        """success: one LightGBM model, or a list of them whose predictions are averaged.
        shift, slope: every success prediction f becomes expit(slope * logit(f) + shift) (see
        calibrate)."""
        self.success_models = list(success) if isinstance(success, (list, tuple)) else [success]
        self.cost_model, self.meta, self.gold = cost, meta, gold
        self.shift, self.slope = float(shift), float(slope)

    @classmethod
    def load(cls, path: str | Path) -> Runtime:
        path = Path(path)
        meta = json.loads((path / "meta.json").read_text())
        table = gold_table(meta["gold_meta"])
        gold = gold_info(table) if table is not None else {}
        success = [lgb.Booster(model_file=str(path / f)) for f in meta.get("success_models", ["success.txt"])]
        return cls(success, lgb.Booster(model_file=str(path / "cost.txt")), meta, gold)

    def calibrate(self, outcomes: Mapping[str, float], slope: bool = False) -> Runtime:
        """A copy whose success predictions all move by one logit shift, chosen so that the mean
        step-0 prediction on these tasks equals the agent's solve rate on them. outcomes: task id
        -> 0 or 1, from earlier full runs of the same agent. With slope=True the logit is also
        scaled by a fitted slope in [0, 1] (logit_line), which shrinks predictions the outcomes
        show to be overconfident. Calibrate before the batch starts and keep both fixed during
        it; see the module docstring."""
        plain = type(self)(self.success_models, self.cost_model, self.meta, self.gold)
        f0 = [plain.predict(t, plain.tracker(t))[0] for t in outcomes]
        y = list(outcomes.values())
        shift, b = logit_line(f0, y) if slope else (logit_shift(f0, y), 1.0)
        return type(self)(self.success_models, self.cost_model, self.meta, self.gold, shift, b)

    def tracker(self, task_id: str) -> RunFeatures:
        return RunFeatures(self.gold.get(task_id.split("@")[0]))

    def _row(self, task_id: str, state: RunFeatures) -> pd.DataFrame:
        task = task_id.split("@")[0]
        row = state.row()
        row["task_rate"] = self.meta["task_rate"].get(task, self.meta["default_task_rate"])
        row["task_cost"] = self.meta["task_cost"].get(task, self.meta["default_task_cost"])
        return pd.DataFrame([row])

    def predict(self, task_id: str, state: RunFeatures) -> tuple[float, float]:
        """(success probability, expected remaining tokens) after the steps the tracker has seen."""
        x = self._row(task_id, state)
        xs = x[self.meta["success_features"]]
        f = float(np.mean([m.predict(xs)[0] for m in self.success_models]))
        r = float(np.expm1(self.cost_model.predict(x[self.meta["cost_features"]])[0]))
        return float(shift_probabilities(f, self.shift, self.slope)), max(r, 1.0)

    def predictor(self, task_id: str):
        """The shared shortstop.Predictor interface: steps so far -> P(success)."""
        def f(prefix) -> float:
            state = self.tracker(task_id)
            for step in prefix:
                state.update(as_dict(step))
            return self.predict(task_id, state)[0]
        return f

    def target(self, f: float, r_rel: float) -> float:
        """The policy at meta.json's floor and kappa (a plan uses its own: Plan.target)."""
        k, floor = self.meta["kappa"], self.meta["floor"]
        return float(np.clip(k * np.sqrt(f * (1 - f) / max(r_rel, 1e-6)), floor, 1.0))

    def kappa_for(self, floor: float) -> float:
        """kappa tuned for this reach floor: meta["kappa"] at meta["floor"], otherwise the table
        meta["kappa_by_floor"] that `export.py runtime --floor` writes."""
        if abs(floor - float(self.meta["floor"])) < 1e-12:
            return float(self.meta["kappa"])
        for key, kappa in self.meta.get("kappa_by_floor", {}).items():
            if abs(float(key) - floor) < 1e-12:
                return float(kappa)
        raise ValueError(f"no kappa tuned for floor {floor} in this runtime (floor {self.meta['floor']}, "
                         f"kappa_by_floor {sorted(self.meta.get('kappa_by_floor', {}))}): derive one with "
                         "`python predictor/export.py runtime --from <runtime folder> --floor ...`, or give kappa=")

    def floor_for(self, n_tasks: int) -> float:
        """The reach floor for a batch of n_tasks under meta["floor_rule"], a list of [most tasks,
        floor] written by `export.py runtime --floor-rule`: the floor of the first entry whose size
        is at least n_tasks, and meta["floor"] for larger batches or without a rule."""
        for size, floor in sorted(self.meta.get("floor_rule", [])):
            if n_tasks <= size:
                return float(floor)
        return float(self.meta["floor"])

    def plan(self, task_ids: list[str], seed: int = 0, design: str = "standard", *,
             floor: float | str | None = None, kappa: float | None = None, crossfit: bool = False,
             model_floor: float | bool = 0.0) -> Plan:
        """Plan a batch: design "standard" (independent stopping, proven interval), "balanced"
        (balanced stopping with equal chances, proven in THEORY_BALANCED.md) or
        "balanced-unproven" (the earlier balanced design). See the module docstring.

        floor: the reach floor p_min of this batch. None (the default) is meta["floor"], as before;
        a number is that floor, with the kappa tuned for it (kappa_for); "auto" applies
        meta["floor_rule"] to the batch size (floor_for). kappa overrides the tuned kappa.
        crossfit, model_floor: the balanced design's cross-fitted logit shift and scaled model floor
        (model_floor=True for c = 0.61, or c itself); both off by default."""
        if design not in DESIGNS:
            raise ValueError(f"design must be one of {sorted(DESIGNS)}, not {design!r}")
        if floor == "auto":
            floor = self.floor_for(len(task_ids))
        return DESIGNS[design](self, task_ids, np.random.default_rng(seed), floor=floor, kappa=kappa,
                               crossfit=crossfit, model_floor=model_floor)


class Run:
    def __init__(self, plan: Plan, task_id: str, u: float):
        self.plan, self.task_id, self.u = plan, task_id, u
        self.state = plan.rt.tracker(task_id)
        f0, _ = plan.step0[task_id]
        self.f = [f0]          # f_0 .. f_k
        self.reach: list[float] = []
        self.tokens = 0
        self.done = False
        self.finished = False

    def should_continue(self) -> bool:
        """Ask before every agent step. Asking again before that step is observed (a retry)
        returns the same answer without a new draw."""
        if self.done:
            return False
        if len(self.reach) == len(self.f):  # the step decided last has not been observed yet
            return True
        if not self.reach:
            p = self.plan.p1[self.task_id]  # the step-1 probability the plan was built with
        else:
            f, r = self.plan.rt.predict(self.task_id, self.state)
            p = min(self.reach[-1], self.plan.target(f, r / self.plan.scale))
        if self.u < p:
            self.reach.append(p)
            return True
        self.done = True
        return False

    def observe(self, step) -> None:
        """The step the harness just took, after should_continue() said True for it."""
        if self.done:
            raise RuntimeError(f"{self.task_id}: observe() after the run ended")
        if len(self.reach) != len(self.f):
            raise RuntimeError(f"{self.task_id}: call should_continue() before every step")
        step = as_dict(step)
        self.state.update(step)
        self.tokens += int(step["tokens_in"]) + int(step["tokens_out"])
        self.f.append(self.plan.rt.predict(self.task_id, self.state)[0])

    def finish(self, outcome: float, tokens: int = 0) -> None:
        """The benchmark's outcome for a run that ended by itself.

        After its last observed step (the agent submitted, or a limit was reached) the outcome
        replaces the prediction made after that step: f_T = Y. During a step that never completed
        (a context overflow, a crash) the attempted step reveals the outcome, so it is appended
        as one more step. tokens: any spent after the last observed step, such as a failed call.
        """
        if self.finished:
            raise RuntimeError(f"{self.task_id}: finish() was already called")
        if self.done:
            raise RuntimeError(f"{self.task_id}: the run was stopped early, so its outcome must not be used")
        if not self.reach:
            raise RuntimeError(f"{self.task_id}: call should_continue() before every step, including the first")
        if not 0 <= outcome <= 1:
            raise ValueError(f"{self.task_id}: the outcome must be between 0 and 1, not {outcome}")
        if len(self.reach) == len(self.f):  # the step decided last never completed
            self.f.append(float(outcome))
        else:
            self.f[-1] = float(outcome)
        self.tokens += int(tokens)
        self.done = self.finished = True

    def continue_probabilities(self) -> list[float]:
        """p_k = P_k / P_{k-1}: shortstop.rr_estimate takes the probability of continuing into
        step k given step k-1 was reached, while self.reach holds P_k = P(reach step k)."""
        P = self.reach
        return [P[0], *(P[k] / P[k - 1] for k in range(1, len(P)))] if P else []

    def estimate(self) -> float:
        return rr_estimate(self.f, self.continue_probabilities(), len(self.reach))


class Plan:
    """One evaluation batch. The designs below differ only in uniforms() and half_width() (and,
    for the balanced design's options, score())."""

    design = ""
    needs_every_task = False
    takes_recipe = False  # whether crossfit and model_floor apply (the balanced design)

    def __init__(self, rt: Runtime, task_ids: list[str], rng, floor: float | None = None,
                 kappa: float | None = None, crossfit: bool = False, model_floor: float | bool = 0.0):
        self.rt, self.task_ids = rt, list(task_ids)
        self.floor = float(rt.meta["floor"]) if floor is None else float(floor)
        if not 0 < self.floor <= 1:
            raise ValueError(f"the floor must be in (0, 1], not {self.floor}")
        self.kappa = rt.kappa_for(self.floor) if kappa is None else float(kappa)
        self.crossfit = bool(crossfit)
        self.model_scale = MODEL_SCALE if model_floor is True else float(model_floor or 0.0)
        if (self.crossfit or self.model_scale) and not self.takes_recipe:
            raise ValueError(f"crossfit and model_floor are options of design='balanced', not {self.design!r}")
        self.step0 = {t: rt.predict(t, rt.tracker(t)) for t in self.task_ids}
        self.scale = float(np.mean([r for _, r in self.step0.values()]))
        self.p1 = {t: self.target(f, r / self.scale) for t, (f, r) in self.step0.items()}
        self.u = dict(zip(self.task_ids, self.uniforms(rng)))
        self.runs: dict[str, Run] = {}

    def target(self, f: float, r_rel: float) -> float:
        """This batch's policy, clip(kappa sqrt(f (1 - f) / r), floor, 1) with the plan's floor and
        kappa; Runtime.target with the defaults."""
        return float(np.clip(self.kappa * np.sqrt(f * (1 - f) / max(r_rel, 1e-6)), self.floor, 1.0))

    def uniforms(self, rng) -> np.ndarray:
        """Each run's stopping uniform, in task order."""
        raise NotImplementedError

    def half_width(self, ids: list[str], runs: list[Run], est: np.ndarray) -> float:
        """Half-width of the 95% interval around the mean of the per-run estimates est."""
        raise NotImplementedError

    def check_complete(self) -> None:
        """The balanced designs' intervals are computed from the planned strata, so they need a run
        for every planned task; the standard design's interval holds for the runs present."""
        missing = [t for t in self.task_ids if t not in self.runs]
        if self.needs_every_task and missing:
            raise RuntimeError(f"the {self.design} design's interval is computed from the planned strata, but "
                               f"{len(missing)} planned task(s) have no run, e.g. {', '.join(missing[:3])}: "
                               "start every task, or use design='standard'")

    def start(self, task_id: str) -> Run:
        self.runs[task_id] = Run(self, task_id, float(self.u[task_id]))
        return self.runs[task_id]

    def result(self) -> dict:
        ids = [t for t in self.task_ids if t in self.runs]
        self.check_complete()
        runs = [self.runs[t] for t in ids]
        unended = [r.task_id for r in runs if not r.done]
        if unended:
            raise RuntimeError(f"{len(unended)} run(s) neither stopped nor finished, e.g. "
                               f"{', '.join(unended[:3])}: call finish(outcome) when a run ends")
        est, half, extra = self.score(ids, runs)
        score = float(est.mean())
        return {"design": self.design, "score": score, "interval": (score - half, score + half),
                "half_width": half, "tasks": len(runs), "runs_started": int(sum(len(r.reach) > 0 for r in runs)),
                "runs_finished": int(sum(r.finished for r in runs)), "tokens": int(sum(r.tokens for r in runs)),
                "shift": self.rt.shift, "slope": self.rt.slope, "floor": self.floor, "kappa": self.kappa,
                "crossfit": self.crossfit, "model_floor": self.model_scale, **extra}

    def score(self, ids: list[str], runs: list[Run]) -> tuple[np.ndarray, float, dict]:
        """The per-run estimates the score averages, the interval's half-width, and any extra
        fields of the result."""
        est = np.array([r.estimate() for r in runs])
        return est, self.half_width(ids, runs, est), {}


class StandardPlan(Plan):
    """Independent stopping uniforms and Vedanti's interval, mean +/- 1.96 sd / sqrt(n)
    (coverage/experiments.py, interval_stats), proven in coverage/THEORY.md, Theorem 2a."""

    design = "standard"

    def uniforms(self, rng) -> np.ndarray:
        return rng.random(len(self.task_ids))

    def half_width(self, ids: list[str], runs: list[Run], est: np.ndarray) -> float:
        return float(Z * est.std(ddof=1) / np.sqrt(len(est)))


class BalancedPlan(Plan):
    """Equal-chance strata: runs sorted by (P_1, f0) in strata of meta["block"] (the last one also
    takes the remainder), every run of a stratum with the same step-1 reach probability m / N and
    stopping uniforms dealt one per slice, so exactly m runs start. Interval: balanced.proven_variance,
    with each started run's own estimate of its later-step noise (predictor/THEORY_BALANCED.md,
    Theorem B4)."""

    design = "balanced"
    needs_every_task = True
    takes_recipe = True

    def uniforms(self, rng) -> np.ndarray:
        if len(self.task_ids) < 2:
            raise ValueError("the balanced designs need at least 2 tasks")
        p1 = np.array([self.p1[t] for t in self.task_ids])[None, :]
        f0 = np.array([self.step0[t][0] for t in self.task_ids])[None, :]
        u, strata, p_common = equal_chance_uniforms(p1, f0, self.rt.meta["block"], rng, self.floor)
        self.stratum = dict(zip(self.task_ids, strata[0]))
        # every run of a stratum gets the same chance to start; later steps are capped at it,
        # because each reach probability is at most the one before
        self.p1 = dict(zip(self.task_ids, p_common[0].tolist()))
        return u[0]

    def half_width(self, ids: list[str], runs: list[Run], est: np.ndarray) -> float:
        def row(values) -> np.ndarray:
            return np.asarray(values)[None, :]
        var, df = proven_variance(row(est), row([r.f[0] for r in runs]), row([len(r.reach) > 0 for r in runs]),
                                  row([self.stratum[t] for t in ids]), row([omega_hat(r.f, r.reach) for r in runs]),
                                  len(runs))
        return float(student_t.ppf(0.975, df[0]) * np.sqrt(var[0]))

    def score(self, ids: list[str], runs: list[Run]) -> tuple[np.ndarray, float, dict]:
        """With crossfit, each stratum's runs are re-scored with the predictor shifted by a logit
        shift fitted on the other strata's finished runs (crossfit_shift.py); with model_floor, each
        stratum's variance term is at least c sum (1 / P_1 - 1) g0 (1 - g0). See the module
        docstring. Without either, the plain estimates and balanced.proven_variance."""
        if not (self.crossfit or self.model_scale):
            return super().score(ids, runs)
        plain = np.array([r.estimate() for r in runs])
        stratum = np.array([self.stratum[t] for t in ids])
        extra = {}
        if self.crossfit:
            f0 = np.array([r.f[0] for r in runs])
            y = np.array([r.f[-1] if r.finished else 0.0 for r in runs])  # weight 0 if unknown
            w = np.array([1 / r.reach[-1] if r.finished else 0.0 for r in runs])
            shifts = crossfit_shifts(f0, y, w, stratum)
            moved = [rescore(r.f, r.reach, r.finished, a) for r, a in zip(runs, shifts)]
            est = np.array([e for _, e in moved])
            g0 = np.array([g[0] for g, _ in moved])
            omega = np.array([omega_hat(g, r.reach) for (g, _), r in zip(moved, runs)])
            strata = range(int(stratum.max()) + 1)
            extra = {"crossfit_shift": [float(shifts[stratum == h][0]) for h in strata],
                     "uncalibrated_score": float(plain.mean())}
        else:
            est, g0 = plain, np.array([r.f[0] for r in runs])
            omega = np.array([omega_hat(r.f, r.reach) for r in runs])
        started = np.array([len(r.reach) > 0 for r in runs])
        args = [x[None, :] for x in (est, g0, started, stratum, omega)]
        if self.model_scale:
            p1 = np.array([self.p1[t] for t in ids])[None, :]
            var, df = floored_variance(*args, p1, self.model_scale)
        else:
            var, df = proven_variance(*args, len(runs))
        return est, float(student_t.ppf(0.975, df[0]) * np.sqrt(var[0])), extra


class UnprovenBalancedPlan(Plan):
    """The earlier balanced design, kept for comparison: stopping uniforms spread evenly within
    strata of meta["block"] runs sorted by (P_1, f0), each run keeping its own P_1, and the
    design-based interval of balanced.design_variance with the finite-population correction.
    Not proven: that interval is slightly too narrow in general (THEORY_BALANCED.md, Section 4)."""

    design = "balanced-unproven"
    needs_every_task = True

    def uniforms(self, rng) -> np.ndarray:
        p1 = np.array([self.p1[t] for t in self.task_ids])[None, :]
        f0 = np.array([self.step0[t][0] for t in self.task_ids])[None, :]
        u, strata = stratified_uniforms(p1, f0, self.rt.meta["block"], rng)
        self.stratum = dict(zip(self.task_ids, strata[0]))
        return u[0]

    def half_width(self, ids: list[str], runs: list[Run], est: np.ndarray) -> float:
        def row(values) -> np.ndarray:
            return np.asarray(values)[None, :]
        _, var, df = design_variance(row(est), row([r.f[0] for r in runs]), row([self.p1[t] for t in ids]),
                                     row([len(r.reach) > 0 for r in runs]), row([self.stratum[t] for t in ids]),
                                     len(runs))
        return float(student_t.ppf(0.975, df[0]) * np.sqrt(var[0]))


DESIGNS = {"standard": StandardPlan, "balanced": BalancedPlan, "balanced-unproven": UnprovenBalancedPlan}
