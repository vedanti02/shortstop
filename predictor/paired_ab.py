"""Can early stopping support A/B decisions? A replay study of paired comparisons.

    python -I predictor/paired_ab.py qwen       # Rishi's tool A/B: 3 tool changes and a rerun
    python -I predictor/paired_ab.py verified --no-bootstrap --replicates 500   # 37 agents' pairs
    python -I predictor/paired_ab.py summary    # the tables of results/paired_ab.md
    python -I predictor/paired_ab.py started    # coverage against tasks started in both arms

An A/B test asks whether a change (a tool, a prompt, a scaffold version) moves an agent's solve
rate. Both arms run the same tasks, and the answer is the paired difference: the variant's score
minus the baseline's, with a 95% interval. This script replays logged full runs to measure, for
each way of running the two arms, how often that interval contains the true difference
(coverage), how often it excludes 0 when the arms are equal (false positives), how often it
excludes 0 when they differ by 2, 5 or 10 points (power), and the tokens spent.

Worlds. A world is a population of tasks, each with one logged run per arm; a simulated
evaluation draws n tasks from it with replacement (as in balanced.py), and the true difference is
the population's mean difference.
    natural       the logged pair as it is: the Qwen baseline against each tool change and against
                  a second full run of the baseline (data/probes), or two Verified agents whose
                  solve rates on the 500 tasks differ by about 0, 2, 5 or 10 points (the baseline
                  is the one submitted first), or the eight same-model pairs of paired_check.py
    symmetrized   every task twice, once with the arms swapped: the true difference is exactly 0,
                  and each task keeps both runs, so the arms disagree as often as they really do
                  (the four Qwen pairs and the eight same-model Verified pairs)
    tilted        the symmetrized world with tasks reweighted by exp(t D), D the task's full-run
                  difference in {-1, 0, 1}, so that the variant wins more of the tasks the arms
                  disagree on and the true difference is 2, 5 or 10 points

Predictions are what the runtime would use in a live A/B test: one step-0 prediction for both arms
(it only sees the task), the cost-aware stopping policy with the runtime's kappa and floor, and
one calibration shift for both arms, from the baseline arm's outcomes. The shift is cross-fitted:
each half of the tasks gets the shift the baseline's runs on the other half give. Qwen runs are
predicted by data/predictor/runtime/all (cached in data/predictor/paired_ab/); Verified runs use
the held-out predictions of cost_aware_inputs.pkl, with the variant's step-0 prediction replaced
by the baseline's.

Designs, all on the same simulated batches:
    full runs             both arms finish every task
    subset                both arms finish a random m of the n tasks, m matched to the tokens of
                          the standard design with shared draws. This is also paired PPI++ with
                          uniform sampling: both arms share one step-0 prediction, so the
                          prediction term of PPI++ cancels in the difference
    stratified PPI++      the same with 5 strata of the step-0 prediction and proportional
                          allocation (Fisch et al., 2024), again without a prediction term
    standard, shared      the runtime's standard design in both arms, with one stopping uniform per
                          task shared by the arms (the live plug-in with one seed)
    standard, independent each arm draws its own uniforms
    balanced, shared      the runtime's balanced design (equal-chance strata of 50) in both arms,
                          with the same draws (the same seed: the strata are the same, because
                          the step-0 prediction is)
    balanced, independent each arm its own draws

Why the difference is harder than one arm: with shared draws and a shared step-0 prediction, a
task that does not start contributes exactly 0 to the difference, whatever f0 is. The first-stage
noise is (1 - P_1) / P_1 (Y_B - Y_A)^2 per task: it depends on how often the arms disagree, not on
how good f0 is, so the predictor's main lever for one arm cancels in the difference.

Intervals for the difference, from the per-task differences of a batch:
    normal          mean +/- 1.96 sd / sqrt(n), what live_monitor.py reports
    t               Student t with n - 1 degrees of freedom
    t, nonzero df   Student t with (number of nonzero differences - 1) degrees of freedom
    pseudo-pair     the normal interval with two pseudo-tasks added to the spread, one win and one
                    loss, each the size of a disagreeing task that started at the batch's mean
                    chance of starting (+/- 1 / mean P_1; +/- 1 for full runs): the analogue of
                    the Bonett-Price adjustment, against batches in which no disagreeing task
                    started
    percentile      bootstrap over the tasks (999 resamples)
    bootstrap-t     studentized bootstrap over the tasks (999 resamples)
    Bonett-Price    full runs and subsets only: the adjusted Wald interval for paired
                    proportions, (b - c) / (m + 2) with one pseudo-count in each discordant cell
    design-based    the balanced designs and stratified PPI++: their own variance with t on the
                    design's degrees of freedom ("design-based, normal": with 1.96). For balanced
                    draws it is balanced.proven_variance with its task-sampling term
                    theta (1 - theta) / n replaced by an unbiased estimate of Var(Y_B - Y_A) / n:
                    with shared draws applied to each task's merged run (merged_runs), with
                    independent draws as the sum of the two arms' design terms; for stratified
                    PPI++ it is task sampling plus the stratified design's variance

Metrics per world, batch size, design and interval: coverage of the true difference (and of the
batch's own full-run difference), the share of intervals that exclude 0 (false positives when the
difference is 0, power otherwise, split by sign), half-width, tokens as a share of both arms' full
runs, and compute: variance x tokens relative to full runs on all n tasks, from the actual spread
of the estimates and from the reported width.

Output: predictor/results/paired_ab_{qwen,verified}.csv (one row per world, n, design and
interval), predictor/results/paired_ab_{qwen,verified}_worlds.csv (the worlds).
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from dataclasses import dataclass, replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from scipy.stats import t as student_t

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "coverage"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "src"))
import stopping
from balanced import (
    FLOOR,
    equal_chance_draws,
    equal_chance_uniforms,
    later_step_table,
    proven_variance,
    reach_for,
)
from experiments import pad_runs

Z = 1.96
LO, HI = 1e-4, 1 - 1e-4  # success predictions are kept inside [LO, HI], as in runtime.py
RESULTS = HERE / "results"
RUNTIME = REPO / "data" / "predictor" / "runtime" / "all"
CACHE = REPO / "data" / "predictor" / "paired_ab"
QWEN_RUNS = {"baseline": "data/tool_ab/qwen-baseline.jsonl",
             "descriptions": "data/tool_ab/qwen-descriptions.jsonl",
             "search": "data/tool_ab/qwen-search.jsonl",
             "compressed": "data/tool_ab/qwen-compressed.jsonl",
             "baseline rerun": "data/probes/qwen-baseline.jsonl"}
TARGETS = (0.02, 0.05, 0.10)  # the tilted worlds' true differences
BINS = {0.0: (0.0, 0.0041), 0.02: (0.0159, 0.0241), 0.05: (0.0439, 0.0561), 0.10: (0.0899, 0.1101)}
STRATA = 5  # stratified PPI++
B_BOOT = 999


# --- one arm's runs and a world of task pairs ------------------------------------------------


@dataclass
class Arm:
    """One arm's runs, one row per task of a world, under the runtime's stopping policy."""

    F: np.ndarray      # (N, T + 1) prediction after k steps; from the run's end on, the outcome
    cost: np.ndarray   # (N, T) tokens of step k + 1, 0 after the run's end
    reach: np.ndarray  # (N, T) chance to reach step k
    table: np.ndarray  # (N, T + 1) estimate of a run stopped after s steps
    paid: np.ndarray   # (N, T + 1) tokens spent by a run stopped after s steps
    r_rel: np.ndarray | None = None  # (N, T) predicted tokens to go, relative to the batch at step 0

    @classmethod
    def build(cls, F: np.ndarray, cost: np.ndarray, r_rel: np.ndarray, kappa: float) -> Arm:
        """The learned-remaining-cost policy of runtime.py: P_k = min over earlier steps of
        clip(kappa sqrt(f (1 - f) / r), floor, 1), r the predicted tokens to go relative to the
        batch's mean at step 0. The first step's chance comes from the step-0 prediction alone,
        as live (balanced.reach_for gives a step that cost no tokens chance 1; 2 of the 786,050
        Verified steps did, both a first step), so arms sharing f0 and r0 share P_1."""
        reach = reach_for(F, cost, r_rel, "cost-aware", kappa)
        f0 = np.clip(F[:, 0], LO, HI)
        reach[:, 0] = np.clip(kappa * np.sqrt(f0 * (1 - f0) / r_rel[:, 0]), FLOOR, 1.0)
        reach = np.minimum.accumulate(reach, axis=1)
        paid = np.concatenate([np.zeros((len(F), 1)), np.cumsum(cost, axis=1)], axis=1)
        return cls(F, cost, reach, stopping.estimate_table(F, reach), paid, r_rel)

    @property
    def y(self) -> np.ndarray:
        return self.F[:, -1]

    @property
    def full(self) -> np.ndarray:
        return self.paid[:, -1]

    def stacked(self, other: Arm) -> Arm:
        fields = ["F", "cost", "reach", "table", "paid"]
        if self.r_rel is not None and other.r_rel is not None:
            fields.append("r_rel")
        return Arm(*(np.concatenate([getattr(self, f), getattr(other, f)]) for f in fields))


@dataclass
class World:
    """Tasks with one run per arm (row i of a and of b is the same task), and the chance of
    drawing each row into a batch."""

    dataset: str
    pair: str
    kind: str      # natural, symmetrized or tilted
    a: Arm         # the baseline
    b: Arm         # the variant
    w: np.ndarray

    @property
    def d(self) -> np.ndarray:
        """Full-run difference per task, variant minus baseline."""
        return self.b.y - self.a.y

    @property
    def delta(self) -> float:
        return float(self.w @ self.d)

    @property
    def var_d(self) -> float:
        return float(self.w @ (self.d - self.delta) ** 2)

    def describe(self) -> dict:
        d, w = self.d, self.w
        return {"dataset": self.dataset, "pair": self.pair, "kind": self.kind, "rows": len(w),
                "delta": self.delta, "var_d": self.var_d, "disagree": float(w @ (d != 0)),
                "wins": float(w @ (d > 0)), "losses": float(w @ (d < 0)),
                "rate_baseline": float(w @ self.a.y), "rate_variant": float(w @ self.b.y),
                "var_baseline": float(w @ (self.a.y - w @ self.a.y) ** 2),
                "var_variant": float(w @ (self.b.y - w @ self.b.y) ** 2),
                "mean_p1": float(w @ self.a.reach[:, 0])}


def symmetrized(world: World) -> World:
    """Every task twice, once with the arms swapped: the true difference is exactly 0."""
    return World(world.dataset, world.pair, "symmetrized", world.a.stacked(world.b),
                 world.b.stacked(world.a), np.concatenate([world.w, world.w]) / 2)


def tilted(world: World, target: float) -> World:
    """Rows reweighted by exp(t D) so that the true difference is `target`: the variant wins more
    of the tasks the arms disagree on, and nothing else changes."""
    d = world.d

    def gap(t: float) -> float:
        w = world.w * np.exp(t * d)
        return float(w @ d / w.sum()) - target

    w = world.w * np.exp(brentq(gap, -30, 30) * d)
    return replace(world, kind="tilted", w=w / w.sum())


# --- building worlds from prediction rows ----------------------------------------------------


def pad(g: pd.DataFrame, col: str, fill: float) -> np.ndarray:
    """One column per step, tasks in sorted order (cost_aware.pad, not imported)."""
    runs = [x.sort_values("k")[col].to_numpy() for _, x in g.groupby("task_id", sort=True)]
    out = np.full((len(runs), max(len(r) for r in runs)), fill)
    for i, r in enumerate(runs):
        out[i, : len(r)] = r
    return out


def widen(x: np.ndarray, T: int, last: bool, fill: float = 0.0) -> np.ndarray:
    """Columns added up to T: copies of the last column (last=True) or `fill`."""
    extra = T - x.shape[1]
    if extra <= 0:
        return x
    tail = np.repeat(x[:, -1:], extra, axis=1) if last else np.full((len(x), extra), fill)
    return np.concatenate([x, tail], axis=1)


def crossfit_shifts(step0: pd.DataFrame, seed: int = 0) -> pd.Series:
    """Per task, the logit shift (runtime.logit_shift) that the baseline's runs on the other half
    of the tasks give; step0 has columns task_id, f and outcome."""
    from runtime import logit_shift

    s = step0.set_index("task_id").sort_index()
    tasks = s.index.to_numpy()
    first = np.isin(tasks, np.random.default_rng(seed).permutation(tasks)[: len(tasks) // 2])
    d_first = logit_shift(s["f"][~first], s["outcome"][~first])  # for the first half
    d_second = logit_shift(s["f"][first], s["outcome"][first])
    return pd.Series(np.where(first, d_first, d_second), index=tasks)


def pair_world(dataset: str, pair: str, rows_a: pd.DataFrame, rows_b: pd.DataFrame,
               shifts: pd.Series, kappa: float) -> World:
    """A natural world from two arms' prediction rows (task_id, k, f, r_hat, next_cost, outcome)
    on the tasks both ran. Both arms get the baseline's step-0 prediction and remaining cost and
    every prediction moves by the task's calibration shift, as runtime.py does in an A/B test."""
    tasks = sorted(set(rows_a["task_id"]) & set(rows_b["task_id"]))
    ra = rows_a[rows_a["task_id"].isin(tasks)].copy()
    rb = rows_b[rows_b["task_id"].isin(tasks)].copy()
    first = ra[ra["k"] == 0].set_index("task_id")
    k0 = rb["k"] == 0
    for col in ["f", "r_hat"]:
        rb.loc[k0, col] = rb.loc[k0, "task_id"].map(first[col]).to_numpy()
    arrays = []
    for r in (ra, rb):
        f = np.clip(r["f"].to_numpy(float), LO, HI)
        r["f"] = np.clip(expit(logit(f) + r["task_id"].map(shifts).to_numpy(float)), LO, HI)
        F, cost = pad_runs(r)
        arrays.append((F, cost, pad(r, "r_hat", 1.0)))
    T = max(cost.shape[1] for _, cost, _ in arrays)
    scale = arrays[0][2][:, 0].mean()  # the batch's mean remaining cost at step 0
    arms = [Arm.build(widen(F, T + 1, True), widen(cost, T, False), widen(r, T, False, 1.0) / scale,
                      kappa) for F, cost, r in arrays]
    assert np.allclose(arms[0].reach[:, 0], arms[1].reach[:, 0]), "the arms must share P_1"
    return World(dataset, pair, "natural", *arms, np.full(len(tasks), 1 / len(tasks)))


def runtime_settings() -> dict:
    meta = json.loads((RUNTIME / "meta.json").read_text())
    if abs(meta["floor"] - FLOOR) > 1e-12:
        raise SystemExit(f"runtime floor {meta['floor']} differs from balanced.FLOOR {FLOOR}")
    return {"kappa": float(meta["kappa"]), "block": int(meta["block"])}


def qwen_predictions() -> pd.DataFrame:
    """Rows (arm, task_id, k, f, r_hat, next_cost, outcome) for every step prefix of the five Qwen
    runs, predicted as runtime.py predicts them live (before any shift). Cached."""
    path = CACHE / "qwen_predictions.pkl"
    if path.exists():
        return pd.read_pickle(path)
    from runtime import Runtime, as_dict

    from shortstop import load_trajectories

    rt = Runtime.load(RUNTIME)
    rows, logged = [], {}
    for arm, file in QWEN_RUNS.items():
        for (task, _), steps in sorted(load_trajectories(REPO / file).items()):
            logged[arm, task] = steps
            state = rt.tracker(task)
            for step in steps:
                s = as_dict(step)
                rows.append({**state.row(), "arm": arm, "task_id": task, "outcome": s["outcome"],
                             "next_cost": s["tokens_in"] + s["tokens_out"]})
                state.update(s)
    x = pd.DataFrame(rows)
    x["task_rate"] = x["task_id"].map(rt.meta["task_rate"]).fillna(rt.meta["default_task_rate"])
    x["task_cost"] = x["task_id"].map(rt.meta["task_cost"]).fillna(rt.meta["default_task_cost"])
    f = np.mean([m.predict(x[rt.meta["success_features"]]) for m in rt.success_models], axis=0)
    x["f"] = np.clip(f, LO, HI)
    x["r_hat"] = np.maximum(np.expm1(rt.cost_model.predict(x[rt.meta["cost_features"]])), 1.0)
    out = x[["arm", "task_id", "k", "f", "r_hat", "next_cost", "outcome"]].copy()
    if not set(out["outcome"]) <= {0, 1}:
        raise SystemExit("every Qwen run must be a full run with outcome 0 or 1")
    worst = 0.0  # the batched predictions must be the runtime's, step by step
    checks = [("baseline", out["task_id"].iloc[0]), ("baseline rerun", out["task_id"].iloc[-1])]
    for arm, task in checks:
        mine = out[(out["arm"] == arm) & (out["task_id"] == task)].sort_values("k")
        state = rt.tracker(task)
        for step, (f_k, r_k) in zip(logged[arm, task], mine[["f", "r_hat"]].to_numpy()):
            f_live, r_live = rt.predict(task, state)
            worst = max(worst, abs(f_k - f_live), abs(r_k - r_live) / r_live)
            state.update(as_dict(step))
    if worst > 1e-9:
        raise SystemExit(f"batched predictions differ from Runtime.predict by {worst:.1e}")
    CACHE.mkdir(parents=True, exist_ok=True)
    out.to_pickle(path)
    return out


def qwen_worlds(kappa: float) -> list[World]:
    rows = qwen_predictions()
    base = rows[rows["arm"] == "baseline"]
    shifts = crossfit_shifts(base[base["k"] == 0])
    worlds = []
    for arm in ["descriptions", "search", "compressed", "baseline rerun"]:
        variant = rows[rows["arm"] == arm]
        nat = pair_world("qwen", f"baseline vs {arm}", base, variant, shifts, kappa)
        sym = symmetrized(nat)
        worlds += [nat, sym, *(tilted(sym, t) for t in TARGETS)]
    return worlds


def verified_pairs(inputs: pd.DataFrame, per_bin: int, seed: int = 0) -> pd.DataFrame:
    """Pairs of the 37 agents (baseline = the one submitted first), up to per_bin at random from
    each bin of true difference, and the same-model pairs of paired_check.py."""
    from paired_check import PAIRS

    y = inputs[inputs["k"] == 0].pivot(index="task_id", columns="agent", values="outcome")
    agents = sorted(y.columns)  # names start with the submission date
    rows = [{"baseline": a, "variant": b, "delta": float((y[b] - y[a]).mean())}
            for a, b in itertools.combinations(agents, 2)]
    pairs = pd.DataFrame(rows)
    rng = np.random.default_rng(seed)
    chosen = []
    for target, (lo, hi) in BINS.items():
        cand = pairs[pairs["delta"].abs().between(lo, hi)]
        take = cand.iloc[np.sort(rng.permutation(len(cand))[:per_bin])]
        chosen.append(take.assign(group=f"|delta| ~ {target:.0%}"))
    find = {s: next(a for a in agents if a.endswith(s)) for _, r, v in PAIRS for s in (r, v)}
    same = [{"baseline": find[r], "variant": find[v], "group": "same model", "label": label}
            for label, r, v in PAIRS]
    same = pd.DataFrame(same)
    same["delta"] = [float((y[b] - y[a]).mean()) for a, b in zip(same["baseline"], same["variant"])]
    return pd.concat([*chosen, same], ignore_index=True)


def verified_worlds(kappa: float, per_bin: int) -> list[World]:
    inputs = pd.read_pickle(REPO / "data" / "predictor" / "cost_aware_inputs.pkl")
    cols = ["task_id", "k", "f", "r_hat", "next_cost", "outcome"]
    pairs = verified_pairs(inputs, per_bin)
    used = set(pairs["baseline"]) | set(pairs["variant"])
    rows = {a: g[cols] for a, g in inputs[inputs["agent"].isin(used)].groupby("agent")}
    worlds = []
    for p in pairs.itertuples():
        base = rows[p.baseline]
        shifts = crossfit_shifts(base[base["k"] == 0])
        name = f"{short(p.baseline)} vs {short(p.variant)}"
        nat = pair_world("verified", name, base, rows[p.variant], shifts, kappa)
        nat.kind = "natural, " + p.group
        worlds.append(nat)
        if p.group == "same model":
            sym = symmetrized(nat)
            worlds += [sym, *(tilted(sym, t) for t in TARGETS)]
    return worlds


def short(agent: str) -> str:
    """'20250807_mini-v1.7.0_gpt-5-mini' -> 'gpt-5-mini (v1.7.0)'."""
    _, version, model = agent.split("_", 2)
    return f"{model} ({version.removeprefix('mini-')})"


# --- the designs -----------------------------------------------------------------------------


@dataclass
class Draws:
    """One design's result on R batches: per-task differences (R, n) or an estimate with its own
    variance, tokens as a share of both arms' full runs (R,), and the pseudo-pair's squared size."""

    values: np.ndarray | None
    tokens: np.ndarray
    c2: np.ndarray | float = 1.0
    estimate: np.ndarray | None = None
    variance: np.ndarray | None = None
    df: np.ndarray | None = None
    est_a: np.ndarray | None = None  # each arm's estimate, (R, n), for its own compute
    est_b: np.ndarray | None = None
    paid_a: np.ndarray | None = None
    paid_b: np.ndarray | None = None
    started: np.ndarray | None = None  # (R, n): the run started in either arm


def stop_draws(arm: Arm, idx: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Standard design: estimates and tokens for the batches idx with stopping uniforms u."""
    est, paid = np.empty(idx.shape), np.empty(idx.shape)
    for s in range(0, len(idx), 50):  # chunks bound memory
        ii = idx[s:s + 50]
        steps = stopping.sample_stop_steps(arm.reach[ii], u[s:s + 50])
        est[s:s + 50], paid[s:s + 50] = arm.table[ii, steps], arm.paid[ii, steps]
    return est, paid


def standard(world: World, idx: np.ndarray, shared: bool, seed: int) -> Draws:
    """The runtime's standard design in both arms, with shared or independent uniforms. The tasks
    of a batch are independent, so the per-task intervals are its own."""
    full = (world.a.full + world.b.full)[idx].sum(axis=1)
    rng = np.random.default_rng([seed, 1])
    u_a = rng.random(idx.shape)
    u_b = u_a if shared else rng.random(idx.shape)
    (est_a, paid_a), (est_b, paid_b) = stop_draws(world.a, idx, u_a), stop_draws(world.b, idx, u_b)
    started = (u_a < world.a.reach[idx, 0]) | (u_b < world.b.reach[idx, 0])
    c2 = 1 / world.a.reach[idx, 0].mean(axis=1) ** 2
    return Draws(est_b - est_a, (paid_a + paid_b).sum(axis=1) / full, c2, est_a=est_a,
                 est_b=est_b, paid_a=paid_a, paid_b=paid_b, started=started)


def merged_runs(fa: np.ndarray, fb: np.ndarray, ta: np.ndarray, tb: np.ndarray,
                u: np.ndarray) -> tuple[np.ndarray, ...]:
    """Two arms' runs of one task with one shared uniform u, as a single run.

    fa, fb (M, T + 1): predictions then outcome; ta, tb (M, T): reach probabilities. Arm X reaches
    its step k iff u < P^X_k, so the difference of the arms' estimates is the randomized-truncation
    estimate of one merged run: both arms' steps sorted by reach probability (largest first, which
    keeps each arm's own order), increments f^B_k - f^B_{k-1} and -(f^A_k - f^A_{k-1}), running
    value S_j (S_0 = f^B_0 - f^A_0, S_end = Y_B - Y_A) and reach t_j. Given both runs, this is a
    fixed path with non-increasing reach, so balanced.later_step_table is Lemma B2's later-step
    noise estimate for the difference, and the same estimate applied to S^2 is unbiased for
    (Y_B - Y_A)^2. Returns, at the merged stop u: the estimate, omega_hat and that estimate of D^2.
    """
    t = np.concatenate([ta, tb], axis=1)
    a = np.concatenate([-np.diff(fa, axis=1), np.diff(fb, axis=1)], axis=1)
    order = np.argsort(-t, axis=1, kind="stable")
    t, a = np.take_along_axis(t, order, axis=1), np.take_along_axis(a, order, axis=1)
    s0 = fb[:, :1] - fa[:, :1]
    S = np.concatenate([s0, s0 + np.cumsum(a, axis=1)], axis=1)
    k, rows = (t > u[:, None]).sum(axis=1), np.arange(len(t))
    return (stopping.estimate_table(S, t)[rows, k], later_step_table(S, t)[rows, k],
            stopping.estimate_table(S**2, t)[rows, k])


def without_task_term(var: np.ndarray, est: np.ndarray, n: int) -> np.ndarray:
    """balanced.proven_variance minus its task-sampling term theta (1 - theta) / n: the variance
    the stopping draws add, given the batch."""
    theta = np.clip(est.mean(axis=1), 0, 1)
    return var - theta * (1 - theta) / n


def balanced_shared(world: World, idx: np.ndarray, seed: int, block: int) -> Draws:
    """The runtime's balanced design in both arms with the same draws (one seed): the arms share
    the step-0 prediction and P_1, so they get the same strata and the same uniforms, and the same
    m_h runs start in each stratum. Design-based variance of the difference: proven_variance on
    the merged runs (merged_runs), whose step-0 values cancel, with the task-sampling term
    theta (1 - theta) / n replaced by (mean D2_hat - mean^2) / n, D2_hat the merged runs' unbiased
    estimates of (Y_B - Y_A)^2."""
    R, n = idx.shape
    A, B = world.a, world.b
    rng = np.random.default_rng([seed, 2])
    keys = ["est_a", "est_b", "paid_a", "paid_b", "omega", "d2"]
    out = {key: np.zeros((R, n)) for key in keys}
    strata, started = np.zeros((R, n), dtype=int), np.zeros((R, n), dtype=bool)
    for s in range(0, R, 25):  # chunks bound memory
        ii = idx[s:s + 25]
        r = len(ii)
        rows = slice(s, s + r)
        u, st, p_common = equal_chance_uniforms(A.reach[ii, 0], A.F[ii, 0], block, rng)
        strata[rows], started[rows] = st, u < p_common
        caps = []
        for arm, key in [(A, "a"), (B, "b")]:
            reach = np.minimum(arm.reach[ii], p_common[..., None])
            reach[..., 0] = p_common
            steps = stopping.sample_stop_steps(reach, u)
            table = stopping.estimate_table(arm.F[ii].reshape(r * n, -1), reach.reshape(r * n, -1))
            out[f"est_{key}"][rows] = table[np.arange(r * n), steps.reshape(-1)].reshape(r, n)
            out[f"paid_{key}"][rows] = arm.paid[ii, steps]
            caps.append(reach)
        go = started[rows]
        est, omega, d2 = merged_runs(A.F[ii][go], B.F[ii][go], caps[0][go], caps[1][go], u[go])
        if not np.allclose(est, (out["est_b"][rows] - out["est_a"][rows])[go]):
            raise AssertionError("the merged run must reproduce the difference of the estimates")
        out["omega"][rows][go], out["d2"][rows][go] = omega, d2
    diff = out["est_b"] - out["est_a"]
    var, df = proven_variance(diff, np.zeros_like(diff), started, strata, out["omega"], n)
    v_d = np.maximum(out["d2"].mean(axis=1) - diff.mean(axis=1) ** 2, 0.0)
    full = (A.full + B.full)[idx].sum(axis=1)
    return Draws(diff, (out["paid_a"] + out["paid_b"]).sum(axis=1) / full,
                 1 / started.mean(axis=1) ** 2, variance=v_d / n + without_task_term(var, diff, n),
                 df=df, est_a=out["est_a"], est_b=out["est_b"], paid_a=out["paid_a"],
                 paid_b=out["paid_b"], started=started)


def balanced_independent(world: World, idx: np.ndarray, seed: int, block: int) -> Draws:
    """The runtime's balanced design in each arm with its own draws. Design-based variance: each
    arm's proven_variance without its task-sampling term, plus (mean D2_hat - mean^2) / n with
    D2_hat = Y_A_hat + Y_B_hat - 2 Y_A_hat Y_B_hat, unbiased for (Y_B - Y_A)^2 because the arms'
    draws are independent; t on the smaller of the two arms' degrees of freedom."""
    n = idx.shape[1]
    A, B = world.a, world.b
    est, paid, var, dfs, starts = [], [], [], [], []
    for arm, stream in [(A, 2), (B, 3)]:
        e, p, omega, st, steps = equal_chance_draws(arm.F, arm.reach, block, idx, arm.paid,
                                                    np.random.default_rng([seed, stream]))
        v, df = proven_variance(e, arm.F[idx, 0], steps >= 1, st, omega, n)
        est.append(e)
        paid.append(p)
        var.append(without_task_term(v, e, n))
        dfs.append(df)
        starts.append(steps >= 1)
    diff = est[1] - est[0]
    d2 = est[0] + est[1] - 2 * est[0] * est[1]
    v_d = np.maximum(d2.mean(axis=1) - diff.mean(axis=1) ** 2, 0.0)
    full = (A.full + B.full)[idx].sum(axis=1)
    return Draws(diff, (paid[0] + paid[1]).sum(axis=1) / full, 1 / starts[0].mean(axis=1) ** 2,
                 variance=v_d / n + var[0] + var[1], df=np.minimum(dfs[0], dfs[1]), est_a=est[0],
                 est_b=est[1], paid_a=paid[0], paid_b=paid[1], started=starts[0] | starts[1])


def subset(world: World, idx: np.ndarray, q: float) -> Draws:
    """Both arms finish the first m = round(q n) tasks of each batch: a uniform subsample, since
    a batch's tasks are drawn independently."""
    n = idx.shape[1]
    m = int(min(n, max(2, round(q * n))))
    full = (world.a.full + world.b.full)[idx]
    return Draws(world.d[idx][:, :m], full[:, :m].sum(axis=1) / full.sum(axis=1))


def stratified_ppi(world: World, idx: np.ndarray, q: float, rng) -> Draws:
    """Paired stratified PPI++: in each of STRATA strata of the step-0 prediction (quantiles of the
    batch), both arms finish max(2, round(q N_h)) random tasks. Both arms share the prediction, so
    PPI++'s prediction term (lambda times the predicted difference, here 0) drops out and the
    estimate is the stratified mean of the finished tasks' differences. Variance: task sampling,
    (sum_h N_h / n mean_h(D^2) - estimate^2) / n, plus the stratified design's
    sum_h (N_h / n)^2 (1 - m_h / N_h) s_h^2 / m_h, as coverage/literature_baselines.py."""
    R, n = idx.shape
    d, full = world.d[idx], (world.a.full + world.b.full)[idx]
    order = np.argsort(world.a.F[idx, 0], axis=1, kind="stable")
    bounds = [h * n // STRATA for h in range(STRATA + 1)]
    est, second, design, tokens = np.zeros(R), np.zeros(R), np.zeros(R), np.zeros(R)
    df = 0
    for h in range(STRATA):
        cols = order[:, bounds[h]:bounds[h + 1]]
        size = cols.shape[1]
        if size == 0:
            continue
        m = int(min(size, max(2, round(q * size))))
        dh, th = np.take_along_axis(d, cols, 1), np.take_along_axis(full, cols, 1)
        lab = rng.random(dh.shape).argsort(axis=1).argsort(axis=1) < m
        mean = np.where(lab, dh, 0.0).sum(axis=1) / m
        s2 = np.where(lab, (dh - mean[:, None]) ** 2, 0.0).sum(axis=1) / max(m - 1, 1)
        est += size / n * mean
        second += size / n * np.where(lab, dh**2, 0.0).sum(axis=1) / m
        design += (size / n) ** 2 * (1 - m / size) * s2 / m
        tokens += np.where(lab, th, 0.0).sum(axis=1)
        df += m - 1
    variance = np.maximum(second - est**2, 0.0) / n + design
    return Draws(None, tokens / full.sum(axis=1), estimate=est, variance=variance,
                 df=np.full(R, max(df, 1), dtype=float))


# --- intervals ------------------------------------------------------------------------------


def bootstrap(v: np.ndarray, rng, B: int = B_BOOT) -> tuple[np.ndarray, ...]:
    """Percentile and studentized bootstrap intervals over the tasks of each batch (rows of v).
    A resample's sums only see its nonzero values, so it draws how many of them it takes
    (binomial) and which (uniform), which is cheap when most differences are 0."""
    R, n = v.shape
    out = np.zeros((4, R))
    q = [0.025, 0.975]
    for r in range(R):
        x = v[r]
        nz = x[x != 0]
        k = len(nz)
        mean, se = x.mean(), x.std(ddof=1) / np.sqrt(n)
        if k == 0:
            out[:, r] = 0.0  # every resample is all zeros
            continue
        K = rng.binomial(n, k / n, size=B)
        picks = nz[rng.integers(0, k, size=(B, max(int(K.max()), 1)))]
        picks[np.arange(picks.shape[1])[None, :] >= K[:, None]] = 0.0
        m_b = picks.sum(axis=1) / n
        sd_b = np.sqrt(np.maximum((np.square(picks).sum(axis=1) - n * m_b**2) / (n - 1), 0.0))
        out[0, r], out[1, r] = np.quantile(m_b, q)
        with np.errstate(divide="ignore", invalid="ignore"):
            t_b = np.where(sd_b > 0, (m_b - mean) / (sd_b / np.sqrt(n)),
                           np.where(m_b == mean, 0.0, np.sign(m_b - mean) * np.inf))
        lo_t, hi_t = np.quantile(t_b, q)
        with np.errstate(invalid="ignore"):
            out[2, r], out[3, r] = mean - hi_t * se, mean - lo_t * se
        if se == 0:  # all values equal and nonzero: no spread to scale
            out[2, r] = out[3, r] = mean
    return out[0], out[1], out[2], out[3]


def per_task_intervals(v: np.ndarray, c2, rng, binary: bool = False,
                       boot: bool = True) -> dict[str, tuple]:
    """95% intervals (estimate, low, high) per batch from the per-task differences v (R, k);
    boot=False leaves out the two bootstrap intervals, the slow part."""
    k = v.shape[1]
    mean, sd = v.mean(axis=1), v.std(axis=1, ddof=1)
    se = sd / np.sqrt(k)
    nonzero = (v != 0).sum(axis=1)
    out = {"normal": (mean, mean - Z * se, mean + Z * se)}
    q = student_t.ppf(0.975, k - 1)
    out["t"] = (mean, mean - q * se, mean + q * se)
    q_nz = student_t.ppf(0.975, np.maximum(nonzero - 1, 1))
    out["t, nonzero df"] = (mean, mean - q_nz * se, mean + q_nz * se)
    se_pp = np.sqrt((np.square(v - mean[:, None]).sum(axis=1) + 2 * np.asarray(c2)) / ((k + 1) * k))
    out["pseudo-pair"] = (mean, mean - Z * se_pp, mean + Z * se_pp)
    if boot:
        lo_p, hi_p, lo_t, hi_t = bootstrap(v, rng)
        out["percentile"] = (mean, lo_p, hi_p)
        out["bootstrap-t"] = (mean, lo_t, hi_t)
    if binary:
        pb, pc = ((v > 0).sum(axis=1) + 1) / (k + 2), ((v < 0).sum(axis=1) + 1) / (k + 2)
        center = pb - pc
        half = Z * np.sqrt((pb + pc - center**2) / (k + 2))
        out["Bonett-Price"] = (center, center - half, center + half)
    return out


# --- one world --------------------------------------------------------------------------------


def score(world: World, n: int, est: np.ndarray, lo: np.ndarray, hi: np.ndarray,
          tokens: np.ndarray, batch_truth: np.ndarray, reference: np.ndarray) -> dict:
    delta, var_full = world.delta, world.var_d / n
    verdict = np.where(lo > 0, 1, np.where(hi < 0, -1, 0))
    sign = np.sign(round(delta, 12))
    half = (hi - lo) / 2
    with np.errstate(invalid="ignore"):
        half_mean = float(np.mean(half)) if np.isfinite(half).all() else float("inf")
    return {"coverage": float(np.mean((lo <= delta) & (delta <= hi))),
            "miss_below": float(np.mean(hi < delta)), "miss_above": float(np.mean(lo > delta)),
            "coverage_same_tasks": float(np.mean((lo <= batch_truth) & (batch_truth <= hi))),
            "excludes_0": float(np.mean(verdict != 0)),
            "right_sign": float(np.mean(verdict == sign)) if sign else float("nan"),
            "wrong_sign": float(np.mean(verdict == -sign)) if sign else float("nan"),
            "same_verdict_as_full": float(np.mean(verdict == reference)),
            "half_width": half_mean, "median_half_width": float(np.median(half)),
            "tokens": float(np.mean(tokens)), "bias": float(np.mean(est) - delta),
            "variance": float(np.var(est)),
            "compute_actual": float(np.var(est) * np.mean(tokens) / var_full),
            "compute_reported": float((half_mean / Z) ** 2 * np.mean(tokens) / var_full)}


def arm_compute(world: World, idx: np.ndarray, est: np.ndarray, paid: np.ndarray,
                arm: Arm) -> float:
    """One arm alone: variance x tokens of its own estimate, relative to its full runs."""
    w = world.w
    var_y = float(w @ (arm.y - w @ arm.y) ** 2)
    share = paid.sum(axis=1) / arm.full[idx].sum(axis=1)
    return float(est.mean(axis=1).var() * share.mean() / (var_y / idx.shape[1]))


def simulate(job: tuple) -> list[dict]:
    """job = (world, n, replicates, seed, block, target[, boot]): every design on the same
    batches; boot=False (default True) leaves out the bootstrap intervals."""
    world, n, replicates, seed, block, target = job[:6]
    boot = job[6] if len(job) > 6 else True
    rng = np.random.default_rng([seed, 0])
    idx = rng.choice(len(world.w), size=(replicates, n), p=world.w)
    d = world.d[idx]
    batch_truth = d.mean(axis=1)
    designs = {"full runs": Draws(d, np.ones(replicates)),
               "standard, shared": standard(world, idx, True, seed),
               "standard, independent": standard(world, idx, False, seed),
               "balanced, shared": balanced_shared(world, idx, seed, block),
               "balanced, independent": balanced_independent(world, idx, seed, block)}
    q = float(designs["standard, shared"].tokens.mean())
    designs["subset"] = subset(world, idx, q)
    designs["stratified PPI++"] = stratified_ppi(world, idx, q, np.random.default_rng([seed, 4]))

    info = {**world.describe(), "target": target, "n": n, "replicates": replicates}
    boot_rng = np.random.default_rng([seed, 5])
    ref = per_task_intervals(d, 1.0, boot_rng, binary=True, boot=boot)["Bonett-Price"]
    reference = np.where(ref[1] > 0, 1, np.where(ref[2] < 0, -1, 0))
    rows = []
    for name, x in designs.items():
        nan = float("nan")
        extra = {"design": name,
                 "zero_share": float(np.mean(x.values == 0)) if x.values is not None else nan,
                 "started_share": float(np.mean(x.started)) if x.started is not None else nan,
                 "subset_tasks": x.values.shape[1] if name == "subset" else nan}
        if x.est_a is not None and name.endswith("shared"):
            extra["compute_baseline_alone"] = arm_compute(world, idx, x.est_a, x.paid_a, world.a)
            extra["compute_variant_alone"] = arm_compute(world, idx, x.est_b, x.paid_b, world.b)
        ivs = {}
        if x.values is not None:
            binary = name in ("full runs", "subset")
            ivs = per_task_intervals(x.values, x.c2, boot_rng, binary=binary, boot=boot)
        mean_est = x.values.mean(axis=1) if x.values is not None else x.estimate
        if x.variance is not None:
            se = np.sqrt(np.maximum(x.variance, 0.0))
            q_t = student_t.ppf(0.975, x.df)
            ivs["design-based, normal"] = (mean_est, mean_est - Z * se, mean_est + Z * se)
            ivs["design-based"] = (mean_est, mean_est - q_t * se, mean_est + q_t * se)
        for interval, (_, lo, hi) in ivs.items():
            rows.append({**info, **extra, "interval": interval,
                         **score(world, n, mean_est, lo, hi, x.tokens, batch_truth, reference)})
    return rows


# --- running and summarizing -------------------------------------------------------------------


def group_of(row: pd.Series) -> str:
    """The world group a result row is summarized in."""
    if row["dataset"] == "qwen":
        if row["kind"] == "natural":
            return row["pair"].removeprefix("baseline vs ")
        return f"delta = {row['delta']:+.0%}" if row["kind"] == "tilted" else "delta = 0"
    if row["kind"] == "symmetrized":
        return "same model, delta = 0"
    if row["kind"] == "tilted":
        return f"same model, delta = {row['delta']:+.0%}"
    return row["kind"].removeprefix("natural, ")


SHOWN = [("full runs", "normal"), ("full runs", "Bonett-Price"), ("subset", "normal"),
         ("subset", "Bonett-Price"), ("stratified PPI++", "design-based"),
         ("standard, shared", "normal"), ("standard, shared", "t, nonzero df"),
         ("standard, shared", "pseudo-pair"), ("standard, shared", "percentile"),
         ("standard, shared", "bootstrap-t"), ("standard, independent", "normal"),
         ("standard, independent", "pseudo-pair"), ("balanced, shared", "normal"),
         ("balanced, shared", "design-based"), ("balanced, shared", "pseudo-pair"),
         ("balanced, independent", "normal"), ("balanced, independent", "design-based")]


def geo(s: pd.Series) -> float:
    return float(np.exp(np.log(s).mean())) if np.isfinite(s).all() else float("inf")


def summarize(res: pd.DataFrame) -> pd.DataFrame:
    res = res.assign(group=res.apply(group_of, axis=1))
    toward_0 = np.where(res["delta"] < 0, res["miss_above"], res["miss_below"])
    res = res.assign(miss_toward_0=np.where(res["delta"].round(12) == 0, np.nan, toward_0))
    return res.groupby(["dataset", "group", "n", "design", "interval"], sort=False).agg(
        worlds=("pair", "size"), delta=("delta", "mean"), coverage=("coverage", "mean"),
        worst_coverage=("coverage", "min"), miss_toward_0=("miss_toward_0", "mean"),
        coverage_same_tasks=("coverage_same_tasks", "mean"), excludes_0=("excludes_0", "mean"),
        right_sign=("right_sign", "mean"), wrong_sign=("wrong_sign", "mean"),
        same_verdict=("same_verdict_as_full", "mean"), half_width=("median_half_width", "mean"),
        tokens=("tokens", "mean"), compute_actual=("compute_actual", geo),
        compute_reported=("compute_reported", geo), zero_share=("zero_share", "mean"),
        baseline_alone=("compute_baseline_alone", geo)).reset_index()


STARTED_BINS = [0, 10, 20, 30, 40, 50, 60, 80, 100, 150, 1000]


def started_job(job: tuple) -> pd.DataFrame:
    """job = (world, n, replicates, seed): the standard design with shared draws; per simulated
    test, how many tasks started in both arms and whether the normal and pseudo-pair intervals
    cover the true difference or exclude 0. Used to choose live_monitor.py's warning threshold."""
    world, n, replicates, seed = job
    rng = np.random.default_rng([seed, 0])
    idx = rng.choice(len(world.w), size=(replicates, n), p=world.w)
    x = standard(world, idx, True, seed)
    ivs = per_task_intervals(x.values, x.c2, rng, boot=False)
    out = {"dataset": world.dataset, "pair": world.pair, "kind": world.kind, "delta": world.delta,
           "n": n, "started_both": ((x.paid_a > 0) & (x.paid_b > 0)).sum(axis=1),
           "nonzero": (x.values != 0).sum(axis=1)}
    for name in ["normal", "pseudo-pair"]:
        _, lo, hi = ivs[name]
        out[f"covers_{name}"] = (lo <= world.delta) & (world.delta <= hi)
        out[f"excludes_0_{name}"] = (lo > 0) | (hi < 0)
    return pd.DataFrame(out)


def started(sizes: list[int], replicates: int, per_bin: int, workers: int) -> None:
    """Coverage of the normal interval for a difference against the number of tasks started in
    both arms, pooled over the Qwen and Verified worlds (results/paired_ab_started.csv)."""
    settings = runtime_settings()
    worlds = qwen_worlds(settings["kappa"]) + verified_worlds(settings["kappa"], per_bin)
    jobs = [(w, n, replicates, 7000 + 10 * i + j) for i, w in enumerate(worlds)
            for j, n in enumerate(sizes)]
    with Pool(workers) as pool:
        res = pd.concat(pool.map(started_job, jobs), ignore_index=True)
    res["bin"] = pd.cut(res["started_both"], STARTED_BINS, right=False)
    res["differ"] = res["delta"].abs() > 0.015
    res["null"] = res["delta"].abs() < 1e-9
    rows = []
    for (dataset, b), g in res.groupby(["dataset", "bin"], observed=True):
        d, z = g[g["differ"]], g[g["null"]]
        by_world = d.groupby(["pair", "kind", "delta"])
        world_cov = by_world["covers_normal"].agg(["mean", "size"])
        world_cov = world_cov[world_cov["size"] >= 50]
        rows.append({"dataset": dataset, "started_both": str(b), "tests_differ": len(d),
                     "coverage_normal": d["covers_normal"].mean(),
                     "coverage_pseudo_pair": d["covers_pseudo-pair"].mean(),
                     "worst_world_normal": world_cov["mean"].min() if len(world_cov) else np.nan,
                     "tests_null": len(z), "false_positive_normal": z["excludes_0_normal"].mean(),
                     "false_positive_pseudo_pair": z["excludes_0_pseudo-pair"].mean(),
                     "mean_nonzero": g["nonzero"].mean()})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "paired_ab_started.csv", index=False, float_format="%.6g")
    with pd.option_context("display.width", 250):
        print(out.round(3).to_string(index=False))
    print(f"wrote {RESULTS / 'paired_ab_started.csv'}")


def run(what: str, replicates: int, sizes: list[int], per_bin: int, workers: int,
        limit: int, boot: bool = True) -> None:
    settings = runtime_settings()
    if what == "qwen":
        worlds = qwen_worlds(settings["kappa"])
    else:
        worlds = verified_worlds(settings["kappa"], per_bin)
    worlds = worlds[: limit or None]
    targets = [w.delta if w.kind == "tilted" else 0.0 if w.kind == "symmetrized" else float("nan")
               for w in worlds]
    jobs = [(w, n, replicates, 100 * i + j, settings["block"], t, boot)
            for i, (w, t) in enumerate(zip(worlds, targets)) for j, n in enumerate(sizes)]
    print(f"{len(worlds)} worlds x {len(sizes)} batch sizes, {replicates} replicates each, "
          f"{workers} workers", flush=True)
    rows = []
    with Pool(workers) as pool:
        for i, part in enumerate(pool.imap(simulate, jobs)):
            rows += part
            print(f"  {i + 1}/{len(jobs)} {part[0]['pair']} ({part[0]['kind']}), n {part[0]['n']}",
                  flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / f"paired_ab_{what}.csv", index=False, float_format="%.6g")
    pd.DataFrame([w.describe() for w in worlds]).to_csv(RESULTS / f"paired_ab_{what}_worlds.csv",
                                                       index=False, float_format="%.6g")
    print(f"wrote {RESULTS / f'paired_ab_{what}.csv'}")


def show(s: pd.DataFrame) -> None:
    cols = ["n", "design", "interval", "coverage", "worst_coverage", "miss_toward_0",
            "excludes_0", "half_width", "tokens", "compute_actual", "compute_reported"]
    keep = pd.Series(list(zip(s["design"], s["interval"]))).isin(SHOWN).to_numpy()
    for (dataset, group), g in s[keep].groupby(["dataset", "group"], sort=False):
        print(f"\n{dataset}: {group} ({g['worlds'].iloc[0]} worlds, mean true difference "
              f"{g['delta'].mean():+.3f})")
        print(g[cols].round(3).to_string(index=False))


MAIN = [("full runs", "Bonett-Price"), ("subset", "Bonett-Price"),
        ("stratified PPI++", "design-based"), ("standard, shared", "normal"),
        ("standard, shared", "pseudo-pair"), ("standard, independent", "normal"),
        ("balanced, shared", "design-based"), ("balanced, shared", "pseudo-pair"),
        ("balanced, independent", "design-based")]


def pct(x: float) -> str:
    return f"{x:.0%}" if np.isfinite(x) else "-"


def markdown(s: pd.DataFrame, dataset: str, groups: list[str], n: int, cell) -> str:
    """One markdown table: a row per (design, interval) of MAIN, a column per world group."""
    g = s[(s["dataset"] == dataset) & (s["n"] == n)].set_index(["design", "interval", "group"])
    lines = ["| Design (interval) | " + " | ".join(groups) + " | Tokens |",
             "| --- |" + " --- |" * (len(groups) + 1)]
    for design, interval in MAIN:
        cells = [cell(g.loc[(design, interval, grp)], grp) if (design, interval, grp) in g.index
                 else "-" for grp in groups]
        tokens = np.mean([g.loc[(design, interval, grp), "tokens"] for grp in groups
                          if (design, interval, grp) in g.index])
        lines.append(f"| {design} ({interval}) | " + " | ".join(cells) + f" | {pct(tokens)} |")
    return "\n".join(lines)


def report(s: pd.DataFrame) -> None:
    """The markdown tables of results/paired_ab.md."""
    def power(r, grp):
        return f"{pct(r['coverage'])} / {pct(r['right_sign'])}"

    def null(r, grp):
        return f"{pct(r['coverage'])} / {pct(r['excludes_0'])}"

    qwen_pairs = ["descriptions", "search", "compressed", "baseline rerun"]
    qwen_made = ["delta = 0", "delta = +2%", "delta = +5%", "delta = +10%"]
    bins = ["|delta| ~ 0%", "|delta| ~ 2%", "|delta| ~ 5%", "|delta| ~ 10%"]
    same = ["same model, delta = 0", "same model, delta = +2%", "same model, delta = +5%",
            "same model, delta = +10%"]
    for n in sorted(s["n"].unique()):
        if "qwen" in set(s["dataset"]):
            print(f"\nQwen natural pairs, n = {n}: coverage / power (right sign)")
            print(markdown(s, "qwen", qwen_pairs, n, power))
            print(f"\nQwen constructed worlds, n = {n}: coverage / share excluding 0")
            print(markdown(s, "qwen", qwen_made, n, null))
        if "verified" in set(s["dataset"]):
            print(f"\nVerified natural pairs, n = {n}: coverage / power (right sign; for ~0%, "
                  "excluding 0)")
            print(markdown(s, "verified", bins, n,
                           lambda r, grp: null(r, grp) if grp == bins[0] else power(r, grp)))
            print(f"\nVerified same-model pairs, n = {n}: coverage / share excluding 0")
            print(markdown(s, "verified", same, n, null))


def interval_table(res: pd.DataFrame) -> None:
    """Every interval of the early-stopping designs, over the worlds where the arms differ (by at
    least 1.5 points) and over the worlds with no difference at all (the swapped worlds)."""
    toward_0 = np.where(res["delta"] < 0, res["miss_above"], res["miss_below"])
    res = res.assign(miss_toward_0=toward_0)
    designs = ["standard, shared", "balanced, shared", "standard, independent",
               "balanced, independent"]
    for n in sorted(res["n"].unique()):
        print(f"\nIntervals, n = {n}: worlds where the arms differ (coverage: mean, worst; misses "
              "toward 0) and worlds with no difference (false positives); median half-width")
        print("| Design | Interval | Coverage | Worst world | Missed toward 0 | False positives "
              "| Half-width |")
        print("| --- | --- | --- | --- | --- | --- | --- |")
        for design in designs:
            g = res[(res["n"] == n) & (res["design"] == design)]
            for interval in g["interval"].unique():
                x = g[g["interval"] == interval]
                diff, null = x[x["delta"].abs() > 0.015], x[x["delta"].abs() < 1e-9]
                print(f"| {design} | {interval} | {pct(diff['coverage'].mean())} | "
                      f"{pct(diff['coverage'].min())} | {pct(diff['miss_toward_0'].mean())} | "
                      f"{null['excludes_0'].mean():.1%} | {x['median_half_width'].mean():.3f} |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("what", choices=["qwen", "verified", "summary", "started"])
    parser.add_argument("--replicates", type=int, help="per world and batch size (default: qwen "
                        "2000, verified 1000; the results use 500 for verified)")
    parser.add_argument("--sizes", default="100,500", help="batch sizes (tasks per arm)")
    parser.add_argument("--per-bin", type=int, default=8, help="Verified pairs per bin")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0, help="only the first N worlds")
    parser.add_argument("--no-bootstrap", action="store_true",
                        help="leave out the percentile and bootstrap-t intervals (the slow part)")
    args = parser.parse_args()
    if args.what == "started":
        sizes = "100,200,300,400,500" if args.sizes == "100,500" else args.sizes
        started([int(n) for n in sizes.split(",")], args.replicates or 300, args.per_bin,
                args.workers)
        return
    if args.what != "summary":
        replicates = args.replicates or (2000 if args.what == "qwen" else 1000)
        run(args.what, replicates, [int(n) for n in args.sizes.split(",")], args.per_bin,
            args.workers, args.limit, not args.no_bootstrap)
        return
    parts = [pd.read_csv(RESULTS / f"paired_ab_{w}.csv") for w in ["qwen", "verified"]
             if (RESULTS / f"paired_ab_{w}.csv").exists()]
    res = pd.concat(parts, ignore_index=True)
    s = summarize(res)
    s.to_csv(RESULTS / "paired_ab_summary.csv", index=False, float_format="%.6g")
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        show(s)
    report(s.reset_index(drop=True))
    for dataset, part in res.groupby("dataset", sort=False):
        print(f"\n{dataset}")
        interval_table(part)
    print(f"\nwrote {RESULTS / 'paired_ab_summary.csv'}")


if __name__ == "__main__":
    main()
