"""Replay logged batches through runtime.py with the small-batch recipe, against the simulation.

    python predictor/recipe_check.py

Each batch is n tasks of one held-out Verified agent (data/predictor/cost_aware_inputs.pkl: the
held-out gold LightGBM predictions and learned remaining cost that small_batch.py and worst_case.py
simulate). The runtime's live loop drives every run: plan, should_continue() before each step,
observe(), finish() with the outcome after the last step, result(). A runtime subclass answers
predict() with the logged prediction and remaining cost after the steps seen so far, so the
runtime's own code makes every decision: the policy, the dealing, the stopping, the estimate and
the interval.

The same batch is then computed with the simulation's code on the same random draws
(equal_chance_uniforms and the uniforms from the same seed):
    recipe     `balanced`, floor 0.1 (n = 100) or 0.2 (n = 50), the cross-fitted shift and the
               scaled model floor: worst_case.crossfit, estimates_at, later_step_table and
               strata_variance, with the reach probabilities of the runtime's policy
    standard   `standard` at the same floor: small_batch.reach_probs, standard_draws and
               normal_interval
    default    `standard` at floor 0.05: the same

The check: every run's stop step and tokens, the score and the interval agree. One known
difference is reported, not fixed: under `balanced`, the runtime starts each run's running minimum
at its stratum's P_1, while balanced.py (and so small_batch.py and worst_case.py) caps the run's
own running minimum there (THEORY_BALANCED.md, Section 6). The recipe rows use the runtime's rule;
"policy differs" counts the runs whose stop step balanced.py's rule would change.

Output: predictor/results/recipe_check.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "coverage"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import small_batch as sb
import worst_case as wc
from balanced import equal_chance_uniforms, later_step_table
from runtime import Runtime

RESULTS = Path(__file__).parent / "results"
AGENTS = ["qwen2-5-coder-32b-instruct", "mini-v1.9.1_glm-4.5", "claude-4-5-opus-high"]
BATCHES = [(100, 0.1), (50, 0.2)]  # (tasks, floor): the adopted floors
SEEDS = [0, 1, 2]
MODEL_SCALE = 0.61


class StepCount:
    def __init__(self):
        self.k = 0

    def update(self, step) -> None:
        self.k += 1


class ReplayRuntime(Runtime):
    """runtime.Runtime answering from logged rows: the prediction and remaining cost of a task's
    run after the steps seen so far."""

    def __init__(self, F, r, meta, rows: dict[str, int]):
        super().__init__([], None, meta, gold={})
        self.F, self.r, self.rows = F, r, rows

    def tracker(self, task_id):
        return StepCount()

    def predict(self, task_id, state):
        i = self.rows[task_id]
        return float(self.F[i, state.k]), float(self.r[i, state.k])


def drive(plan, names, rows, F, cost, lengths):
    """Every run as a live harness drives it; a run never stopped finishes with its outcome."""
    for t in names:
        i = rows[t]
        run = plan.start(t)
        for k in range(lengths[i]):
            if not run.should_continue():
                break
            run.observe({"tokens_in": int(cost[i, k]), "tokens_out": 0})
        else:
            run.finish(F[i, -1])
    return plan


def runtime_policy_reach(F, r_rel, lengths, kappa, floor, p_start):
    """The runtime's policy per run, padded with its last value: P_1 = p_start, then
    P_k = min(P_{k-1}, clip(kappa sqrt(f (1 - f) / r), floor, 1))."""
    n, T = len(F), F.shape[1] - 1
    f = np.clip(F[:, :-1], 1e-4, 1 - 1e-4)
    target = np.clip(kappa * np.sqrt(f * (1 - f) / np.maximum(r_rel[:, :T], 1e-6)), floor, 1.0)
    target[:, 0] = p_start
    reach = np.minimum.accumulate(target, axis=1)
    for i in range(n):  # after the last real step the reach stays put
        reach[i, lengths[i]:] = reach[i, lengths[i] - 1]
    return reach


def check_batch(agent_index, arrays, lengths, names_all, n, floor, seed, kappas) -> list[dict]:
    F_all, cost_all, r_all = arrays
    idx = np.random.default_rng([agent_index, n, 0]).integers(0, len(F_all), n)
    names = [f"{names_all[i]}@{j}" for j, i in enumerate(idx)]
    rows = {t: int(i) for t, i in zip(names, idx)}
    meta = {"kappa": kappas[0.05], "floor": 0.05, "block": sb.BLOCK,
            "kappa_by_floor": {f"{f:g}": k for f, k in kappas.items()}}
    rt = ReplayRuntime(F_all, r_all, meta, rows)
    F, cost, L = F_all[idx], cost_all[idx], lengths[idx]
    r_rel = r_all[idx] / r_all[idx, 0].mean()  # the plan's scale: the batch's mean at step 0
    y, T = F[:, -1], F.shape[1] - 1
    paid_table = np.concatenate([np.zeros((n, 1)), np.cumsum(cost, axis=1)], axis=1)
    full = cost.sum(axis=1).sum()
    out = []

    def record(name, plan, sim_steps, sim_score, sim_half, extra=None):
        res = plan.result()
        steps = np.array([len(plan.runs[t].reach) for t in names])
        tokens = np.array([plan.runs[t].tokens for t in names])
        out.append({"agent": agent_index, "n": n, "seed": seed, "setting": name, "floor": plan.floor,
                    "kappa": plan.kappa, "score": res["score"], "low": res["interval"][0],
                    "high": res["interval"][1], "batch_rate": float(y.mean()),
                    "covers_batch": bool(res["interval"][0] <= y.mean() <= res["interval"][1]),
                    "runs_started": res["runs_started"], "token_share": float(tokens.sum() / full),
                    "steps_differ": int((steps != sim_steps).sum()),
                    "tokens_differ": int((tokens != paid_table[np.arange(n), sim_steps]).sum()),
                    "score_gap": abs(res["score"] - sim_score), "half_gap": abs(res["half_width"] - sim_half),
                    **(extra or {})})

    # the recipe: balanced, cross-fitted shift, scaled model floor
    plan = drive(rt.plan(names, seed=seed, design="balanced", floor=floor, crossfit=True,
                         model_floor=MODEL_SCALE), names, rows, F_all, cost_all, lengths)
    f0 = np.clip(F[:, 0], 1e-4, 1 - 1e-4)
    p1 = np.clip(kappas[floor] * np.sqrt(f0 * (1 - f0) / r_rel[:, 0]), floor, 1.0)
    u, stratum, p_used = equal_chance_uniforms(p1[None], F[None, :, 0], sb.BLOCK,
                                               np.random.default_rng(seed), floor)
    reach = runtime_policy_reach(F, r_rel, L, kappas[floor], floor, p_used[0])
    steps = (reach > u[0][:, None]).sum(axis=1)
    started = steps >= 1
    ri, ji = np.nonzero(started[None])
    full_steps = np.where(steps >= L, T, steps)  # worst_case's "finished" = the padded end
    done = np.zeros((1, n))
    done[0, ji] = np.where(full_steps[ji] >= T, 1 / reach[ji, -1], 0.0)
    real = np.arange(T)[None, :] < L[:, None]
    g0, Gs, _ = wc.crossfit(F, real, y, np.arange(n)[None, :], ri, ji, done, stratum,
                            wc.Variant(posthoc="shift"))
    e = g0.copy()
    e[ri, ji] = wc.estimates_at(Gs, reach[ji], full_steps[ji])
    omega = np.zeros((1, n))
    omega[ri, ji] = later_step_table(Gs, reach[ji])[np.arange(len(ji)), full_steps[ji]]
    total, df = wc.strata_variance(e, g0, started[None], stratum, omega, p_used, MODEL_SCALE)
    theta = np.clip(e.mean(), 0, 1)
    half = float(student_t.ppf(0.975, df[0]) * np.sqrt(theta * (1 - theta) / n + total[0] / n**2))
    # balanced.py's rule: the run's own running minimum capped at its stratum's P_1
    own = np.minimum(sb.reach_probs(F, cost, r_rel, kappas[floor], floor), p_used[0][:, None])
    own[:, 0] = p_used[0]
    steps_bpy = (own > u[0][:, None]).sum(axis=1)
    record("recipe", plan, np.minimum(steps, L), float(e.mean()), half,
           {"policy_differs": int((np.minimum(steps_bpy, L) != np.minimum(steps, L)).sum())})

    # standard at the same floor and at the default floor
    for name, fl in [("standard", floor), ("default", 0.05)]:
        plan = drive(rt.plan(names, seed=seed, design="standard", floor=fl), names, rows, F_all, cost_all, lengths)
        reach = sb.reach_probs(F, cost, r_rel, kappas[fl], fl)
        est, _, st = sb.standard_draws(F, reach, np.arange(n)[None, :], paid_table,
                                       np.random.default_rng(seed), [None])
        lo, hi = sb.normal_interval(est[None])
        record(name, plan, np.minimum(st[0], L), float(est[None].mean()), float((hi - lo)[0] / 2))
    return out


def main() -> None:
    inputs = pd.read_pickle("data/predictor/cost_aware_inputs.pkl")
    kappa_table = pd.read_csv(RESULTS / "small_batch_kappas.csv")
    rows = []
    agents = sorted(inputs["agent"].unique())
    for piece in AGENTS:
        agent = next(a for a in agents if piece in a)
        g = inputs[inputs["agent"] == agent]
        F, cost = sb.pad_runs(g)
        r_hat = sb.pad(g, "r_hat", 1.0)
        names = sorted(g["task_id"].unique())
        lengths = g.groupby("task_id", sort=True).size().to_numpy()
        kappas = {float(f): float(k) for f, k in
                  kappa_table[kappa_table["agent"] == agent][["floor", "kappa"]].itertuples(index=False)}
        for n, floor in BATCHES:
            for seed in SEEDS:
                for r in check_batch(agents.index(agent), (F, cost, r_hat), lengths, names, n, floor,
                                     seed, kappas):
                    rows.append({**r, "agent": agent.split("_")[-1], "true_rate": float(F[:, -1].mean())})
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "recipe_check.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 200):
        print(res.round(4).to_string(index=False))
    worst = res[["steps_differ", "tokens_differ"]].max()
    print(f"\nlargest gaps over {len(res)} batches: score {res['score_gap'].max():.1e}, "
          f"half-width {res['half_gap'].max():.1e}, runs with another stop step {worst['steps_differ']}, "
          f"with other tokens {worst['tokens_differ']}")
    rec = res[res["setting"] == "recipe"]
    print(f"recipe: balanced.py's rule would change the stop step of {rec['policy_differs'].sum()} of "
          f"{int((rec['n']).sum())} runs")
    print(f"wrote {RESULTS / 'recipe_check.csv'}")


if __name__ == "__main__":
    main()
