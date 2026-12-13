"""Warm-start A/B tests in replay: the baseline arm runs in full, and the variant stops early with a
predictor that knows the baseline's outcome on each task.

    python -I predictor/paired_ab_warm.py qwen       # the Qwen tool A/B arms, 100 tasks
    python -I predictor/paired_ab_warm.py verified   # 8 same-model Verified pairs, same 100 tasks
    python -I predictor/paired_ab_warm.py summary    # the tables of results/paired_ab.md

An A/B test often has its baseline's full run already, from the last release or because it ran
first. The variant can then stop early with a predictor that has the baseline's result on each task
as its task history: predictor/seeded_baseline_runtime.py (EXPERIMENTS.md F2), whose models trained
on the other 400 Verified tasks with one reference agent's result as task history and know nothing
else about these 100 tasks. The difference is the variant's estimate minus the baseline's known
rate. paired_ab.py found that with both arms stopped early and one shared step-0 prediction, the
predictor cannot help a difference, because the step-0 values cancel. Here the variant's prediction
does not cancel: it knows where the baseline passed.

Designs, on the same simulated batches and worlds as paired_ab.py (the natural pairs, the pairs
swapped for a true difference of 0, and reweighted to +2, +5 and +10 points):
    full runs            both arms in full (Bonett-Price interval): the reference
    shared, standard     paired_ab.py's standard design with shared draws: both arms stop early
    shared, joint        both arms stop early together, with one reach probability per step,
                         P_k = min over j <= k of clip(kappa / sqrt(2) sqrt(q_j / r_j), floor, 1),
                         q the predicted chance that the arms disagree,
                         f_A (1 - f_B) + f_B (1 - f_A), and r their mean predicted remaining cost.
                         P_1 is the standard design's (q_0 = 2 f0 (1 - f0)), and both arms stop at
                         the same step: once they are predicted to end alike
    warm, standard       the baseline in full; the variant under the runtime's policy (kappa and
                         floor of data/predictor/runtime/seeded_baseline) with the warm predictor
    warm, disagreement   the same with q = |Y_baseline - f_variant|, the predicted chance that the
                         variant ends differently from the baseline, in place of f (1 - f), and
                         kappa rescaled so that the mean P_1 equals the standard policy's
    full baseline, plain predictor
                         the control: the baseline in full, the variant stopped early with the
                         shared world's predictor (no warm start; it knows these Verified tasks
                         from the 37 agents' results), on the same draws as the warm designs

The warm variant is predicted as live: task_rate is the full-run arm's result on the task,
task_cost its relative log tokens there, and one calibration shift is fitted to the full-run arm's
outcomes (cross-fitted: each half of the tasks gets the shift the other half gives). In the swapped
worlds the roles swap: each task's second run is predicted with the first run's result as history.

Costs. Tokens are a share of both arms' full runs. For the warm designs "counted" includes the
baseline's full run, "paid" only the variant's tokens (the baseline ran before). Compute is
variance x tokens relative to full runs of both arms; "paid, against the variant in full" is
relative to the only other choice once the baseline is known: running the variant in full
(variance Var(Y_B - Y_A) / n, tokens of the variant's full runs).

Verified: the 8 same-model pairs of paired_check.py on the same 100 tasks (the seeded runtime's
models never saw these tasks), the second agent warm-started by the first. The shared designs use
paired_ab.py's held-out predictions on those tasks. The warm models did train on these agents' runs
of the other 400 tasks, so the agent is not new to them, as it is for Qwen.

Output: predictor/results/paired_ab_warm_{qwen,verified}.csv (one row per world, batch size,
design and interval), paired_ab_warm_summary.csv (averages per world group).
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paired_ab as pa
import stopping
from balanced import FLOOR
from experiments import pad_runs

WARM_RUNTIME = pa.REPO / "data" / "predictor" / "runtime" / "seeded_baseline"
TASKS_FILE = pa.REPO / "tool_ab" / "configs" / "tasks.txt"
FEATURES = pa.REPO / "data" / "swebench_verified" / "features_rich.pkl"
INTERVALS = ["normal", "t, nonzero df", "pseudo-pair"]


def geo(s: pd.Series) -> float:
    """Geometric mean of the values present (NaN if none)."""
    s = s.dropna()
    return float(np.exp(np.log(s).mean())) if len(s) else float("nan")


@dataclass
class WarmWorld:
    """The arm run in full (outcome and tokens per row) and the other arm stopped early, predicted
    with the first arm's result as task history, under the runtime's policy (z) and the
    disagreement reach (zq). Rows match the paired_ab.World they are compared with."""

    y_x: np.ndarray
    full_x: np.ndarray
    z: pa.Arm
    zq: pa.Arm

    @property
    def d(self) -> np.ndarray:
        return self.z.y - self.y_x


# --- predictions with a task history ---------------------------------------------------------


def seeded_tasks() -> list[str]:
    """The 100 tasks of the tool A/B runs (tool_ab/configs/tasks.txt, slice 0:100)."""
    from plugin_adapter import read_tasks, slice_tasks

    return slice_tasks(read_tasks(TASKS_FILE), "0:100")


def warm_runtime():
    from runtime import Runtime

    return Runtime.load(WARM_RUNTIME)


def qwen_features(rt) -> pd.DataFrame:
    """Step features of the five Qwen runs, as runtime.py computes them live (RunFeatures);
    task_rate and task_cost are left out, because they depend on which arm is the task history.
    Cached."""
    path = pa.CACHE / "qwen_features.pkl"
    if path.exists():
        return pd.read_pickle(path)
    from runtime import as_dict

    from shortstop import load_trajectories

    rows = []
    for arm, file in pa.QWEN_RUNS.items():
        for (task, _), steps in sorted(load_trajectories(pa.REPO / file).items()):
            state = rt.tracker(task)
            for step in steps:
                s = as_dict(step)
                rows.append({**state.row(), "arm": arm, "task_id": task, "outcome": s["outcome"],
                             "next_cost": s["tokens_in"] + s["tokens_out"]})
                state.update(s)
    out = pd.DataFrame(rows)
    pa.CACHE.mkdir(parents=True, exist_ok=True)
    out.to_pickle(path)
    return out


def history_tables(hist: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Per task of the arm run in full: its result, its relative log tokens (log tokens minus their
    mean over the tasks, as seeded_baseline_runtime.baseline_tables) and its tokens."""
    g = hist.groupby("task_id")
    tokens = g["next_cost"].sum().astype(float)
    log_cost = np.log(tokens.clip(lower=1))
    return g["outcome"].first().astype(float), log_cost - log_cost.mean(), tokens


def predict(rt, rows: pd.DataFrame, rate: pd.Series, cost: pd.Series) -> tuple[np.ndarray, ...]:
    """The warm runtime's success prediction and predicted remaining tokens for every step row,
    with task_rate and task_cost from the task history (as Runtime.predict with those in meta)."""
    x = rows.copy()
    x["task_rate"] = x["task_id"].map(rate).to_numpy(float)
    x["task_cost"] = x["task_id"].map(cost).to_numpy(float)
    f = np.mean([m.predict(x[rt.meta["success_features"]]) for m in rt.success_models], axis=0)
    r = np.maximum(np.expm1(rt.cost_model.predict(x[rt.meta["cost_features"]])), 1.0)
    return np.clip(f, pa.LO, pa.HI), r


def warm_arrays(rt, target: pd.DataFrame, hist: pd.DataFrame, tasks: list[str]) -> dict:
    """The run-in-full arm's results and tokens and the other arm's padded arrays (F, cost,
    remaining cost) under the warm predictor, calibrated by one cross-fitted shift fitted to the
    full-run arm's outcomes, tasks in sorted order."""
    tasks = sorted(tasks)
    hist = hist[hist["task_id"].isin(tasks)]
    target = target[target["task_id"].isin(tasks)].sort_values(["task_id", "k"]).copy()
    rate, cost, tokens = history_tables(hist)
    f, r = predict(rt, target, rate, cost)
    first = target["k"].to_numpy() == 0
    step0 = pd.DataFrame({"task_id": target["task_id"].to_numpy()[first], "f": f[first],
                          "outcome": target["task_id"].map(rate).to_numpy()[first]})
    shift = target["task_id"].map(pa.crossfit_shifts(step0)).to_numpy(float)
    target["f"] = np.clip(expit(logit(f) + shift), pa.LO, pa.HI)
    target["r_hat"] = r
    F, c = pad_runs(target)
    return {"y_x": rate.reindex(tasks).to_numpy(), "full_x": tokens.reindex(tasks).to_numpy(),
            "F": F, "cost": c, "r": pa.pad(target, "r_hat", 1.0)}


def disagreement_arm(z: pa.Arm, y_x: np.ndarray) -> pa.Arm:
    """The arm's runs under the disagreement reach: q = |y_x - f| in place of f (1 - f), kappa
    chosen so that the mean P_1 equals that of z's policy."""
    f = np.clip(z.F[:, :-1], pa.LO, pa.HI)
    q, r = np.abs(y_x[:, None] - f), z.r_rel

    def p1(kappa: float) -> np.ndarray:
        return np.clip(kappa * np.sqrt(q[:, 0] / r[:, 0]), FLOOR, 1.0)

    kappa = brentq(lambda k: p1(k).mean() - z.reach[:, 0].mean(), 1e-6, 1e3)
    target = np.where(z.cost > 0, kappa * np.sqrt(q / r), 1.0)
    target[:, 0] = kappa * np.sqrt(q[:, 0] / r[:, 0])  # decided before the first step, as P_1
    reach = np.minimum.accumulate(np.clip(target, FLOOR, 1.0), axis=1)
    return pa.Arm(z.F, z.cost, reach, stopping.estimate_table(z.F, reach), z.paid, z.r_rel)


def warm_world(parts: list[dict], kappa: float) -> WarmWorld:
    """Rows of one or more directions stacked (natural: one; swapped: both), padded to one
    length."""
    T = max(p["cost"].shape[1] for p in parts)
    scale = np.concatenate([p["r"][:, 0] for p in parts]).mean()  # the batch's mean at step 0
    arms = [pa.Arm.build(pa.widen(p["F"], T + 1, True), pa.widen(p["cost"], T, False),
                         pa.widen(p["r"], T, False, 1.0) / scale, kappa) for p in parts]
    z = arms[0]
    for other in arms[1:]:
        z = z.stacked(other)
    y_x = np.concatenate([p["y_x"] for p in parts])
    return WarmWorld(y_x, np.concatenate([p["full_x"] for p in parts]), z, disagreement_arm(z, y_x))


def joint_arms(world: pa.World, kappa: float) -> tuple[pa.Arm, pa.Arm]:
    """Both arms under one reach per step, from the predicted chance that they disagree (module
    docstring), so that with one shared uniform they stop at the same step."""
    a, b = world.a, world.b
    fa, fb = np.clip(a.F[:, :-1], pa.LO, pa.HI), np.clip(b.F[:, :-1], pa.LO, pa.HI)
    q, r = fa * (1 - fb) + fb * (1 - fa), (a.r_rel + b.r_rel) / 2
    target = np.where(a.cost + b.cost > 0, kappa / np.sqrt(2) * np.sqrt(q / r), 1.0)
    target[:, 0] = kappa / np.sqrt(2) * np.sqrt(q[:, 0] / r[:, 0])  # = the standard P_1
    reach = np.minimum.accumulate(np.clip(target, FLOOR, 1.0), axis=1)
    return tuple(pa.Arm(x.F, x.cost, reach, stopping.estimate_table(x.F, reach), x.paid, x.r_rel)
                 for x in (a, b))


# --- worlds ------------------------------------------------------------------------------------


def worlds_for(dataset: str, pair: str, shared: pa.World, rt, rows_a: pd.DataFrame,
               rows_b: pd.DataFrame, tasks: list[str], kappa: float) -> list[tuple]:
    """(shared world, warm world) for the natural pair, the swapped pair and the reweighted ones."""
    fwd = warm_arrays(rt, rows_b, rows_a, tasks)  # the variant, with the baseline's history
    rev = warm_arrays(rt, rows_a, rows_b, tasks)  # the baseline, with the variant's history
    nat, sym = warm_world([fwd], kappa), warm_world([fwd, rev], kappa)
    shared_sym = pa.symmetrized(shared)
    for s, w in [(shared, nat), (shared_sym, sym)]:
        if not np.array_equal(s.d, w.d):
            raise AssertionError(f"{pair}: the warm and shared worlds must hold the same tasks")
    out = [(shared, nat), (shared_sym, sym)]
    out += [(pa.tilted(shared_sym, t), sym) for t in pa.TARGETS]
    return out


def check_runtime(rt, feats: pd.DataFrame, hist: str, arm: str, tasks: list[str]) -> float:
    """Largest gap between the batched warm predictions and Runtime.predict with the history in
    its meta, step by step on two runs of `arm`."""
    from runtime import Runtime, as_dict

    from shortstop import load_trajectories

    rate, cost, _ = history_tables(feats[feats["arm"] == hist])
    live = Runtime(rt.success_models, rt.cost_model,
                   {**rt.meta, "task_rate": rate.to_dict(), "task_cost": cost.to_dict()}, rt.gold)
    runs = {t: s for (t, _), s in load_trajectories(pa.REPO / pa.QWEN_RUNS[arm]).items()}
    worst = 0.0
    for task in tasks[:2]:
        rows = feats[(feats["arm"] == arm) & (feats["task_id"] == task)].sort_values("k")
        f, r = predict(rt, rows, rate, cost)
        state = live.tracker(task)
        for step, f_k, r_k in zip(runs[task], f, r):
            f_live, r_live = live.predict(task, state)
            worst = max(worst, abs(f_k - f_live), abs(r_k - r_live) / r_live)
            state.update(as_dict(step))
    return worst


def qwen_worlds(kappa: float) -> list[tuple]:
    rows = pa.qwen_predictions()
    rt = warm_runtime()
    feats = qwen_features(rt)
    gap = check_runtime(rt, feats, "baseline", "descriptions", sorted(set(feats["task_id"])))
    if gap > 1e-9:
        raise SystemExit(f"the batched warm predictions differ from Runtime.predict by {gap:.1e}")
    base = rows[rows["arm"] == "baseline"]
    shifts = pa.crossfit_shifts(base[base["k"] == 0])
    out = []
    for arm in ["descriptions", "search", "compressed", "baseline rerun"]:
        shared = pa.pair_world("qwen", f"baseline vs {arm}", base, rows[rows["arm"] == arm], shifts,
                               kappa)
        tasks = sorted(set(base["task_id"]) & set(rows.loc[rows["arm"] == arm, "task_id"]))
        out += worlds_for("qwen", shared.pair, shared, rt, feats[feats["arm"] == "baseline"],
                          feats[feats["arm"] == arm], tasks, kappa)
    return out


def verified_worlds(kappa: float) -> list[tuple]:
    from paired_check import PAIRS

    tasks = seeded_tasks()
    inputs = pd.read_pickle(pa.REPO / "data" / "predictor" / "cost_aware_inputs.pkl")
    inputs = inputs[inputs["task_id"].isin(set(tasks))]
    agents = sorted(inputs["agent"].unique())
    find = {s: next(a for a in agents if a.endswith(s)) for _, r, v in PAIRS for s in (r, v)}
    used = set(find.values())
    cols = ["task_id", "k", "f", "r_hat", "next_cost", "outcome"]
    shared_rows = {a: g[cols] for a, g in inputs[inputs["agent"].isin(used)].groupby("agent")}
    feats = pd.read_pickle(FEATURES)
    feats = feats[feats["agent"].isin(used) & feats["task_id"].isin(set(tasks))]
    feat_rows = {a: g.drop(columns="agent") for a, g in feats.groupby("agent")}
    rt = warm_runtime()
    out = []
    for _, r, v in PAIRS:
        a, b = find[r], find[v]
        base = shared_rows[a]
        shifts = pa.crossfit_shifts(base[base["k"] == 0])
        shared = pa.pair_world("verified", f"{pa.short(a)} vs {pa.short(b)}", base, shared_rows[b],
                               shifts, kappa)
        shared.kind = "natural, same model"
        out += worlds_for("verified", shared.pair, shared, rt, feat_rows[a], feat_rows[b], tasks,
                          kappa)
    return out


# --- simulation ---------------------------------------------------------------------------------


def simulate(job: tuple) -> list[dict]:
    """job = (shared world, warm world, n, replicates, seed, kappa): every design on the same
    batches of n tasks."""
    shared, warm, n, replicates, seed, kappa = job
    rng = np.random.default_rng([seed, 0])
    idx = rng.choice(len(shared.w), size=(replicates, n), p=shared.w)
    d = shared.d[idx]
    truth = d.mean(axis=1)
    full_both = (shared.a.full + shared.b.full)[idx].sum(axis=1)
    std = pa.standard(shared, idx, True, seed)
    ja, jb = joint_arms(shared, kappa)
    u = np.random.default_rng([seed, 6]).random(idx.shape)
    (ea, paid_a), (eb, paid_b) = pa.stop_draws(ja, idx, u), pa.stop_draws(jb, idx, u)
    designs = {"full runs": (d, np.ones(replicates), 1.0, None, None),
               "shared, standard": (std.values, std.tokens, std.c2, None, None),
               "shared, joint": (eb - ea, (paid_a + paid_b).sum(axis=1) / full_both,
                                 1 / ja.reach[idx, 0].mean(axis=1) ** 2, None, None)}
    u = np.random.default_rng([seed, 7]).random(idx.shape)  # the same draws for every design below
    # the control: the baseline in full and the variant under the plain predictor (the shared
    # world's, which knows these tasks from the 37 agents), separating the full baseline from the
    # warm start
    for name, arm, y_x, full_x in [("warm, standard", warm.z, warm.y_x, warm.full_x),
                                   ("warm, disagreement", warm.zq, warm.y_x, warm.full_x),
                                   ("full baseline, plain predictor", shared.b, shared.a.y,
                                    shared.a.full)]:
        est, paid = pa.stop_draws(arm, idx, u)
        designs[name] = (est - y_x[idx], (full_x[idx] + paid).sum(axis=1) / full_both,
                         1 / arm.reach[idx, 0].mean(axis=1) ** 2, paid.sum(axis=1) / full_both,
                         paid.sum(axis=1) / arm.full[idx].sum(axis=1))
    boot_rng = np.random.default_rng([seed, 5])
    ref = pa.per_task_intervals(d, 1.0, boot_rng, binary=True, boot=False)["Bonett-Price"]
    reference = np.where(ref[1] > 0, 1, np.where(ref[2] < 0, -1, 0))
    w = shared.w
    info = {**shared.describe(), "n": n, "replicates": replicates,
            "brier0_variant_shared": float(w @ (shared.b.y - shared.b.F[:, 0]) ** 2),
            "brier0_variant_warm": float(w @ (warm.z.y - warm.z.F[:, 0]) ** 2),
            "mean_p1_warm": float(w @ warm.z.reach[:, 0])}
    var_full = shared.var_d / n
    rows = []
    for name, (values, tokens, c2, paid_share, paid_variant) in designs.items():
        binary = name == "full runs"
        ivs = pa.per_task_intervals(values, c2, boot_rng, binary=binary, boot=False)
        shown = ["normal", "Bonett-Price"] if binary else INTERVALS
        mean_est = values.mean(axis=1)
        extra = {"design": name, "zero_share": float(np.mean(values == 0))}
        if paid_share is not None:
            extra.update({"tokens_paid": float(paid_share.mean()),
                          "tokens_paid_of_variant": float(paid_variant.mean()),
                          "compute_paid": float(mean_est.var() * paid_share.mean() / var_full),
                          "compute_paid_vs_variant": float(mean_est.var() * paid_variant.mean()
                                                           / var_full)})
        for interval in shown:
            _, lo, hi = ivs[interval]
            rows.append({**info, **extra, "interval": interval,
                         **pa.score(shared, n, mean_est, lo, hi, tokens, truth, reference)})
    return rows


def group_of(row: pd.Series) -> str:
    if row["kind"] == "symmetrized":
        return "delta = 0"
    if row["kind"] == "tilted":
        return f"delta = {row['delta']:+.0%}"
    return row["pair"].removeprefix("baseline vs ") if row["dataset"] == "qwen" else "same model"


def run(what: str, replicates: int, sizes: list[int], workers: int) -> None:
    kappa = pa.runtime_settings()["kappa"]
    pairs = qwen_worlds(kappa) if what == "qwen" else verified_worlds(kappa)
    jobs = [(s, w, n, replicates, 500 + 100 * i + j, kappa)
            for i, (s, w) in enumerate(pairs) for j, n in enumerate(sizes)]
    print(f"{len(pairs)} worlds x {len(sizes)} batch sizes, {replicates} replicates each",
          flush=True)
    with Pool(workers) as pool:
        rows = [r for part in pool.imap(simulate, jobs) for r in part]
    out = pa.RESULTS / f"paired_ab_warm_{what}.csv"
    pd.DataFrame(rows).to_csv(out, index=False, float_format="%.6g")
    print(f"wrote {out}")


SHOWN = [("full runs", "Bonett-Price"), ("shared, standard", "normal"),
         ("shared, standard", "pseudo-pair"), ("shared, joint", "normal"),
         ("shared, joint", "pseudo-pair"), ("warm, standard", "normal"),
         ("warm, standard", "pseudo-pair"), ("warm, disagreement", "normal"),
         ("full baseline, plain predictor", "normal")]


def summarize() -> pd.DataFrame:
    parts = [pd.read_csv(pa.RESULTS / f"paired_ab_warm_{w}.csv") for w in ["qwen", "verified"]
             if (pa.RESULTS / f"paired_ab_warm_{w}.csv").exists()]
    res = pd.concat(parts, ignore_index=True)
    res["group"] = res.apply(group_of, axis=1)
    keep = pd.Series(list(zip(res["design"], res["interval"]))).isin(SHOWN).to_numpy()
    s = res[keep].groupby(["dataset", "n", "design", "interval", "group"], sort=False).agg(
        worlds=("pair", "size"), delta=("delta", "mean"), coverage=("coverage", "mean"),
        worst_coverage=("coverage", "min"), excludes_0=("excludes_0", "mean"),
        right_sign=("right_sign", "mean"), half_width=("median_half_width", "mean"),
        tokens=("tokens", "mean"), tokens_paid=("tokens_paid", "mean"),
        tokens_paid_of_variant=("tokens_paid_of_variant", "mean"),
        compute=("compute_actual", geo), compute_paid=("compute_paid", geo),
        compute_paid_vs_variant=("compute_paid_vs_variant", geo),
        brier_shared=("brier0_variant_shared", "mean"), brier_warm=("brier0_variant_warm", "mean"),
        zero_share=("zero_share", "mean")).reset_index()
    s.to_csv(pa.RESULTS / "paired_ab_warm_summary.csv", index=False, float_format="%.6g")
    return s


def report(s: pd.DataFrame) -> None:
    """Per dataset and batch size: coverage and power per world group, then costs."""
    for (dataset, n), g in s.groupby(["dataset", "n"], sort=False):
        groups = [x for x in g["group"].unique() if x.startswith("delta")]
        natural = [x for x in g["group"].unique() if not x.startswith("delta")]
        print(f"\n{dataset}, n = {n}: coverage / share excluding 0 ({', '.join(groups)})")
        print("| Design (interval) | " + " | ".join(groups) + " | Tokens, counted | Tokens, paid |")
        print("| --- |" + " --- |" * (len(groups) + 2))
        for design, interval in SHOWN:
            x = g[(g["design"] == design) & (g["interval"] == interval)].set_index("group")
            cells = [f"{x.loc[k, 'coverage']:.0%} / {x.loc[k, 'excludes_0']:.0%}" for k in groups]
            paid = x["tokens_paid"].mean()
            print(f"| {design} ({interval}) | " + " | ".join(cells) +
                  f" | {x['tokens'].mean():.0%} | {'-' if np.isnan(paid) else f'{paid:.1%}'} |")
        print(f"\n{dataset}, n = {n}, natural pairs: coverage / power (right sign)")
        print("| Design (interval) | " + " | ".join(natural) + " |")
        print("| --- |" + " --- |" * len(natural))
        for design, interval in SHOWN:
            x = g[(g["design"] == design) & (g["interval"] == interval)].set_index("group")
            cells = [f"{x.loc[k, 'coverage']:.0%} / {x.loc[k, 'right_sign']:.0%}" for k in natural]
            print(f"| {design} ({interval}) | " + " | ".join(cells) + " |")
        print(f"\n{dataset}, n = {n}: compute (geometric mean over all worlds), half-width")
        print("| Design | Compute, counted | Compute, paid (both arms) | Compute, paid (variant in "
              "full) | Half-width |")
        print("| --- | --- | --- | --- | --- |")
        for design, interval in SHOWN:
            x = g[(g["design"] == design) & (g["interval"] == interval)]
            paid, vs = geo(x["compute_paid"]), geo(x["compute_paid_vs_variant"])
            paid_s = "-" if np.isnan(paid) else f"{paid:.0%}"
            vs_s = "-" if np.isnan(vs) else f"{vs:.0%}"
            print(f"| {design} ({interval}) | {geo(x['compute']):.0%} | {paid_s} | {vs_s} | "
                  f"{x['half_width'].mean():.3f} |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("what", choices=["qwen", "verified", "summary"])
    parser.add_argument("--replicates", type=int, help="per world and batch size (qwen 2000, "
                        "verified 1000)")
    parser.add_argument("--sizes", default="100,500")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.what == "summary":
        s = summarize()
        with pd.option_context("display.width", 250, "display.max_rows", 500):
            report(s)
        print(f"\nwrote {pa.RESULTS / 'paired_ab_warm_summary.csv'}")
        return
    replicates = args.replicates or (2000 if args.what == "qwen" else 1000)
    run(args.what, replicates, [int(n) for n in args.sizes.split(",")], args.workers)


if __name__ == "__main__":
    main()
