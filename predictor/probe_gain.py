"""How much compute mid-run test probes save on real runs, with error bars that stay valid.

    python -I predictor/probe_gain.py            # runs and probes from data/probes/ (probes.py)

Inputs: the runs as tool_ab/convert.py writes them (data/probes/qwen-baseline.jsonl) and the probe
table of probes.py (data/probes/probe_steps.pkl): at each step, whether the hidden tests pass on the
agent's code as it stands (none before the agent changes anything). Two starting predictors, both
trained only on the 37 mini-swe-agent agents of SWE-bench Verified (Qwen is not one of them):

    known tasks   data/predictor/runtime/all, which knows each task's solve rate among the 37 agents
    new tasks     LightGBM without the solve rate (gold_notask), trained like new_tasks.py on the 37
                  agents' runs of tasks in the other repository folds: it never saw a run of the task

Each also gets the probe through a logistic regression on [logit f, probe passed, probe failed]
fitted on the other runs (5 folds of tasks, each run weighted equally), so no run's own outcome
sets its predictions; "probe only" uses a constant first guess instead of a predictor. Compute is
the tracking policy's variance x cost relative to full runs (stopping.exact_moments, floor 0.05) at
each predictor's best kappa on these runs (the same advantage for every row); coverage of the 95%
interval is simulated with resampled tasks. Which tasks share a fold of the cross-fit moves
compute by a few points on 100 runs, so every number is a mean over --seeds fold seeds
(results/probe_gain_seeds.csv has each seed), with how often the probe beats recalibration alone.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "coverage"))
import optimal_policy as op
import stopping
from experiments import interval_stats, pad_runs, sample_estimates
from new_tasks import REPO_FOLDS, fit_new_tasks, task_folds
from runtime import Runtime, as_dict, shift_probabilities
from train_lgbm import GROUPS

from shortstop import load_trajectories

DATA = HERE.parent / "data" / "probes"
FLOOR = 0.05
FRACTIONS = [0.0, 0.25, 0.5, 0.75]


def feature_rows(rt: Runtime, runs: dict) -> pd.DataFrame:
    """Rows k = 0..T-1 per run, as tool_ab_check.predict_runs builds them, with every feature kept."""
    rows = []
    for (task, agent), steps in sorted(runs.items()):
        state = rt.tracker(task)
        for step in steps:
            d = as_dict(step)
            rows.append({**state.row(), "agent": agent, "task_id": task,
                         "next_cost": d["tokens_in"] + d["tokens_out"], "outcome": d["outcome"]})
            state.update(d)
    return pd.DataFrame(rows)


def known_task_predictions(rt: Runtime, x: pd.DataFrame) -> np.ndarray:
    task = x["task_id"].str.split("@").str[0]
    x = x.assign(task_rate=task.map(rt.meta["task_rate"]).fillna(rt.meta["default_task_rate"]),
                 task_cost=task.map(rt.meta["task_cost"]).fillna(rt.meta["default_task_cost"]))
    f = np.mean([m.predict(x[rt.meta["success_features"]]) for m in rt.success_models], axis=0)
    return shift_probabilities(f)


def new_task_predictions(x: pd.DataFrame, data: Path, seed: int) -> np.ndarray:
    """gold_notask LightGBM per repository fold, trained on the 37 agents' runs of the other folds."""
    features = pd.read_pickle(data / "features_rich.pkl")
    features["task"] = features["task_id"].str.split("@").str[0]
    features["task_fold"] = task_folds(features["task"]).to_numpy()
    cols = GROUPS["gold_notask"]
    missing = [c for c in cols if c not in x.columns]
    if missing:
        raise SystemExit(f"runtime feature rows lack {missing}")
    fold = task_folds(x["task_id"].str.split("@").str[0]).to_numpy()
    f = np.full(len(x), np.nan)
    for j in range(len(REPO_FOLDS)):
        if not (fold == j).any():
            continue
        model = fit_new_tasks(features[features["task_fold"] != j], cols, seed)
        f[fold == j] = model.predict(x.loc[fold == j, cols], num_iteration=model.best_iteration)
    return f


def token_shares(x: pd.DataFrame) -> dict:
    """The most a probe could save: the share of all tokens spent in passing runs, and in passing
    runs from the step on which the probe always shows the final outcome."""
    total = x["next_cost"].sum()
    passing = x[x["outcome"] == 1]
    settled = 0.0
    for _, g in passing.groupby("task_id"):
        g = g.sort_values("k")
        wrong = np.where(g["probe"].fillna(0).to_numpy() != g["outcome"].to_numpy())[0]
        settled += g["next_cost"].iloc[0 if len(wrong) == 0 else wrong[-1] + 1:].sum()
    runs = x.groupby("task_id").agg(outcome=("outcome", "first"), steps=("k", "size"))
    return {"tokens in passing runs": passing["next_cost"].sum() / total,
            "tokens in passing runs after the probe settles": settled / total,
            "steps per passing run": runs.loc[runs["outcome"] == 1, "steps"].mean(),
            "steps per failing run": runs.loc[runs["outcome"] == 0, "steps"].mean()}


def with_probe(rows: pd.DataFrame, base: np.ndarray, seed: int, probe: bool = True) -> np.ndarray:
    """Cross-fitted logistic regression of the outcome on [logit base, probe passed, probe failed];
    with probe=False on logit base alone, which only recalibrates the predictor to this agent."""
    z = np.log(np.clip(base, 1e-4, 1 - 1e-4) / (1 - np.clip(base, 1e-4, 1 - 1e-4)))
    columns = [z, (rows["probe"] == 1).to_numpy(), (rows["probe"] == 0).to_numpy()] if probe else [z]
    return cross_fit(rows, np.column_stack(columns).astype(float), seed)


def cross_fit(rows: pd.DataFrame, X: np.ndarray, seed: int) -> np.ndarray:
    """Out-of-fold predictions of a logistic regression of the outcome on X: 5 folds of tasks, each
    run weighted equally, so no run's own outcome sets its predictions (also jev_judge.py gain)."""
    y = rows["outcome"].to_numpy()
    w = 1 / rows.groupby("task_id")["k"].transform("size").to_numpy()
    tasks = np.array(sorted(rows["task_id"].unique()))
    fold_of = dict(zip(tasks, np.random.default_rng(seed).permutation(len(tasks)) % 5))
    folds = rows["task_id"].map(fold_of).to_numpy()
    out = np.empty(len(rows))
    for m in range(5):
        fit = folds != m
        model = LogisticRegression(C=100.0, max_iter=1000).fit(X[fit], y[fit], sample_weight=w[fit])
        out[~fit] = model.predict_proba(X[~fit])[:, 1]
    return np.clip(out, 1e-4, 1 - 1e-4)


def score(rows: pd.DataFrame, f: np.ndarray, replicates: int, seed: int) -> dict:
    g = rows.assign(f=f)
    F, cost = pad_runs(g)
    computes = [op.relative_compute(F, cost, stopping.reach_tracking(F, kappa, FLOOR)) for kappa in op.KAPPAS]
    best = int(np.argmin(computes))
    reach = stopping.reach_tracking(F, op.KAPPAS[best], FLOOR)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(F), (replicates, len(F)))
    stats = interval_stats(sample_estimates(F, reach, idx, rng), F[:, -1].mean())
    _, run_cost = stopping.exact_moments(F, cost, reach)
    out = {"compute": computes[best], "kappa": op.KAPPAS[best], "coverage": stats["coverage"],
           "tokens spent": run_cost.mean() / cost.sum(axis=1).mean()}
    g["T"] = g.groupby("task_id")["k"].transform("max") + 1
    for frac in FRACTIONS:
        pick = g[g["k"] == np.floor(frac * g["T"]).astype(int)]
        out[f"AUC at {frac:.0%}"] = roc_auc_score(pick["outcome"], pick["f"]) if pick["outcome"].nunique() == 2 else np.nan
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", type=Path, default=DATA / "qwen-baseline.jsonl")
    parser.add_argument("--steps", type=Path, default=DATA / "probe_steps.pkl")
    parser.add_argument("--runtime", type=Path, default=HERE.parent / "data" / "predictor" / "runtime" / "all")
    parser.add_argument("--data", type=Path, default=HERE.parent / "data" / "swebench_verified")
    parser.add_argument("--replicates", type=int, default=500, help="coverage replicates per fold seed")
    parser.add_argument("--seeds", type=int, default=20, help="fold seeds of the cross-fitted regression")
    args = parser.parse_args()

    rt = Runtime.load(args.runtime)
    x = feature_rows(rt, load_trajectories(args.runs))
    probes = pd.read_pickle(args.steps).rename(columns={"task": "task_id"})[["task_id", "k", "probe"]]
    x = x.merge(probes, on=["task_id", "k"], how="left")
    print(f"{x['task_id'].nunique()} runs, {len(x)} steps, resolve rate "
          f"{x.groupby('task_id')['outcome'].first().mean():.3f}, {x['probe'].notna().mean():.0%} of steps with a probe")

    shares = token_shares(x)
    print("; ".join(f"{k} {v:.0%}" if v < 1 else f"{k} {v:.0f}" for k, v in shares.items()))
    pd.Series(shares).to_csv(HERE / "results" / "probe_tokens.csv", header=["value"])

    known = known_task_predictions(rt, x)
    new = new_task_predictions(x, args.data, 0)
    constant = np.full(len(x), x.groupby("task_id")["outcome"].first().mean())
    fixed = {"known tasks (solve rate of 37 agents)": known, "new tasks (no solve rate)": new}
    fitted = {"known tasks, recalibrated": (known, False), "known tasks, recalibrated + probe": (known, True),
              "new tasks, recalibrated": (new, False), "new tasks, recalibrated + probe": (new, True),
              "probe only (constant first guess)": (constant, True)}
    rows = x[["agent", "task_id", "k", "next_cost", "outcome"]]
    per_seed = []
    for seed in range(args.seeds):
        for name, f in fixed.items():
            per_seed.append({"variant": name, "seed": seed, **score(rows, f, args.replicates, seed)})
        for name, (base, probe) in fitted.items():
            f = with_probe(x, base, seed, probe=probe)
            per_seed.append({"variant": name, "seed": seed, **score(rows, f, args.replicates, seed)})
    per = pd.DataFrame(per_seed)
    per.to_csv(HERE / "results" / "probe_gain_seeds.csv", index=False)
    table = per.drop(columns="seed").groupby("variant", sort=False).mean()
    table.insert(1, "compute sd over seeds", per.groupby("variant", sort=False)["compute"].std())
    wide = per.pivot(index="seed", columns="variant", values="compute")
    for b in ("known tasks", "new tasks"):
        helps = (wide[f"{b}, recalibrated + probe"] < wide[f"{b}, recalibrated"]).sum()
        table.loc[f"{b}, recalibrated + probe", "seeds where the probe helps"] = helps
    print(f"means over {args.seeds} fold seeds:")
    print(table.round(3).to_string())
    out = HERE / "results" / "probe_gain.csv"
    table.to_csv(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
