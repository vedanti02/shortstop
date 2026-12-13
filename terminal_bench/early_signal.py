"""Step 8b: is there early signal in Terminal-Bench 2.0 runs? Development agents only.

    .venv/bin/python -I terminal_bench/early_signal.py            # after convert_tb2.py run
    .venv/bin/python -I terminal_bench/early_signal.py --summarize  # tables from saved predictions

The SWE-bench measurement (predictor/README.md, Check 2 and the deep dive, section 4) repeated on
Terminal-Bench, with the decision rule fixed in FEASIBILITY.md (6d) before any of this was run:

    like SWE-bench   unresolved share one step before the end >= 80% and skill at 50% <= 10%
    early signal     unresolved share <= 65% or skill at 50% >= 20%
    inconclusive     anything in between

Who is used. The 32 development agents of terminal_bench/split.csv (frozen, seed 20261212),
without Wecode GPT-5.5, which the user excluded from everything. Test agents are never read:
not their steps, features, trials or outcomes. History agents (tiers 3-4) supply outcomes for the
task history only.

Predictor. LightGBM with train_lgbm.py's settings (2 threads on the shared machine), trained on the
other development agents and scored on one held-out twin group at a time (near-identical
submissions leave together). Features (step_features_tb2.py): train_lgbm.py's base and process
counts, the Terminal-Bench additions (exit codes logged, shell errors, check runs), time (elapsed
seconds and their share of the task's time limit, which is the longest agent run among timed-out
development trials of the task), and the task history: the task's solve rate over other agents
(each agent's mean over its trials, averaged over agents). No reference-solution input.

Task history is cross-fitted: the held-out agents' rows get the rate over every training and
history agent; a training row gets the rate over the history agents and the other half of the
training agents (twin groups split as a whole), so no row ever sees its own outcome or its twin's.

Measures, per agent and then the mean over agents as on SWE-bench:
    Brier skill    1 - Brier(after a share of the run's steps) / Brier(step 0), at 10, 25, 50, 75%
                   (predictor/evaluate.py's signal_table)
    resolved       the same by share of the run's tokens, and one step before the end
                   (predictor/deep_dive.py's analysis_arrival); unresolved = 1 - resolved
Variants: without the time features; agents whose logs show exit codes against those whose logs
do not (the Terminus family reads a tmux screen; dakou's chat log).

Output: terminal_bench/results/early_signal_by_agent.csv, early_signal_summary.csv,
early_signal_importance.csv; predictions in data/tb2/early_signal/.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "predictor"))
sys.path.insert(0, str(HERE))
import train_lgbm
from convert_tb2 import EXCLUDE, SPECS, canonical_tasks
from deep_dive import analysis_arrival
from evaluate import signal_table

OUT = HERE.parent / "data" / "tb2"
PRED = OUT / "early_signal"
RESULTS = HERE / "results"
SEED = 0
FRACTIONS = [0.1, 0.25, 0.5, 0.75]
BASE = [c for c in train_lgbm.BASE if c != "task_rate"]
EXTRA = ["exit_codes_logged", "shell_errors", "last_shell_error", "check_runs", "last_check_status",
         "steps_since_check"]
TIME = ["elapsed_s", "time_share"]
HISTORY = ["task_rate"]
VARIANTS = {"all": BASE + train_lgbm.PROCESS + EXTRA + TIME + HISTORY,
            "no_time": BASE + train_lgbm.PROCESS + EXTRA + HISTORY}
train_lgbm.PARAMS["num_threads"] = 2  # shared machine


def roles() -> tuple[list[str], list[str], dict[str, str]]:
    split = pd.read_csv(HERE / "split.csv")
    split = split[~split["submission"].isin(EXCLUDE)]
    dev = sorted(split.loc[split["role"] == "dev", "submission"])
    history = sorted(split.loc[split["role"] == "history", "submission"])
    test = set(split.loc[split["role"] == "test", "submission"])
    assert not (set(dev) | set(history)) & test
    return dev, history, dict(zip(split["submission"], split["group"]))


def load(dev: list[str]) -> pd.DataFrame:
    frames = []
    for a in dev:
        f = pd.read_pickle(OUT / "features" / f"{a}.pkl")
        f[["task_id", "agent"]] = f[["task_id", "agent"]].astype(str)
        frames.append(f)
    feats = pd.concat(frames, ignore_index=True)
    feats["task"] = feats["task_id"].str.split("@").str[0]
    # the task's agent time limit: the longest agent run among timed-out development trials
    trials = pd.concat([pd.read_parquet(OUT / "trials" / f"{a}.parquet") for a in dev], ignore_index=True)
    hit = trials[trials["exception"] == "AgentTimeoutError"].dropna(subset=["agent_exec_s"])
    limit = hit.groupby("task")["agent_exec_s"].median()
    feats["time_share"] = feats["elapsed_s"] / feats["task"].map(limit)
    limit.rename("limit_s").to_csv(RESULTS / "early_signal_time_limits.csv")
    return feats


def task_means(dev: list[str], history: list[str]) -> pd.DataFrame:
    """Each allowed agent's mean outcome on each task (tasks x agents); never test agents."""
    o = pd.read_parquet(OUT / "outcomes.parquet", columns=["submission", "task", "outcome"])
    o = o[o["submission"].isin(set(dev) | set(history))]
    o["task"] = canonical_tasks(o["task"])
    return o.groupby(["task", "submission"])["outcome"].mean().unstack("submission")


def fold_predictions(feats: pd.DataFrame, means: pd.DataFrame, dev: list[str], history: list[str],
                     group: dict[str, str], cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    groups = sorted({group[a] for a in dev})
    parts, gains = [], []
    for i, g in enumerate(groups):
        t0 = time.time()
        held = [a for a in dev if group[a] == g]
        train_agents = [a for a in dev if group[a] != g]
        train_groups = sorted({group[a] for a in train_agents})
        perm = np.random.default_rng(SEED + i).permutation(train_groups)
        halves = [set(perm[::2]), set(perm[1::2])]
        train = feats[feats["agent"].isin(train_agents)].copy()
        rate = pd.Series(np.nan, index=train.index)
        for mine, other in [(halves[0], halves[1]), (halves[1], halves[0])]:
            other_agents = [a for a in train_agents if group[a] in other] + history
            is_mine = train["agent"].map(group).isin(mine)
            rate[is_mine] = train.loc[is_mine, "task"].map(means[other_agents].mean(axis=1))
        train["task_rate"] = rate
        test = feats[feats["agent"].isin(held)].copy()
        test["task_rate"] = test["task"].map(means[train_agents + history].mean(axis=1))
        model = train_lgbm.fit(train, cols, None, SEED)
        test["f"] = model.predict(test[cols], num_iteration=model.best_iteration)
        parts.append(test[["agent", "task_id", "k", "next_cost", "outcome", "f"]])
        gain = model.feature_importance("gain")
        gains.append(pd.Series(gain / gain.sum(), index=cols, name=g))
        print(f"  {i + 1}/{len(groups)} {g}: {len(train)} training rows, {model.best_iteration} trees, "
              f"{time.time() - t0:.0f}s", flush=True)
    return pd.concat(parts, ignore_index=True), pd.concat(gains, axis=1).mean(axis=1).rename("gain_share")


def per_agent(pred: pd.DataFrame, path: Path) -> pd.DataFrame:
    steps = signal_table(pred).set_index("agent")
    tokens = analysis_arrival(path, "tb2").drop(columns="predictor").set_index("agent")
    tokens = tokens.rename(columns=lambda c: f"tok_{c}")
    out = steps.join(tokens)
    out["unresolved_last"] = 1 - out["tok_resolved_last_step"]
    first = pred[pred["k"] == 0]
    out["rate"] = first.groupby("agent")["outcome"].mean()
    out["runs"] = first.groupby("agent").size()
    out["steps"] = pred.groupby("agent").size()
    out["exit_codes_logged"] = [SPECS[a][4] for a in out.index]
    return out


def diagnose(feats: pd.DataFrame, means: pd.DataFrame, dev: list[str], history: list[str],
             group: dict[str, str], held_out: pd.DataFrame) -> pd.DataFrame:
    """Why the skill has the sign it has; reported next to the verdict, never used to change it.

    in-sample   one model trained on every development agent (task history cross-fitted as for
                training rows) and scored on the same runs: what the in-run features could give
                if the agent were known, an optimistic bound
    drift       held-out predictions minus outcomes, averaged at each point of the run: a
                prediction that moves away from the agent's true rate as the run goes on
    """
    groups = sorted({group[a] for a in dev})
    perm = np.random.default_rng(SEED).permutation(groups)
    halves = [set(perm[::2]), set(perm[1::2])]
    data = feats.copy()
    rate = pd.Series(np.nan, index=data.index)
    for mine, other in [(halves[0], halves[1]), (halves[1], halves[0])]:
        other_agents = [a for a in dev if group[a] in other] + history
        is_mine = data["agent"].map(group).isin(mine)
        rate[is_mine] = data.loc[is_mine, "task"].map(means[other_agents].mean(axis=1))
    data["task_rate"] = rate
    cols = VARIANTS["all"]
    model = train_lgbm.fit(data, cols, None, SEED)
    data["f"] = model.predict(data[cols], num_iteration=model.best_iteration)
    path = PRED / "predictions_insample.pkl"
    data[["agent", "task_id", "k", "next_cost", "outcome", "f"]].to_pickle(path)
    insample = per_agent(pd.read_pickle(path), path)
    rows = [{"diagnostic": "in-sample skill at 50% (mean over agents)", "value": insample["skill_0.5"].mean()},
            {"diagnostic": "in-sample unresolved one step before the end", "value": insample["unresolved_last"].mean()}]
    p = held_out.copy()
    p["T"] = p.groupby(["agent", "task_id"])["k"].transform("max") + 1
    for frac in [0.0, 0.25, 0.5, 0.75]:
        pick = p[p["k"] == np.floor(frac * p["T"])]
        drift = (pick["f"] - pick["outcome"]).groupby(pick["agent"]).mean()
        rows.append({"diagnostic": f"held-out mean (f - y) at {frac:.0%} of the run", "value": drift.mean()})
    last = p[p["k"] == p["T"] - 1]
    rows.append({"diagnostic": "held-out mean (f - y) one step before the end",
                 "value": (last["f"] - last["outcome"]).groupby(last["agent"]).mean().mean()})
    return pd.DataFrame(rows)


def verdict(skill50: float, unresolved: float) -> str:
    if unresolved >= 0.80 and skill50 <= 0.10:
        return "like SWE-bench"
    if unresolved <= 0.65 or skill50 >= 0.20:
        return "early signal"
    return "inconclusive"


def summarize(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for variant, t in tables.items():
        subsets = {"all development agents": t, "exit codes logged": t[t["exit_codes_logged"]],
                   "exit codes not logged": t[~t["exit_codes_logged"]]}
        for subset, s in subsets.items():
            if not len(s):
                continue
            row = {"variant": variant, "agents": subset, "n": len(s), "brier_0": s["brier_0.0"].mean(),
                   "auc_0": s["auc_0.0"].mean()}
            for frac in FRACTIONS:
                row[f"skill_{frac}"] = s[f"skill_{frac}"].mean()
                row[f"skill_{frac}_median"] = s[f"skill_{frac}"].median()
                row[f"tok_resolved_{frac}"] = s[f"tok_resolved_{frac}"].mean()
            row["tok_resolved_0.9"] = s["tok_resolved_0.9"].mean()
            row["unresolved_last"] = s["unresolved_last"].mean()
            row["unresolved_last_median"] = s["unresolved_last"].median()
            # pooled over agents: ratio of summed Brier scores, a check on the per-agent mean
            row["unresolved_last_pooled"] = s["tok_brier_last_step"].sum() / s["tok_brier_0.0"].sum()
            row["skill_0.5_pooled"] = 1 - s["brier_0.5"].sum() / s["brier_0.0"].sum()
            row["verdict"] = verdict(row["skill_0.5"], row["unresolved_last"])
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--summarize", action="store_true", help="only rebuild the tables from saved predictions")
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    parser.add_argument("--diagnose", action="store_true", help="also the in-sample fit and the drift table")
    args = parser.parse_args()
    dev, history, group = roles()
    unconverted = [a for a in dev if not (OUT / "features" / f"{a}.pkl").exists()]
    if unconverted:  # not converted: their outcomes still count as task history
        print(f"no step features for {unconverted}: used as task history only")
        dev, history = [a for a in dev if a not in unconverted], sorted(history + unconverted)
    PRED.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    print(f"{len(dev)} development agents, {len(history)} history agents (test agents and {sorted(EXCLUDE)} unused)")
    tables, importance = {}, []
    if not args.summarize:
        feats = load(dev)
        means = task_means(dev, history)
        print(f"{len(feats)} feature rows, {feats.groupby(['agent', 'task_id']).ngroups} runs; "
              f"task history over {means.shape[1]} agents and {means.shape[0]} tasks", flush=True)
    for variant in args.variants:
        path = PRED / f"predictions_{variant}.pkl"
        if not args.summarize:
            print(f"variant {variant}: {len(VARIANTS[variant])} features", flush=True)
            pred, gain = fold_predictions(feats, means, dev, history, group, VARIANTS[variant])
            pred.to_pickle(path)
            importance.append(gain.rename(variant))
        pred = pd.read_pickle(path)
        tables[variant] = per_agent(pred, path)
    by_agent = pd.concat({v: t for v, t in tables.items()}, names=["variant", "agent"]).reset_index()
    by_agent.to_csv(RESULTS / "early_signal_by_agent.csv", index=False)
    summary = summarize(tables)
    summary.to_csv(RESULTS / "early_signal_summary.csv", index=False)
    if importance:
        pd.concat(importance, axis=1).sort_values("all", ascending=False).to_csv(RESULTS / "early_signal_importance.csv")
    if args.diagnose and not args.summarize:
        diag = diagnose(feats, means, dev, history, group, pd.read_pickle(PRED / "predictions_all.pkl"))
        diag.to_csv(RESULTS / "early_signal_diagnostics.csv", index=False)
        print(diag.round(3).to_string(index=False))
    pd.set_option("display.width", 220)
    cols = ["variant", "agents", "n", "brier_0", "auc_0", "skill_0.1", "skill_0.25", "skill_0.5", "skill_0.75",
            "unresolved_last", "unresolved_last_median", "unresolved_last_pooled", "verdict"]
    print(summary[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
