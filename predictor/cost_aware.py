"""Learned inputs for the stopping policy: remaining cost and expected error, trained per held-out agent.

    python predictor/cost_aware.py                      # SWE-bench Verified, gold LightGBM
    python predictor/cost_aware.py --features data/rebench_lb/features_rich.pkl \
        --predictions data/predictor/rebench_lb/predictions_gold_loao.pkl --name cost_aware_rebench
    python predictor/cost_aware.py --features data/openhands_folds/features_rich.pkl \\
        --predictions data/predictor/openhands/predictions_gold_notask_loao.pkl \\
        --name openhands_cost_aware --no-task-features     # OpenHands, folds of tasks as agents
    python predictor/cost_aware.py --predictions data/predictor/predictions_process_loao.pkl \\
        --cost-features process --name cost_aware_process --threads 4    # no reference-fix input
    python predictor/cost_aware.py --predictions data/predictor/predictions_gold_temporal.pkl \\
        --split temporal --name cost_aware_temporal --threads 4          # earlier agents only

By Theorem 1 (coverage/THEORY.md) the optimal reach probability grows with the expected squared
error of the current prediction and shrinks with the expected cost still to come. Vedanti's
tracking rule uses f (1 - f) for the first and ignores the second; learned tracking estimates
both on a coarse state (step bin, prediction decile). Run costs vary a lot (coefficient of
variation 1.3 across a single agent's tasks), and a rule told each run's true remaining cost
cuts compute from 52.6% to 45.1% (geometric mean over held-out agents).

Two LightGBM regressions, trained on the other agents only, supply those inputs from the
features available at each step:

    remaining cost   log(1 + tokens still to be spent in the run)
    expected error   (Y - f)^2 of the held-out LightGBM prediction f

plus, as a feature, how expensive the task was for the other agents (cross-fitted for the
training rows). The predicted remaining cost is divided by its mean at step 0 over the
agent's runs, so only relative costs matter (in a live evaluation, the mean over tasks seen).

Policies (running minimum, reach floor 0.05, kappa tuned on the other agents):
    tracking                    kappa * sqrt(f (1 - f))
    + learned error             kappa * sqrt(e_hat)
    + predicted cost            kappa * sqrt(f (1 - f) / r_hat)
    + learned error and cost    kappa * sqrt(e_hat / r_hat)
    + true remaining cost       kappa * sqrt(f (1 - f) / r)                (bound)

Options for the robustness checks (predictor/results/robustness.md); the defaults are unchanged:
    --cost-features process   the two regressions use train_lgbm.py's process features only. The
                              default gold group adds the reference-solution checks and three
                              static columns that also come from the reference fix (gold_lines,
                              gold_files_n, f2p_n). With predictions from train_lgbm.py
                              --features process, no input of the pipeline then uses the fix.
    --split temporal          each agent's regressions, its task solve rate and task cost, and
                              the kappa tuning use only agents submitted earlier (names start
                              with the date), as train_lgbm.py --split temporal does for the
                              predictor. The cost model also learns from the earliest agents,
                              which have no temporal predictions; the error model needs one, so
                              it uses the earlier agents that have one, and while fewer than two
                              do, e_hat falls back to f (1 - f). Agents with fewer than
                              --min-tune-agents earlier agents to tune kappa on are left out of
                              the policy table (their inputs are still written).
    --threads N               LightGBM threads (default: train_lgbm.py's 12)

Output: predictor/results/cost_aware.csv and data/predictor/cost_aware_inputs.pkl
"""

from __future__ import annotations

import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "coverage"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import optimal_policy as op
from experiments import interval_stats, sample_estimates
from train_lgbm import GROUPS, PARAMS, add_task_rate, crossfit_task_rate

FLOOR = 0.05
KAPPAS = np.geomspace(0.01, 3.0, 40)
MAX_TRAIN_ROWS = 400_000
REG = {**{k: v for k, v in PARAMS.items() if k != "objective"}, "objective": "regression"}


def geo(x) -> float:
    return float(np.exp(np.mean(np.log(x))))


def training_agents(agent: str, agents: list[str], split: str = "loao") -> list[str]:
    """The agents whose runs may inform `agent`'s models and tuning: every other agent (loao), or
    only those submitted earlier (temporal; names start with the date, as in train_lgbm.py)."""
    if split == "temporal":
        return [b for b in agents if b[:8] < agent[:8]]
    if split != "loao":
        raise ValueError(f"unknown split: {split}")
    return [b for b in agents if b != agent]


def input_columns(features: str = "gold", task_features: bool = True) -> tuple[list[str], list[str]]:
    """Columns of the remaining-cost and the expected-error regression, from a feature group of
    train_lgbm.py: "gold" (the default) or "process", which has no reference-solution column."""
    cols = [c for c in GROUPS[features] if task_features or c != "task_rate"]
    extra = ["task_cost"] if task_features else []
    return cols + extra, cols + extra + ["f"]


def prepare(features: Path, predictions: Path,
            how: str = "inner") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """how="left" keeps the runs of agents without predictions (f missing), for training only."""
    feats = pd.read_pickle(features)
    pred = pd.read_pickle(predictions)[["agent", "task_id", "k", "f"]]
    d = feats.merge(pred, on=["agent", "task_id", "k"], how=how).sort_values(["agent", "task_id", "k"])
    d["task"] = d["task_id"].str.split("@").str[0]  # repeated runs share a task
    run = d.groupby(["agent", "task_id"], sort=False)["next_cost"]
    d["remaining"] = run.transform(lambda s: s[::-1].cumsum()[::-1])  # cost of steps k+1..T
    d["log_remaining"] = np.log1p(d["remaining"])
    d["sq_err"] = (d["outcome"] - d["f"]) ** 2
    d = d.reset_index(drop=True)
    outcomes = d[d["k"] == 0].pivot_table(index="task", columns="agent", values="outcome", aggfunc="mean")
    run_cost = d.groupby(["agent", "task_id", "task"])["next_cost"].sum().clip(lower=1)
    rel_log_cost = np.log(run_cost).groupby(["task", "agent"]).mean().unstack("agent")
    rel_log_cost = rel_log_cost - rel_log_cost.mean()  # each agent's tasks relative to its average
    return d, outcomes, rel_log_cost


def task_cost(rows: pd.DataFrame, rel_log_cost: pd.DataFrame, agents: list[str], crossfit: bool,
              seed: int = 0) -> pd.Series:
    """How expensive the task was for other agents (relative log cost); cross-fitted for training."""
    if not crossfit:
        return rows["task"].map(rel_log_cost[agents].mean(axis=1))
    perm = np.random.default_rng(seed).permutation(agents)
    halves = [list(perm[::2]), list(perm[1::2])]
    out = pd.Series(np.nan, index=rows.index)
    for mine, other in [(halves[0], halves[1]), (halves[1], halves[0])]:
        m = rows["agent"].isin(mine)
        out[m] = rows.loc[m, "task"].map(rel_log_cost[other].mean(axis=1))
    return out


def fit_reg(train: pd.DataFrame, cols: list[str], target: str, seed: int = 0) -> lgb.Booster:
    agents = sorted(train["agent"].unique())
    if len(agents) < 2:
        raise ValueError("early stopping holds out whole agents: need at least two")
    # 4 of the 36 other Verified agents (as before); 1 of the 4 other folds of OpenHands tasks
    n_valid = min(4, max(1, len(agents) // 4))
    valid = set(np.random.default_rng(seed).choice(agents, size=n_valid, replace=False))
    is_valid = train["agent"].isin(valid).to_numpy()
    dtr = lgb.Dataset(train.loc[~is_valid, cols], train.loc[~is_valid, target])
    dva = lgb.Dataset(train.loc[is_valid, cols], train.loc[is_valid, target])
    return lgb.train({**REG, "seed": seed}, dtr, 2000, valid_sets=[dva],
                     callbacks=[lgb.early_stopping(50, verbose=False)])


def learn_inputs(d, outcomes, rel_log_cost, task_features: bool = True, features: str = "gold",
                 split: str = "loao") -> pd.DataFrame:
    """task_features=False leaves out the task's solve rate and cost among the other agents, which
    are undefined when every run comes from one model (openhands_predictor.py). features is the
    regressions' feature group (input_columns); split says which agents train them
    (training_agents). Inputs are made for the agents that have predictions."""
    agents = sorted(outcomes.columns)
    scored = sorted(d.loc[d["f"].notna(), "agent"].unique())
    cost_cols, err_cols = input_columns(features, task_features)
    parts = []
    for a in scored:
        others = training_agents(a, agents, split)
        train = d[d["agent"].isin(others)]
        if len(train) > MAX_TRAIN_ROWS:
            train = train.sample(MAX_TRAIN_ROWS, random_state=0)
        train = train.copy()
        train["task_rate"] = crossfit_task_rate(train, outcomes, others)
        train["task_cost"] = task_cost(train, rel_log_cost, others, crossfit=True)
        test = d[d["agent"] == a].copy()
        test["task_rate"] = add_task_rate(test, outcomes, others, leave_own_out=False)
        test["task_cost"] = task_cost(test, rel_log_cost, others, crossfit=False)
        m_cost = fit_reg(train, cost_cols, "log_remaining")
        test["r_hat"] = np.expm1(m_cost.predict(test[cost_cols], num_iteration=m_cost.best_iteration)).clip(min=1.0)
        err_train = train[train["f"].notna()]  # the error model needs a held-out prediction
        if err_train["agent"].nunique() >= 2:
            m_err = fit_reg(err_train, err_cols, "sq_err")
            test["e_hat"] = m_err.predict(test[err_cols], num_iteration=m_err.best_iteration).clip(1e-4, 1.0)
            err_trees = m_err.best_iteration
        else:  # temporal split, fewer than two earlier agents with predictions
            test["e_hat"] = (test["f"] * (1 - test["f"])).clip(1e-4, 1.0)
            err_trees = "f(1-f)"
        parts.append(test[["agent", "task_id", "k", "f", "next_cost", "outcome", "remaining", "r_hat", "e_hat"]])
        print(f"{a}: remaining-cost corr {np.corrcoef(np.log1p(test['remaining']), np.log(test['r_hat']))[0, 1]:.2f}, "
              f"trees {m_cost.best_iteration}/{err_trees}, {len(others)} training agents", flush=True)
    return pd.concat(parts, ignore_index=True)


def pad(g: pd.DataFrame, col: str, fill: float) -> np.ndarray:
    runs = [x.sort_values("k")[col].to_numpy() for _, x in g.groupby("task_id", sort=True)]
    T = max(len(r) for r in runs)
    out = np.full((len(runs), T), fill)
    for i, r in enumerate(runs):
        out[i, : len(r)] = r
    return out


def policies(inputs: pd.DataFrame, split: str = "loao", min_tune_agents: int = 1) -> pd.DataFrame:
    """Each rule's kappa tuned on training_agents(split) of each agent; agents with fewer than
    min_tune_agents of them are left out."""
    from experiments import pad_runs
    data = {}
    for a, g in inputs.groupby("agent", sort=True):
        F, cost = pad_runs(g)
        r_hat = pad(g, "r_hat", 1.0)
        rem_true = np.cumsum(cost[:, ::-1], axis=1)[:, ::-1]
        scale_hat = r_hat[:, 0].mean()
        data[a] = {"F": F, "cost": cost, "e_hat": pad(g, "e_hat", 1e-4),
                   "r_hat": r_hat / scale_hat, "r_true": rem_true / cost.sum(axis=1).mean()}

    def reach(a, rule, k):
        x = data[a]
        f = np.clip(x["F"][:, :-1], 1e-4, 1 - 1e-4)
        u2 = f * (1 - f)
        t = {"tracking": u2, "+ learned error": x["e_hat"], "+ predicted cost": u2 / x["r_hat"],
             "+ learned error and cost": x["e_hat"] / x["r_hat"],
             "+ true remaining cost": u2 / np.maximum(x["r_true"], 1e-6)}[rule]
        t = np.where(x["cost"] > 0, k * np.sqrt(t), 1.0)
        return np.minimum.accumulate(np.clip(t, FLOOR, 1.0), axis=1)

    rules = ["tracking", "+ learned error", "+ predicted cost", "+ learned error and cost", "+ true remaining cost"]
    agents = sorted(data)
    table = {r: {a: [op.relative_compute(data[a]["F"], data[a]["cost"], reach(a, r, k)) for k in KAPPAS]
                 for a in agents} for r in rules}
    rng = np.random.default_rng(0)
    rows = []
    for a in agents:
        train = training_agents(a, agents, split)
        if len(train) < min_tune_agents:
            print(f"policies: {a} left out, {len(train)} agents to tune kappa on", flush=True)
            continue
        F = data[a]["F"]
        idx = rng.integers(0, len(F), (500, len(F)))
        for r in rules:
            i = int(np.argmin([geo([table[r][b][j] for b in train]) for j in range(len(KAPPAS))]))
            rch = reach(a, r, KAPPAS[i])
            stats = interval_stats(sample_estimates(F, rch, idx, rng), F[:, -1].mean())
            rows.append({"agent": a, "rule": r, "kappa": KAPPAS[i], "relative_compute": table[r][a][i],
                         "coverage": stats["coverage"], "bias": stats["bias"]})
    return pd.DataFrame(rows)


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--features", type=Path, default=Path("data/swebench_verified/features_rich.pkl"))
    parser.add_argument("--predictions", type=Path, default=Path("data/predictor/predictions_gold_loao.pkl"))
    parser.add_argument("--name", default="cost_aware")
    parser.add_argument("--no-task-features", action="store_true",
                        help="leave out the task's solve rate and cost among other agents (one model: "
                             "the OpenHands folds of openhands_predictor.py)")
    parser.add_argument("--cost-features", choices=["gold", "process"], default="gold",
                        help="feature group of the two regressions; process has no reference-fix column")
    parser.add_argument("--split", choices=["loao", "temporal"], default="loao",
                        help="temporal: models, task rate and cost, and kappa from earlier agents only")
    parser.add_argument("--min-tune-agents", type=int, default=5,
                        help="temporal: fewest earlier agents to tune kappa on, for the policy table")
    parser.add_argument("--threads", type=int, help="LightGBM threads (default: train_lgbm.py's)")
    args = parser.parse_args()
    if args.threads:
        REG["num_threads"] = args.threads

    how = "left" if args.split == "temporal" else "inner"  # temporal: the earliest agents train only
    d, outcomes, rel_log_cost = prepare(args.features, args.predictions, how=how)
    inputs = learn_inputs(d, outcomes, rel_log_cost, task_features=not args.no_task_features,
                          features=args.cost_features, split=args.split)
    inputs.to_pickle(f"data/predictor/{args.name}_inputs.pkl")
    res = policies(inputs, args.split, args.min_tune_agents if args.split == "temporal" else 1)
    out = Path(__file__).parent / "results" / f"{args.name}.csv"
    res.to_csv(out, index=False)
    ref = res[res["rule"] == "tracking"].set_index("agent")["relative_compute"]
    s = res.groupby("rule", sort=False).agg(median=("relative_compute", "median"), geo_mean=("relative_compute", geo),
                                            worst=("relative_compute", "max"), coverage=("coverage", "mean"),
                                            worst_coverage=("coverage", "min"))
    s["vs tracking"] = [geo(res[res["rule"] == r].set_index("agent")["relative_compute"] / ref) for r in s.index]
    print(s.round(3).to_string())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
