"""Step 8c: our in-run designs against the step-0 methods on Terminal-Bench 2.0, at matched precision.

    .venv/bin/python -I terminal_bench/replay_tb2.py inputs   # development: held-out predictions + cost model
    .venv/bin/python -I terminal_bench/replay_tb2.py tune     # kappa grids on development agents, both units
    .venv/bin/python -I terminal_bench/replay_tb2.py freeze   # terminal_bench/frozen.json
    .venv/bin/python -I terminal_bench/replay_tb2.py test     # the one evaluation on the 10 test agents
    .venv/bin/python -I terminal_bench/replay_tb2.py irt      # IRT shift test on the test agents
    .venv/bin/python -I terminal_bench/replay_tb2.py report   # tables from the saved results

A wrapper: predictor/baselines.py, cost_aware.py and irt_baselines.py are imported and run
unchanged. What it adds for Terminal-Bench:

Protocol. Development agents (split.csv, frozen; Wecode excluded) are the only agents used to
train, tune and decide anything. The predictor is early_signal.py's LightGBM (all features: counts,
Terminal-Bench additions, time, task history); development agents get its held-out predictions.
The cost model (remaining tokens and expected error, cost_aware.py's regressions with the process
features: no reference-solution input) is trained, for each development agent, on the other
development agents (its twin group left out). kappa (for PPI and PPI++: the share of runs
finished) is tuned on development agents only: each method's kappa for the test agents is the one
with the lowest geometric-mean compute over all development agents. Then everything is written to
frozen.json, the predictor is retrained on all development agents, the test agents' cost model is
trained on all development agents, and the 10 test agents are scored once (1,000 replicates).
History agents only add outcomes to the task history; test agents' outcomes are never used to
predict, tune or build task history.

Resampling unit. Primary: the trial (each run is a unit, resampled with replacement, as
baselines.py does and as on the SWE-rebench leaderboard, whose 110 tasks x 5 runs were treated
the same way). The target is the mean over all of the agent's trials, which is how the leaderboard
scores. Check: the task, with its trials (tasks resampled with replacement and every trial of a
drawn task kept), with a cluster-robust interval (per-task means of the run estimates); this is the
target "the agent's score on tasks like these", and trials of one task are correlated. PPI++ and
stratified PPI++ return only their own plug-in interval, so under the task unit their coverage is
that interval's. Compute at the actual spread needs no interval formula and is exact in both units.
Agents with unequal trials per task keep the first m (the fewest) of each task for this check.

IRT shift test. irt_baselines.py's methods (tinyBenchmarks-style random/anchor selection with IRT,
p-IRT and gp-IRT; TITRATE-style adaptive testing at fixed budgets and stopping at 4 points; IRT +
correction; the plain mean) on the agents x tasks matrix of mean outcomes over trials (running a
task means running all its trials), fitted on development and history agents, scored on the test
agents at task budgets for 89 tasks; ours (in-run, stratified, learned remaining cost) is simulated
on each test agent's fixed runs at a grid of token shares and matched to each method's tokens.

Output: data/tb2/replay/ (inputs, frozen predictor) and terminal_bench/results/tb2_8c_*.csv.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "coverage"))
sys.path.insert(0, str(HERE.parent / "predictor"))
sys.path.insert(0, str(HERE))
import baselines as bl
import cost_aware as ca
import early_signal as es
import irt_baselines as irt
import stopping
import train_lgbm
from balanced import FLOOR, Z, equal_chance_draws

OUT = HERE.parent / "data" / "tb2"
REPLAY = OUT / "replay"
RESULTS = HERE / "results"
FROZEN = HERE / "frozen.json"
METHODS = bl.METHODS
KAPPAS = bl.KAPPAS
TUNE_REPLICATES, TEST_REPLICATES, DEV_REPLICATES = 300, 1000, 500
IRT_BUDGETS = (5, 10, 20, 30, 45)  # tasks of 89 (Verified used 25-200 of 500)
WORKERS = 2
ca.REG["num_threads"] = 2
train_lgbm.PARAMS["num_threads"] = 2


# ---------------------------------------------------------------- who is who

def roles() -> tuple[list[str], list[str], list[str], dict[str, str]]:
    """Development agents with step features, history agents (plus development agents without
    features: outcomes only), test agents, and twin groups."""
    dev, history, group = es.roles()
    split = pd.read_csv(HERE / "split.csv")
    test = sorted(split.loc[split["role"] == "test", "submission"])
    unconverted = [a for a in dev if not (OUT / "features" / f"{a}.pkl").exists()]
    dev = [a for a in dev if a not in unconverted]
    return dev, sorted(history + unconverted), test, group


# ---------------------------------------------------------------- cost model (cost_aware.py's regressions)

def cost_inputs(d: pd.DataFrame, pool: list[str], scored: list[str], group: dict[str, str]) -> pd.DataFrame:
    """cost_aware.learn_inputs with explicit training agents: each scored agent's remaining-cost and
    error models are trained on the pool's agents outside its twin group; the task's solve rate and
    relative cost come from those agents only."""
    d = d.sort_values(["agent", "task_id", "k"]).reset_index(drop=True)
    d["task"] = d["task_id"].str.split("@").str[0]
    run = d.groupby(["agent", "task_id"], sort=False)["next_cost"]
    d["remaining"] = run.transform(lambda s: s[::-1].cumsum()[::-1])
    d["log_remaining"] = np.log1p(d["remaining"])
    d["sq_err"] = (d["outcome"] - d["f"]) ** 2
    base = d[d["agent"].isin(pool)]
    outcomes = base[base["k"] == 0].pivot_table(index="task", columns="agent", values="outcome", aggfunc="mean")
    run_cost = base.groupby(["agent", "task_id", "task"])["next_cost"].sum().clip(lower=1)
    rel = np.log(run_cost).groupby(["task", "agent"]).mean().unstack("agent")
    rel = rel - rel.mean()
    cost_cols, err_cols = ca.input_columns("process", task_features=True)
    parts = []
    for a in scored:
        others = [b for b in pool if group[b] != group[a]]
        train = d[d["agent"].isin(others)]
        if len(train) > ca.MAX_TRAIN_ROWS:
            train = train.sample(ca.MAX_TRAIN_ROWS, random_state=0)
        train = train.copy()
        train["task_rate"] = train_lgbm.crossfit_task_rate(train, outcomes, others)
        train["task_cost"] = ca.task_cost(train, rel, others, crossfit=True)
        test = d[d["agent"] == a].copy()
        test["task_rate"] = train_lgbm.add_task_rate(test, outcomes, others, leave_own_out=False)
        test["task_cost"] = ca.task_cost(test, rel, others, crossfit=False)
        m_cost = ca.fit_reg(train, cost_cols, "log_remaining")
        test["r_hat"] = np.expm1(m_cost.predict(test[cost_cols], num_iteration=m_cost.best_iteration)).clip(min=1.0)
        m_err = ca.fit_reg(train, err_cols, "sq_err")
        test["e_hat"] = m_err.predict(test[err_cols], num_iteration=m_err.best_iteration).clip(1e-4, 1.0)
        parts.append(test[["agent", "task_id", "k", "f", "next_cost", "outcome", "remaining", "r_hat", "e_hat"]])
        corr = np.corrcoef(np.log1p(test["remaining"]), np.log(test["r_hat"]))[0, 1]
        print(f"  cost model {a}: remaining-cost corr {corr:.2f}, {len(others)} training agents", flush=True)
    return pd.concat(parts, ignore_index=True)


def features_with_f(agents: list[str], pred: pd.DataFrame, limits: pd.Series) -> pd.DataFrame:
    frames = []
    for a in agents:
        f = pd.read_pickle(OUT / "features" / f"{a}.pkl")
        f[["task_id", "agent"]] = f[["task_id", "agent"]].astype(str)
        frames.append(f)
    feats = pd.concat(frames, ignore_index=True)
    feats["task"] = feats["task_id"].str.split("@").str[0]
    feats["time_share"] = feats["elapsed_s"] / feats["task"].map(limits)
    if pred is not None:
        feats = feats.merge(pred[["agent", "task_id", "k", "f"]], on=["agent", "task_id", "k"], how="inner")
    return feats


def dev_limits() -> pd.Series:
    return pd.read_csv(RESULTS / "early_signal_time_limits.csv", index_col=0)["limit_s"]


def cmd_inputs() -> None:
    dev, _, _, group = roles()
    pred = pd.read_pickle(es.PRED / "predictions_all.pkl")
    pred = pred[pred["agent"].isin(dev)]
    d = features_with_f(dev, pred, dev_limits())
    print(f"development inputs: {len(dev)} agents, {len(d)} rows", flush=True)
    inputs = cost_inputs(d, dev, dev, group)
    REPLAY.mkdir(parents=True, exist_ok=True)
    inputs.to_pickle(REPLAY / "inputs_dev.pkl")
    print(f"wrote {REPLAY / 'inputs_dev.pkl'}")


# ---------------------------------------------------------------- replays: trial and task units

def task_grid(path: Path) -> dict[str, np.ndarray]:
    """Per agent: (tasks, m) indices into pad_runs' rows (runs sorted by task_id), the first m
    trials of each task, m the fewest any task has."""
    d = pd.read_pickle(path)[["agent", "task_id"]].drop_duplicates()
    grids = {}
    for agent, g in d.groupby("agent", sort=True):
        ids = sorted(g["task_id"])
        tasks = pd.Series([t.split("@")[0] for t in ids])
        groups = [np.flatnonzero(tasks == t) for t in sorted(tasks.unique())]
        m = min(len(x) for x in groups)
        grids[agent] = np.array([x[:m] for x in groups])
    return grids


def run_task(job) -> list[dict]:
    """baselines.run with whole tasks resampled (each with its first m trials) and a cluster-robust
    interval: the variance of the per-task means of the run estimates over the tasks."""
    agent, F, cost, r_rel, G, method, kappa, replicates, seed = job
    rng = np.random.default_rng(seed)
    n_t, m = G.shape
    runs = G.reshape(-1)
    y = F[:, -1]
    target = float(y[runs].mean())
    var_full = float(y[G].mean(axis=1).var() / n_t)  # the full-run mean's variance, tasks resampled
    full_cost = float(cost[runs].sum(axis=1).mean())
    paid_table = np.concatenate([np.zeros((len(F), 1)), np.cumsum(cost, axis=1)], axis=1)
    idx = G[rng.integers(0, n_t, (replicates, n_t))].reshape(replicates, n_t * m)
    if method in bl.POWER_TUNED:  # only their own plug-in interval exists
        mean, v, paid = bl.power_tuned(F, cost, method, float(np.clip(kappa, FLOOR, 1.0)), idx, rng)
        half = Z * np.sqrt(np.maximum(v, 0))
    else:
        reach = bl.reach_of(F, cost, r_rel, method, kappa)
        if method.startswith("stratified") or method.endswith("stratified"):
            if method == "stratified active PPI":
                reach = reach.copy()
                reach[:, 1:] = 1.0
            est, paid, _, _, _ = equal_chance_draws(F, reach, bl.BLOCK, idx, paid_table, rng)
        else:
            table = stopping.estimate_table(F, reach)
            est, paid = np.empty(idx.shape), np.empty(idx.shape)
            u = rng.random(idx.shape)
            for s in range(0, replicates, 50):
                ii = idx[s:s + 50]
                steps = stopping.sample_stop_steps(reach[ii], u[s:s + 50])
                est[s:s + 50], paid[s:s + 50] = table[ii, steps], paid_table[ii, steps]
        per_task = est.reshape(replicates, n_t, m).mean(axis=2)
        mean = per_task.mean(axis=1)
        v = per_task.var(axis=1, ddof=1) / n_t
        half = student_t.ppf(0.975, n_t - 1) * np.sqrt(np.maximum(v, 0))
    return [{"agent": agent, "method": method, "kappa": kappa, "true_rate": target, "unit": "task",
             "tasks": n_t, "trials_per_task": m,
             "relative_compute": float((half.mean() / Z) ** 2 * paid.mean() / (var_full * full_cost)),
             "relative_compute_actual": float(mean.var() * paid.mean() / (var_full * full_cost)),
             "coverage": float((np.abs(mean - target) <= half).mean()),
             "bias": float(mean.mean() - target), "cost_fraction": float(paid.mean() / full_cost)}]


def jobs_for(arrays, grids, agents, kappas: dict, replicates: int, unit: str, tag: int) -> list:
    out = []
    for i, a in enumerate(agents):
        for m in METHODS:
            ks = kappas[a][m] if isinstance(kappas.get(a), dict) else kappas[m]
            for j, k in enumerate(np.atleast_1d(ks)):
                seed = [i, j, tag]
                if unit == "trial":
                    out.append((a, *arrays[a], m, float(k), replicates, seed))
                else:
                    out.append((a, *arrays[a], grids[a], m, float(k), replicates, seed))
    return out


def run_jobs(jobs: list, unit: str) -> pd.DataFrame:
    fn = bl.run if unit == "trial" else run_task
    with multiprocessing.get_context("spawn").Pool(WORKERS) as pool:
        rows = [r for rs in pool.imap(fn, jobs, chunksize=4) for r in rs]
    res = pd.DataFrame(rows)
    res["unit"] = unit
    return res


def cmd_tune() -> None:
    dev, *_ = roles()
    path = REPLAY / "inputs_dev.pkl"
    arrays, grids = bl.load_arrays(path), task_grid(path)
    for unit in ("trial", "task"):
        t0 = time.time()
        grid = {a: {m: KAPPAS for m in METHODS} for a in dev}
        tuning = run_jobs(jobs_for(arrays, grids, dev, grid, TUNE_REPLICATES, unit, 0), unit)
        tuning.to_csv(RESULTS / f"tb2_8c_tuning_{unit}.csv", index=False)
        held = bl.held_out_kappas(tuning, dev, METHODS)  # each development agent: the others' best
        res = run_jobs(jobs_for(arrays, grids, dev, held, DEV_REPLICATES, unit, 1), unit)
        res.to_csv(RESULTS / f"tb2_8c_dev_{unit}.csv", index=False)
        print(f"== development agents, {unit} unit ({time.time() - t0:.0f}s)")
        bl.report(res)


def best_kappas(tuning: pd.DataFrame) -> dict[str, float]:
    """Each method's kappa with the lowest geometric-mean (reported) compute over all agents."""
    g = tuning.assign(log=np.log(tuning["relative_compute"])).groupby(["method", "kappa"])["log"].mean()
    return {m: float(g.loc[m].idxmin()) for m in METHODS}


# ---------------------------------------------------------------- freezing and the test agents

def train_frozen(dev: list[str], history: list[str], group: dict[str, str]):
    """early_signal.py's predictor trained on every development agent, task history cross-fitted
    as for any training row."""
    feats = features_with_f(dev, None, dev_limits())
    means = es.task_means(dev, history)
    groups = sorted({group[a] for a in dev})
    perm = np.random.default_rng(es.SEED).permutation(groups)
    halves = [set(perm[::2]), set(perm[1::2])]
    rate = pd.Series(np.nan, index=feats.index)
    for mine, other in [(halves[0], halves[1]), (halves[1], halves[0])]:
        other_agents = [a for a in dev if group[a] in other] + history
        is_mine = feats["agent"].map(group).isin(mine)
        rate[is_mine] = feats.loc[is_mine, "task"].map(means[other_agents].mean(axis=1))
    feats["task_rate"] = rate
    cols = es.VARIANTS["all"]
    model = train_lgbm.fit(feats, cols, None, es.SEED)
    return model, means, cols


def cmd_freeze() -> None:
    dev, history, test, group = roles()
    kappas = {u: best_kappas(pd.read_csv(RESULTS / f"tb2_8c_tuning_{u}.csv")) for u in ("trial", "task")}
    model, _, cols = train_frozen(dev, history, group)
    REPLAY.mkdir(parents=True, exist_ok=True)
    model.save_model(str(REPLAY / "predictor_frozen.txt"), num_iteration=model.best_iteration)
    cost_cols, err_cols = ca.input_columns("process", task_features=True)
    frozen = {
        "frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split": "terminal_bench/split.csv (seed 20261212), approved by the user",
        "excluded": {"Wecode__GPT-5.5": "trial folders hold copies of the task's tests; excluded by the user"},
        "development_agents": dev, "history_agents": history, "test_agents": test,
        "predictor": {"model": "LightGBM (train_lgbm.fit: 4 validation agents, early stopping 50)",
                      "features": cols, "params": train_lgbm.PARAMS, "seed": es.SEED,
                      "trees": model.best_iteration, "file": "data/tb2/replay/predictor_frozen.txt",
                      "task_history": "mean over development and history agents of each agent's mean outcome "
                                      "on the task; training rows cross-fitted over halves of the twin groups",
                      "time_limits": "terminal_bench/results/early_signal_time_limits.csv (development agents)"},
        "cost_model": {"regressions": "cost_aware.fit_reg: log remaining tokens and squared error",
                       "cost_features": cost_cols, "error_features": err_cols, "params": ca.REG,
                       "trained_on": "all development agents (test agents); other development agents "
                                     "outside the twin group (development agents)"},
        "kappas": kappas, "kappa_rule": "lowest geometric-mean reported compute over development agents",
        "replicates": TEST_REPLICATES, "block": bl.BLOCK, "floor": FLOOR,
        "irt_budgets": list(IRT_BUDGETS),
    }
    FROZEN.write_text(json.dumps(frozen, indent=1, default=str))
    print(f"wrote {FROZEN}: kappas {json.dumps(kappas)}")


def cmd_test() -> None:
    frozen = json.loads(FROZEN.read_text())
    dev, history, test = frozen["development_agents"], frozen["history_agents"], frozen["test_agents"]
    _, _, _, group = roles()
    model = lgb.Booster(model_file=frozen["predictor"]["file"])
    cols = frozen["predictor"]["features"]
    means = es.task_means(dev, history)
    feats = features_with_f(test, None, dev_limits())
    feats["task_rate"] = feats["task"].map(means[dev + history].mean(axis=1))
    feats["f"] = model.predict(feats[cols])
    pred_test = feats[["agent", "task_id", "k", "next_cost", "outcome", "f"]]
    pred_test.to_pickle(REPLAY / "predictions_test.pkl")
    pred_dev = pd.read_pickle(es.PRED / "predictions_all.pkl")
    d = pd.concat([features_with_f(dev, pred_dev[pred_dev["agent"].isin(dev)], dev_limits()),
                   feats.drop(columns=["task_rate"])], ignore_index=True)
    inputs = cost_inputs(d, dev, test, group)
    inputs.to_pickle(REPLAY / "inputs_test.pkl")
    arrays, grids = bl.load_arrays(REPLAY / "inputs_test.pkl"), task_grid(REPLAY / "inputs_test.pkl")
    for unit in ("trial", "task"):
        res = run_jobs(jobs_for(arrays, grids, test, frozen["kappas"][unit], TEST_REPLICATES, unit, 2), unit)
        res.to_csv(RESULTS / f"tb2_8c_test_{unit}.csv", index=False)
        print(f"== test agents, {unit} unit")
        bl.report(res)


# ---------------------------------------------------------------- IRT shift test

def submission_dates() -> pd.Series:
    rows = []
    for p in (HERE.parent / "data" / "tb2_sample" / "submissions" / "terminal-bench" / "2.0").glob("*/*/result.json"):
        try:
            started = json.loads(p.read_text(errors="replace")).get("started_at")
        except (json.JSONDecodeError, OSError):
            continue
        if started:
            rows.append((p.parts[-3], started[:10]))
    return pd.DataFrame(rows, columns=["agent", "date"]).groupby("agent")["date"].min()


def cmd_irt() -> None:
    frozen = json.loads(FROZEN.read_text())
    dev, history, test = frozen["development_agents"], frozen["history_agents"], frozen["test_agents"]
    o = pd.read_parquet(OUT / "outcomes.parquet", columns=["submission", "task", "outcome"])
    o = o[o["submission"].isin(set(dev) | set(history) | set(test))]
    Ydf = o.groupby(["submission", "task"])["outcome"].mean().unstack("task").sort_index()
    agents, tasks = list(Ydf.index), list(Ydf.columns)
    Y = Ydf.to_numpy(dtype=float)
    inputs = pd.read_pickle(REPLAY / "inputs_test.pkl")
    run_cost = inputs.groupby(["agent", "task_id"])["next_cost"].sum().reset_index()
    run_cost["task"] = run_cost["task_id"].str.split("@").str[0]
    task_cost = run_cost.groupby(["agent", "task"])["next_cost"].sum().unstack("task")
    C = np.full(Y.shape, np.nan)
    for a in test:
        C[agents.index(a)] = task_cost.loc[a, tasks].to_numpy()
    train = [agents.index(a) for a in dev + history]
    score = Y.mean(axis=1)
    dates = submission_dates()
    test_idx = [agents.index(a) for a in test]
    strongest = set(sorted(test_idx, key=lambda i: -score[i])[: round(len(test_idx) / 4)])
    last = max(dates.get(a, "") for a in test)
    info = pd.DataFrame([{"agent_index": i, "agent": agents[i], "date": dates.get(agents[i]),
                          "true_score": score[i], "newest": dates.get(agents[i]) == last,
                          "strongest": i in strongest, "frontier": score[i] > score[train].max()}
                         for i in test_idx])
    jobs = [("test", i, train, Y, C, IRT_BUDGETS, 1000, 10, 100, 2, [3, i]) for i in test_idx]
    arrays, policy = irt.ours_inputs(REPLAY / "inputs_test.pkl")
    # floor_scale: the scaled model floor frozen from SWE-bench Verified (worst_case.md, c = 0.61);
    # it also scores the cross-fitted shift on the same draws. Nothing is tuned on test agents.
    ours_jobs = [("test", a, *arrays[a], policy, 1000, [4, k], 0.61) for k, a in enumerate(test)]
    t0 = time.time()
    with multiprocessing.get_context("spawn").Pool(WORKERS) as pool:
        ours = pd.DataFrame([r for rs in pool.imap_unordered(irt.evaluate_ours, ours_jobs) for r in rs])
        res = pd.DataFrame([r for rs in pool.imap_unordered(irt.evaluate_irt, jobs) for r in rs])
    ours.to_csv(RESULTS / "tb2_8c_irt_ours.csv", index=False)
    res = info.merge(res, on="agent_index").drop(columns="agent_index")
    matched = [{f"ours_{k}": v for k, v in irt.ours_at(ours[ours["agent"] == row.agent], row.token_share).items()}
               for row in res.itertuples()]
    res = pd.concat([res.reset_index(drop=True), pd.DataFrame(matched)], axis=1)
    res["rmse"], res["ours_rmse"] = np.sqrt(res["mse"]), np.sqrt(res["ours_mse"])
    res["budget"] = res["budget"].astype(str)
    res.to_csv(RESULTS / "tb2_8c_irt.csv", index=False)
    summary = []
    for (method, budget), g in res.groupby(["method", "budget"], sort=False):
        summary.append({"method": method, "budget": budget, "agents": len(g), "tasks": g["tasks"].mean(),
                        **irt.summarize(g), **irt.summarize(g, "ours_"),
                        "ours_coverage_realized": g["ours_coverage_realized"].mean(),
                        "ours_agents_at_lowest": int(g["ours_at_lowest"].sum())})
    summary = pd.DataFrame(summary)
    summary.to_csv(RESULTS / "tb2_8c_irt_summary.csv", index=False)
    show = summary[["method", "budget", "tasks", "token_share", "rmse", "bias", "worst_rmse", "worst_agent",
                    "within_4", "coverage", "ours_rmse", "ours_bias", "ours_coverage", "ours_coverage_realized"]]
    with pd.option_context("display.width", 250, "display.max_rows", 200):
        print(show.round(3).to_string(index=False))
    print(f"IRT shift test: {time.time() - t0:.0f}s; wrote tb2_8c_irt.csv, tb2_8c_irt_summary.csv")


def cmd_report() -> None:
    for kind in ("dev", "test"):
        for unit in ("trial", "task"):
            path = RESULTS / f"tb2_8c_{kind}_{unit}.csv"
            if path.exists():
                print(f"== {kind}, {unit} unit")
                bl.report(pd.read_csv(path))


def main() -> None:
    global WORKERS
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["inputs", "tune", "freeze", "test", "irt", "report"])
    parser.add_argument("--workers", type=int, default=WORKERS, help="worker processes (shared machine: 1-2)")
    args = parser.parse_args()
    WORKERS = args.workers
    for var in irt.THREAD_VARS:  # one thread per worker, as irt_baselines.py
        os.environ[var] = "1"
    {"inputs": cmd_inputs, "tune": cmd_tune, "freeze": cmd_freeze, "test": cmd_test, "irt": cmd_irt,
     "report": cmd_report}[args.command]()


if __name__ == "__main__":
    main()
