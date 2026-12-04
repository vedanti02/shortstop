"""New tasks: how much does early stopping save once k other agents have run them?

    python coverage/warm_start.py                 # about 10 minutes on 8 cores

The predictors elsewhere know each task's solve rate over 36 other agents. On a brand-new
benchmark nobody has that yet: the first agent gets no solve rate, the second gets one from a
single agent, and so on. This script repeats the leave-one-agent-out experiment with the
solve rate measured on only k other agents (k = 0 drops it), drawn at random, three draws per
agent. Training matches: each training run's solve rate comes from k agents other than its own,
so the model learns how far to trust a rate from k agents.

The tasks themselves are not held out: the training agents ran the same 500 tasks, so even at
k = 0 the model has seen each task's features with other agents' outcomes. These rows
measure known tasks with a solve rate from only k agents, not a benchmark nobody has run. With the
tasks held out as well, k = 0 saves nothing (100% of full-run compute; Deepika's
predictor/NEW_TASKS.md, section 1).

The predictor is the stand-in (standin_predictor.py), retrained for every agent, k and draw.
Compute is exact (stopping.exact_moments) for tracking, kappa 0.5, floor 0.05, the experiments'
cheapest tracking setting, and for one-shot at q = 0.2. Coverage is from 400 replays.
Output: coverage/results/warm_start.csv
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
import experiments
import stopping
from standin_predictor import LOGGED

KS = [0, 1, 2, 3, 5, 10, 36]
DRAWS = 3
TRAIN_ROWS = 120_000
REPLICATES = 400
FEATURES = OUTCOMES = None  # loaded in each worker (load)


def load(data: Path) -> None:
    global FEATURES, OUTCOMES
    FEATURES = pd.read_pickle(data / "features.pkl")
    OUTCOMES = FEATURES[FEATURES["k"] == 0].pivot(index="task_id", columns="agent", values="outcome").dropna()
    FEATURES = FEATURES[FEATURES["task_id"].isin(OUTCOMES.index)]


def design(rows: pd.DataFrame, rate: np.ndarray | None) -> np.ndarray:
    cols = [np.log1p(rows[c].to_numpy(dtype=float)) for c in LOGGED]
    cols.append(rows["last_nonzero_exit"].to_numpy(dtype=float))
    if rate is not None:
        cols.append(rate)
    return np.column_stack(cols)


def rates(agents: list[str], k: int, rng) -> dict[str, pd.Series]:
    """For each agent, the per-task solve rate over k other agents drawn from `agents`."""
    out = {}
    for a in agents:
        pool = [b for b in agents if b != a]
        ref = rng.choice(pool, size=min(k, len(pool)), replace=False)  # k = all: every other one
        out[a] = OUTCOMES[list(ref)].mean(axis=1)
    return out


def predict(agent: str, k: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng([seed, k, zlib.crc32(agent.encode())])
    others = [a for a in OUTCOMES.columns if a != agent]
    train = FEATURES[FEATURES["agent"].isin(others)]
    train = train.sample(min(TRAIN_ROWS, len(train)), random_state=seed)
    test = FEATURES[FEATURES["agent"] == agent].copy()
    if k == 0:
        x_train, x_test = design(train, None), design(test, None)
    else:
        by_agent = rates(others, k, rng)  # a training run never sees its own agent's outcome
        rate = np.concatenate([by_agent[a].reindex(g["task_id"]).to_numpy() for a, g in train.groupby("agent", sort=False)])
        train = pd.concat([g for _, g in train.groupby("agent", sort=False)])
        ref = rng.choice(others, size=k, replace=False)
        x_train = design(train, rate)
        x_test = design(test, OUTCOMES[list(ref)].mean(axis=1).reindex(test["task_id"]).to_numpy())
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(x_train, train["outcome"])
    test["f"] = model.predict_proba(x_test)[:, 1]
    return test


def evaluate(job: tuple[str, int, int]) -> dict:
    agent, k, draw = job
    return score(predict(agent, k, draw), agent, k, draw)


def score(rows: pd.DataFrame, agent: str, k: int, draw: int) -> dict:
    """Exact compute and simulated coverage for one agent's predictions (columns as in
    experiments.pad_runs)."""
    F, cost = experiments.pad_runs(rows)
    y, full = F[:, -1], cost.sum(axis=1).mean()
    rng = np.random.default_rng([draw, k])
    out = {"agent": agent, "k": k, "draw": draw, "true_rate": y.mean(),
           "brier0": float(((F[:, 0] - y) ** 2).mean()), "var_y": float(y.var())}
    for name, reach in [("tracking", stopping.reach_tracking(F, 0.5, 0.05)), ("one-shot", stopping.reach_one_shot(F, 0.2))]:
        run_var, run_cost = stopping.exact_moments(F, cost, reach)
        out[f"{name}_compute"] = (y.var() + run_var.mean()) * run_cost.mean() / (y.var() * full)
        out[f"{name}_cost_fraction"] = run_cost.mean() / full
        idx = rng.integers(0, len(F), (REPLICATES, len(F)))
        out[f"{name}_coverage"] = experiments.interval_stats(experiments.sample_estimates(F, reach, idx, rng), y.mean())["coverage"]
    return out


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    per_agent = results.groupby(["k", "agent"]).mean(numeric_only=True).reset_index()
    geo = lambda s: float(np.exp(np.log(s).mean()))
    return per_agent.groupby("k").agg(
        tracking_median=("tracking_compute", "median"), tracking_geo=("tracking_compute", geo),
        tracking_over_full=("tracking_compute", lambda s: int((s > 1).sum())),
        tracking_coverage=("tracking_coverage", "mean"),
        one_shot_median=("one-shot_compute", "median"), one_shot_geo=("one-shot_compute", geo),
        brier0=("brier0", "mean"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=Path("data/swebench_verified"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    load(args.data)
    agents = sorted(OUTCOMES.columns)
    jobs = [(a, k, d) for a in agents for k in KS for d in range(1 if k in (0, len(agents) - 1) else DRAWS)]
    # spawn, not fork: a forked worker can deadlock on a thread pool the parent already started
    with mp.get_context("spawn").Pool(args.workers, initializer=load, initargs=(args.data,)) as pool:
        rows = pool.map(evaluate, jobs, chunksize=1)

    results = pd.DataFrame(rows)
    out = Path(__file__).parent / "results" / "warm_start.csv"
    results.to_csv(out, index=False)
    print(summarize(results).round(3).to_string())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
