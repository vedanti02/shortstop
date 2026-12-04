"""coverage/warm_start.py with the gold LightGBM predictor instead of the stand-in.

    python predictor/warm_start_lgbm.py          # about an hour

The question is the same: how much early stopping saves on tasks that only k other agents have
run (k = 0: no solve rate at all, the gold_notask features). Each agent is held out in turn, as
in train_lgbm.py --split loao, and the "all" row (k = 36) trains as that script does. Training
rows get a solve rate from k agents other than their own, drawn from the training agents; a held-out agent gets
one from k agents drawn from all the others. Two draws for k = 1 to 10.

The tasks themselves are not held out: the training agents ran the same 500 tasks, so even at
k = 0 the model has seen each task's gold-patch features with other agents' outcomes. These rows
measure known tasks with a solve rate from only k agents, not a benchmark nobody has run. With the
tasks held out as well, k = 0 saves nothing (100% of full-run compute; Deepika's
predictor/NEW_TASKS.md, section 1).

Output: predictor/results/warm_start_lgbm.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "coverage"))
import train_lgbm
from train_lgbm import GROUPS, crossfit_task_rate, fit
from warm_start import score, summarize

KS = [0, 1, 2, 3, 5, 10, 36]
DRAWS = 2
train_lgbm.PARAMS["num_threads"] = 8


def rate_from(outcomes: pd.DataFrame, pool: list[str], k: int, rng) -> pd.Series:
    return outcomes[list(rng.choice(pool, size=min(k, len(pool)), replace=False))].mean(axis=1)


def run_fold(features, outcomes, held, k: int, draw: int) -> list[dict]:
    agents = sorted(outcomes.columns)
    train_agents = [a for a in agents if a not in held]
    rng = np.random.default_rng([draw, k, len(held), sum(map(len, held))])
    train = features[features["agent"].isin(train_agents)].copy()
    if k == 0:
        cols = GROUPS["gold_notask"]
    else:
        cols = GROUPS["gold"]
        if k >= len(agents) - 1:  # all: exactly as train_lgbm.py
            train["task_rate"] = crossfit_task_rate(train, outcomes, train_agents, draw)
        else:
            by_agent = {b: rate_from(outcomes, [a for a in train_agents if a != b], k, rng) for b in train_agents}
            train["task_rate"] = np.concatenate([by_agent[b].reindex(g["task_id"]).to_numpy()
                                                 for b, g in train.groupby("agent", sort=False)])
    model = fit(train, cols, None, draw)
    rows = []
    for agent in held:
        test = features[features["agent"] == agent].copy()
        if k:
            others = [a for a in agents if a != agent]
            test["task_rate"] = rate_from(outcomes, others, k, rng).reindex(test["task_id"]).to_numpy()
        test["f"] = model.predict(test[cols], num_iteration=model.best_iteration)
        rows.append(score(test[["agent", "task_id", "k", "f", "next_cost", "outcome"]], agent, k, draw))
    return rows


def main() -> None:
    features = pd.read_pickle("data/swebench_verified/features_rich.pkl")
    outcomes = features[features["k"] == 0].pivot(index="task_id", columns="agent", values="outcome").dropna()
    features = features[features["task_id"].isin(outcomes.index)]
    folds = [[a] for a in sorted(outcomes.columns)]  # leave one agent out
    out = HERE / "results" / "warm_start_lgbm.csv"
    rows = []
    for k in KS:
        for draw in range(1 if k in (0, KS[-1]) else DRAWS):
            for held in folds:
                rows += run_fold(features, outcomes, held, k, draw)
            pd.DataFrame(rows).to_csv(out, index=False)  # saved as it goes
            print(f"k={k} draw={draw} done", flush=True)
    print(summarize(pd.DataFrame(rows)).round(3).to_string())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
