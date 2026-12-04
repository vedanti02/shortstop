"""The cold-start curve of new_tasks.py on the second benchmark, the SWE-rebench leaderboard.

    python -I predictor/new_tasks_rebench.py known               # reference: known tasks, same agent folds
    python -I predictor/new_tasks_rebench.py new --priors 0      # brand-new tasks: nobody ran them before
    python -I predictor/new_tasks_rebench.py new --priors 3      # 3 other configurations ran them before
    python -I predictor/new_tasks_rebench.py new --priors all    # every training configuration ran them
    python -I predictor/new_tasks_rebench.py new --priors 1 --drop-static   # without the task-level columns
    python -I predictor/evaluate.py data/predictor/new_tasks_rebench/predictions_new_p0.pkl \\
        --name new_tasks_rebench_new_p0
    python -I predictor/new_tasks_rebench.py summary             # the curve next to SWE-bench Verified's

The design is new_tasks.py's, on data/rebench_lb (convert_rebench_lb.py, then step_features.py):
36 agent configurations on the same 110 tasks, 5 runs per task (2 for the Claude Code effort
panel). task_id is "<instance_id>@<run>". As in train_lgbm.py, a configuration's solve rate on a
task is the mean over its runs, so one earlier configuration brings 5 runs of a task (2 for the
effort panel) where an earlier agent on Verified brings one.

Agents and tasks are held out in a grid of 5 agent folds (new_tasks.py's agent_folds) by 5
repository folds. The 110 tasks come from 79 repositories, most with a single task, so whole
repositories are dealt into folds of balanced size: largest first, ties in a seeded random order,
each to a fold with the fewest tasks so far. All runs of a task, and all tasks of a repository,
fall in the same fold, so no run of a scored task, by any configuration, is trained on. Training
rows get a solve rate from configurations other than their own (new_tasks.py's train_task_rate)
and scored rows one from k training configurations drawn once per scored configuration
(test_task_rate), so neither a run's outcome nor its sibling runs' outcomes feed its prediction.
`known` holds out the same agent folds and no tasks.

--drop-static leaves out the three task-level columns (gold_lines, gold_files_n, f2p_n). With 88
training tasks of about 145 runs each, the trees use them to recognize training tasks, which does
not carry over to new tasks and crowds out the earlier configurations' solve rate. On this
benchmark they also say little about difficulty: rank correlation with the solve rate -0.11 to
-0.15, against -0.29 to -0.39 on Verified.

Output: data/predictor/new_tasks_rebench/predictions_<name>.pkl and repo_folds.csv. evaluate.py
scores the predictions with no extra flags: it treats each run as one sample, as it does for
rebench_lgbm_gold_loao.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from new_tasks import (
    N_AGENT_FOLDS,
    agent_folds,
    fit_new_tasks,
    geo,
    test_task_rate,
    train_task_rate,
)
from train_lgbm import GROUPS, add_task_rate, crossfit_task_rate, fit

N_TASK_FOLDS = 5
META = Path("data/meta/rebench_lb_gold.parquet")  # repository names, only for repo_folds.csv
OUT = Path("data/predictor/new_tasks_rebench")
RESULTS = Path(__file__).resolve().parent / "results"
PREFIX = "new_tasks_rebench_"
ORDER = ["new_p0", "new_p1", "new_p3", "new_p10", "new_pall", "known"]
STATIC = ["gold_lines", "gold_files_n", "f2p_n"]  # task-level columns, the same for every step of a task


def repo_folds(features: pd.DataFrame, seed: int) -> pd.Series:
    """Fold of each task: whole repositories dealt into N_TASK_FOLDS folds of balanced size.

    repo_code (step_features.py) numbers the repositories of the gold table."""
    repo = features.groupby("task")["repo_code"].first()
    if repo.isna().any():
        raise SystemExit(f"tasks with no repository: {list(repo.index[repo.isna()])}")
    size = repo.value_counts()
    rng = np.random.default_rng([seed, 1])  # a stream apart from agent_folds's
    shuffled = list(size.index[rng.permutation(len(size))])
    load, fold = np.zeros(N_TASK_FOLDS), {}
    for r in sorted(shuffled, key=lambda r: -size[r]):  # stable sort: largest first, ties shuffled
        j = int(rng.choice(np.flatnonzero(load == load.min())))
        fold[r] = j
        load[j] += size[r]
    return repo.map(fold).astype(int)


def run(args) -> None:
    k = None if args.priors == "all" else int(args.priors)
    if args.mode == "known" and args.priors != "0":
        raise SystemExit("known takes no --priors: it holds out no tasks")

    features = pd.read_pickle(args.data / "features_rich.pkl")
    features["task"] = features["task_id"].str.split("@").str[0]  # the runs of a task share it
    outcomes = features[features["k"] == 0].pivot_table(index="task", columns="agent",
                                                        values="outcome", aggfunc="mean").dropna()
    features = features[features["task"].isin(outcomes.index)].copy()
    agents = sorted(outcomes.columns)
    afold = agent_folds(agents, args.seed)
    folds = repo_folds(features, args.seed)
    features["agent_fold"] = features["agent"].map(afold)
    features["task_fold"] = features["task"].map(folds).to_numpy()

    OUT.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame({"task": folds.index, "repo_code": features.groupby("task")["repo_code"].first()
                          .reindex(folds.index).astype(int).to_numpy(), "fold": folds.to_numpy()})
    if META.exists():
        names = pd.read_parquet(META, columns=["instance_id", "repo"]).drop_duplicates("instance_id")
        table["repo"] = table["task"].map(names.set_index("instance_id")["repo"])
    table.to_csv(OUT / "repo_folds.csv", index=False)
    per_fold = table.groupby("fold").agg(tasks=("task", "size"), repos=("repo_code", "nunique"))
    print("repository folds: " + ", ".join(f"{j}: {r.tasks} tasks / {r.repos} repos"
                                           for j, r in per_fold.iterrows()))
    print("agent folds: " + ", ".join(f"{i}: {sum(v == i for v in afold.values())}"
                                      for i in range(N_AGENT_FOLDS)))

    cols = list(GROUPS["gold_notask"] if args.mode == "new" and k == 0 else GROUPS["gold"])
    if args.drop_static:
        cols = [c for c in cols if c not in STATIC]
    if args.mode == "known":
        cells = [(i, None) for i in range(N_AGENT_FOLDS)]
    else:
        cells = [(i, j) for i in range(N_AGENT_FOLDS) for j in range(N_TASK_FOLDS)]
    f = pd.Series(np.nan, index=features.index)
    for i, j in cells:
        start = time.time()
        train_agents = [a for a in agents if afold[a] != i]
        if args.mode == "known":
            train = features[features["agent"].isin(train_agents)].copy()
            is_test = features["agent_fold"] == i
            test = features[is_test].copy()
            train["task_rate"] = crossfit_task_rate(train, outcomes, train_agents, args.seed)
            test["task_rate"] = add_task_rate(test, outcomes, train_agents, leave_own_out=False)
            model = fit(train, cols, None, args.seed)
        else:
            train = features[features["agent"].isin(train_agents) & (features["task_fold"] != j)].copy()
            is_test = (features["agent_fold"] == i) & (features["task_fold"] == j)
            test = features[is_test].copy()
            if k != 0:
                train["task_rate"] = train_task_rate(train, outcomes, train_agents, k, args.seed)
                rng = np.random.default_rng([args.seed, 10**6 if k is None else k, i, j])
                test["task_rate"] = test_task_rate(test, outcomes, train_agents, k, rng)
            model = fit_new_tasks(train, cols, args.seed)
        f[is_test] = model.predict(test[cols], num_iteration=model.best_iteration)
        first = test[test["k"] == 0]
        auc = roc_auc_score(first["outcome"], f[first.index]) if first["outcome"].nunique() == 2 else np.nan
        print(f"cell {i},{'-' if j is None else j}: {len(train):,} training rows, {model.best_iteration} trees, "
              f"step-0 AUC {auc:.3f}, {time.time() - start:.0f}s", flush=True)

    out = features[["agent", "task_id", "k", "next_cost", "outcome"]].copy()
    out["f"] = f
    if out["f"].isna().any():
        raise SystemExit("some rows got no prediction")
    name = args.mode if args.mode == "known" else f"new_p{args.priors}"
    name += ("_nostatic" if args.drop_static else "") + (f"_{args.tag}" if args.tag else "")
    out.to_pickle(OUT / f"predictions_{name}.pkl")

    first = out[out["k"] == 0]
    aucs = [roc_auc_score(g["outcome"], g["f"]) for _, g in first.groupby("agent") if g["outcome"].nunique() == 2]
    print(f"{name}: step-0 AUC {np.mean(aucs):.3f} (mean over {len(aucs)} configurations)")
    print(f"wrote {OUT / f'predictions_{name}.pkl'}")


def summarize() -> None:
    """One row per condition scored by evaluate.py, next to the same condition on Verified."""
    conds = [p.name[len(PREFIX):-len("_policy.csv")] for p in RESULTS.glob(f"{PREFIX}*_policy.csv")]
    base = lambda c: c.removesuffix("_nostatic")  # the Verified run it compares with
    conds = sorted(conds, key=lambda c: (c != base(c), ORDER.index(base(c)) if base(c) in ORDER else len(ORDER), c))
    named = [("loao", "rebench_lgbm_gold_loao", "lgbm_gold_loao")]
    named += [(c, PREFIX + c, "new_tasks_" + base(c)) for c in conds]
    rows = []
    for name, stem, verified in named:
        track = pd.read_csv(RESULTS / f"{stem}_policy.csv").query("policy == 'tracking'")
        signal = pd.read_csv(RESULTS / f"{stem}_signal.csv")
        mid = track[(track["true_rate"] >= 0.2) & (track["true_rate"] <= 0.8)]
        row = {"condition": name, "step-0 AUC": signal["auc_0.0"].mean(),
               "tracking: geo. mean": geo(track["relative_compute"]),
               "tracking: median": track["relative_compute"].median(),
               "geo. mean, 20-80% resolved": geo(mid["relative_compute"]),
               "coverage": track["coverage"].mean(), "worst coverage": track["coverage"].min(),
               "agents above full runs": int((track["relative_compute"] > 1).sum())}
        if (RESULTS / f"{verified}_policy.csv").exists():
            vtrack = pd.read_csv(RESULTS / f"{verified}_policy.csv").query("policy == 'tracking'")
            row["Verified: step-0 AUC"] = pd.read_csv(RESULTS / f"{verified}_signal.csv")["auc_0.0"].mean()
            row["Verified: geo. mean"] = geo(vtrack["relative_compute"])
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / f"{PREFIX}summary.csv", index=False)
    print(out.round(3).to_string(index=False))
    print(f"wrote {RESULTS / f'{PREFIX}summary.csv'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("mode", choices=["known", "new", "summary"])
    parser.add_argument("--priors", default="0",
                        help="how many configurations ran the scored tasks before: a number, or 'all'")
    parser.add_argument("--drop-static", action="store_true",
                        help="leave out the task-level columns gold_lines, gold_files_n and f2p_n")
    parser.add_argument("--data", type=Path, default=Path("data/rebench_lb"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    if args.mode == "summary":
        summarize()
    else:
        run(args)


if __name__ == "__main__":
    main()
