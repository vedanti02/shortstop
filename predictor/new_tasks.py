"""Early stopping on new tasks: the scored agent and its tasks are both held out.

    python -I predictor/new_tasks.py known                  # reference: known tasks, same agent folds
    python -I predictor/new_tasks.py new --priors 0         # brand-new tasks: nobody ran them before
    python -I predictor/new_tasks.py new --priors 3         # 3 other agents ran them before
    python -I predictor/new_tasks.py new --priors all       # every training agent ran them before
    python -I predictor/new_tasks.py new --priors 0 --task-cols patch issue   # + a task-difficulty guess
    python -I predictor/new_tasks.py new --priors 0 --task-split random       # new tasks, same repositories
    python -I predictor/new_tasks.py new --priors 3 --scouts weakest          # the same 3 weakest agents ran them first
    python -I predictor/evaluate.py data/predictor/new_tasks/predictions_new_p0.pkl --name new_tasks_new_p0
    python -I predictor/new_tasks.py summary                # one row per condition scored by evaluate.py
    python -I predictor/new_tasks.py checks                 # small checks quoted in NEW_TASKS.md

train_lgbm.py --split loao holds out the scored agent but trains on its 500 tasks through the
other agents' runs, and gives the model each task's solve rate among those agents: it measures a
new agent on known tasks. Here the tasks are held out too, by repository, so no run of a scored
task is trained on. All the model may know about a scored task is how often k agents that ran it
before solved it (--priors; with 0 the solve-rate feature is dropped, as in train_lgbm.py's
gold_notask). Agents and tasks are held out in a grid of 5 agent folds by 5 repository folds, one
model per cell. Early stopping uses held-back agents on held-back tasks, so the number of trees
suits new tasks.

`known` uses the same 5 agent folds without holding out tasks (train_lgbm.py's loao with folds of
agents instead of single agents), so it differs from `new --priors all` only in whether the
scored tasks' runs by other agents were trained on.

--task-cols adds a guess of the task's solve rate from the task alone (task_features.py): a ridge
regression on the chosen column groups, fitted per cell on the training tasks' solve rate among
the training agents. Training rows get out-of-fold guesses (fitted without their task fold), so
the step model sees guesses as good as the ones it gets on scored tasks.

--task-split random deals tasks into 5 folds at random instead of by repository: new tasks from
repositories the model has seen, as when a benchmark adds a batch of issues.

--scouts fixes who the earlier agents are: the same k training agents (at random per cell, or the
k weakest, strongest or cheapest in tokens per run) ran every task first, as when a benchmark is
seeded by running a few chosen agents. The model trains on their solve rate, not on their own
runs. Without it, each agent's k earlier agents are drawn separately and the model is not told who
they are; that misreads weak scouts (their failures look like hard tasks).

Output: data/predictor/new_tasks/predictions_<name>.pkl with Vedanti's columns, for evaluate.py.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_lgbm import (
    GROUPS,
    MAX_ROUNDS,
    N_VALID_AGENTS,
    PARAMS,
    add_task_rate,
    crossfit_task_rate,
    fit,
)

# SWE-bench Verified's 12 repositories in 5 folds; django alone has 231 of the 500 tasks.
REPO_FOLDS = [["django__django"], ["sympy__sympy"],
              ["sphinx-doc__sphinx", "pylint-dev__pylint", "psf__requests", "mwaskom__seaborn",
               "pallets__flask"],
              ["matplotlib__matplotlib", "astropy__astropy"],
              ["scikit-learn__scikit-learn", "pydata__xarray", "pytest-dev__pytest"]]
N_AGENT_FOLDS = 5
VALID_TASK_SHARE = 0.2
# Column groups of task_features.py, by prefix.
# llm takes every LLM column (llm_difficulty.py); plain and geval one kind each, so use llm or the others.
TASK_GROUPS = {"patch": "p_", "tests": "t_", "issue": "i_", "hints": "h_", "human": "hd_", "llm": "l_",
               "plain": "l_plain_", "geval": "l_g_", "geval32": "l_q32_", "emb": "e_",
               "jev": "j_", "jev27": "j_j27_", "jev9": "j_j9_",  # jev_judge.py, by checkpoint
               "jevemb": "je_",  # the states JEV-27B's head reads (jev_judge.py embed), for a head of our own
               "jevemb_p48": "je_patch_48_",  # one prompt and layer of those: the best of four, picked after looking
               # one embedding layer each (llm_embed.py): the best of three, picked after looking
               "emb8": "e_q8_36_", "emb32": "e_q32_48_"}
TASK_TABLE = Path("data/predictor/new_tasks/task_features.pkl")
OUT = Path("data/predictor/new_tasks")


def repo_of(tasks: pd.Series) -> pd.Series:
    return tasks.str.rsplit("-", n=1).str[0]


def task_folds(tasks: pd.Series) -> pd.Series:
    """Repository fold of each task."""
    fold = {repo: j for j, repos in enumerate(REPO_FOLDS) for repo in repos}
    out = repo_of(tasks).map(fold)
    if out.isna().any():
        raise SystemExit(f"tasks of repositories with no fold: {sorted(set(repo_of(tasks)[out.isna()]))}")
    return out.astype(int)


def agent_folds(agents: list[str], seed: int) -> dict[str, int]:
    perm = np.random.default_rng(seed).permutation(agents)
    return {a: i % N_AGENT_FOLDS for i, a in enumerate(perm)}


def draw(pool: list[str], k: int | None, rng) -> list[str]:
    """k agents of pool, or all of it when k is None or at least its size."""
    if k is None or k >= len(pool):
        return list(pool)
    return list(rng.choice(pool, size=k, replace=False))


def train_task_rate(rows: pd.DataFrame, outcomes: pd.DataFrame, train_agents: list[str],
                    k: int | None, seed: int) -> pd.Series:
    """Solve rate for training rows from k agents of the other half of the training agents.

    Each training agent's k agents are drawn once, as one evaluation has one set of earlier
    agents, and never include the row's own agent, so the rate carries nothing of the row's own
    outcome. With k None this is crossfit_task_rate (the whole other half).
    """
    if k is None:
        return crossfit_task_rate(rows, outcomes, train_agents, seed)
    rng = np.random.default_rng([seed, k])
    perm = rng.permutation(train_agents)
    halves = [list(perm[::2]), list(perm[1::2])]
    rate = pd.Series(np.nan, index=rows.index)
    for mine, other in [(halves[0], halves[1]), (halves[1], halves[0])]:
        for agent in mine:
            here = rows["agent"] == agent
            rate[here] = rows.loc[here, "task"].map(outcomes[draw(other, k, rng)].mean(axis=1))
    return rate


def test_task_rate(rows: pd.DataFrame, outcomes: pd.DataFrame, train_agents: list[str],
                   k: int | None, rng) -> pd.Series:
    """Solve rate for scored rows from k of the training agents, drawn once per scored agent."""
    rate = pd.Series(np.nan, index=rows.index)
    for agent in sorted(rows["agent"].unique()):
        here = rows["agent"] == agent
        rate[here] = rows.loc[here, "task"].map(outcomes[draw(train_agents, k, rng)].mean(axis=1))
    return rate


def pick_scouts(train_agents: list[str], k: int, order: list[str] | None, rng) -> list[str]:
    """--scouts: k training agents that ran every task first, at random or the first k in order."""
    if order is None:
        return list(rng.choice(train_agents, size=k, replace=False))
    return [a for a in order if a in set(train_agents)][:k]


def fit_new_tasks(train: pd.DataFrame, cols: list[str], seed: int, offset: np.ndarray | None = None):
    """Early stopping on held-back agents' runs of held-back tasks; trains on everything else.

    offset (logit scale, one per row) is the starting score the trees improve on."""
    rng = np.random.default_rng(seed)
    agents = sorted(train["agent"].unique())
    tasks = sorted(train["task"].unique())
    valid_agents = rng.choice(agents, size=min(N_VALID_AGENTS, len(agents) // 4), replace=False)
    valid_tasks = rng.choice(tasks, size=round(VALID_TASK_SHARE * len(tasks)), replace=False)
    a = train["agent"].isin(valid_agents).to_numpy()
    t = train["task"].isin(valid_tasks).to_numpy()
    fit_rows, valid_rows = ~a & ~t, a & t
    init = (lambda rows: None) if offset is None else (lambda rows: offset[rows])
    dtrain = lgb.Dataset(train.loc[fit_rows, cols], train.loc[fit_rows, "outcome"], init_score=init(fit_rows))
    dvalid = lgb.Dataset(train.loc[valid_rows, cols], train.loc[valid_rows, "outcome"], init_score=init(valid_rows))
    return lgb.train({**PARAMS, "seed": seed}, dtrain, MAX_ROUNDS, valid_sets=[dvalid],
                     callbacks=[lgb.early_stopping(50, verbose=False)])


def task_guess(table: pd.DataFrame, outcomes: pd.DataFrame, train_agents: list[str],
               train_tasks: list[str], test_tasks: list[str], folds: pd.Series) -> pd.Series:
    """Ridge guess of each task's solve-rate logit among train_agents, from the task alone.

    Scored tasks get the guess of a model fitted on all training tasks; each training task gets
    the guess of a model fitted without its repository fold.
    """
    solved, n = outcomes[train_agents].sum(axis=1), len(train_agents)
    target = np.log((solved + 0.5) / (n - solved + 0.5))

    def fit_predict(fit_on: list[str], predict: list[str]) -> pd.Series:
        X = table.loc[fit_on]
        mean, sd = X.mean(), X.std().replace(0, 1).fillna(1)
        model = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit((X - mean) / sd, target.loc[fit_on])
        return pd.Series(model.predict((table.loc[predict] - mean) / sd), index=predict)

    parts = [fit_predict(train_tasks, test_tasks)]
    for m in sorted(set(folds[train_tasks])):
        held = [t for t in train_tasks if folds[t] == m]
        parts.append(fit_predict([t for t in train_tasks if folds[t] != m], held))
    return pd.concat(parts)


def geo(x) -> float:
    return float(np.exp(np.mean(np.log(x))))


def summarize() -> None:
    """One row per condition from evaluate.py's outputs, with the usual loao predictor first."""
    results = Path(__file__).parent / "results"
    named = [("loao: 37 single held-out agents, known tasks", "lgbm_gold_loao")]
    named += [(p.name[len("new_tasks_"):-len("_policy.csv")], p.name[:-len("_policy.csv")])
              for p in sorted(results.glob("new_tasks_*_policy.csv"))
              if not p.name.startswith("new_tasks_rebench_")]  # new_tasks_rebench.py has its own summary
    rows = []
    for name, stem in named:
        policy = pd.read_csv(results / f"{stem}_policy.csv")
        signal = pd.read_csv(results / f"{stem}_signal.csv")
        track = policy[policy["policy"] == "tracking"]
        rows.append({"condition": name, "step-0 AUC": signal["auc_0.0"].mean(),
                     "step-0 Brier": signal["brier_0.0"].mean(), "AUC at 50%": signal["auc_0.5"].mean(),
                     "tracking: geo. mean": geo(track["relative_compute"]),
                     "tracking: median": track["relative_compute"].median(),
                     "best policy: geo. mean": min(geo(g["relative_compute"]) for _, g in policy.groupby("policy")),
                     "coverage": track["coverage"].mean(), "worst coverage": track["coverage"].min(),
                     "agents above full runs": int((track["relative_compute"] > 1).sum())})
    out = pd.DataFrame(rows)
    out.to_csv(results / "new_tasks_summary.csv", index=False)
    print(out.round(3).to_string(index=False))
    print(f"wrote {results / 'new_tasks_summary.csv'}")


def checks(data: Path) -> None:
    """Small checks quoted in NEW_TASKS.md, from the 37 agents' outcomes and this script's results:
    what one or three earlier results say about a new agent's chance on a task; whether the agent's
    own strength by repository, learned as its runs finish, adds to the brand-new first guess; and the
    average compute over a new benchmark's first agents."""
    results = Path(__file__).parent / "results"
    features = pd.read_pickle(data / "features_rich.pkl")
    features["task"] = features["task_id"].str.split("@").str[0]
    outcomes = features[features["k"] == 0].pivot_table(index="task", columns="agent", values="outcome",
                                                        aggfunc="mean").dropna()
    agents = list(outcomes.columns)
    rows = []

    # 1. a new agent's pass rate on a task, given how earlier agents did on it
    after = {"passed": [], "failed": []}
    for a in agents:
        for b in agents:
            if a != b:
                after["passed"].append(outcomes.loc[outcomes[b] == 1, a].mean())
                after["failed"].append(outcomes.loc[outcomes[b] == 0, a].mean())
    rows += [{"check": f"new agent passes, after 1 earlier agent {how}", "value": np.mean(v)} for how, v in after.items()]
    rows.append({"check": "new agent passes, overall", "value": outcomes.to_numpy().mean()})
    rng = np.random.default_rng(0)
    rate, share = {v: [] for v in range(4)}, {v: [] for v in range(4)}
    for a in agents:
        for _ in range(20):
            solved = outcomes[rng.choice([b for b in agents if b != a], size=3, replace=False)].sum(axis=1)
            for v in range(4):
                if (solved == v).any():
                    rate[v].append(outcomes.loc[solved == v, a].mean())
                    share[v].append((solved == v).mean())
    rows += [{"check": f"new agent passes, after {v} of 3 earlier agents passed", "value": np.mean(rate[v]),
              "share of tasks": np.mean(share[v])} for v in range(4)]

    # 2. the agent's strength by repository as an input next to the brand-new first guess: its pass
    # rate on the other half of its tasks in the same repository (never the task itself)
    p = pd.read_pickle(OUT / "predictions_new_p0.pkl")
    p = p[p["k"] == 0].copy()
    p["task"] = p["task_id"].str.split("@").str[0]
    p["repo"] = repo_of(p["task"])
    tasks = sorted(p["task"].unique())
    p["half"] = p["task"].map(dict(zip(tasks, np.random.default_rng(1).permutation(len(tasks)) % 2)))
    other = p.groupby(["agent", "repo", "half"])["outcome"].agg(["sum", "size"]).reset_index()
    other["half"] = 1 - other["half"]
    p = p.merge(other, on=["agent", "repo", "half"], how="left")
    repo_rate = (p["sum"].fillna(0) + 0.5) / (p["size"].fillna(0) + 1.0)
    f = p["f"].clip(1e-4, 1 - 1e-4)
    X = np.column_stack([np.log(f / (1 - f)), np.log(repo_rate / (1 - repo_rate))])
    afold = p["agent"].map(agent_folds(sorted(p["agent"].unique()), 0)).to_numpy()
    p["combined"] = np.nan
    for m in range(N_AGENT_FOLDS):
        fit = afold != m
        model = LogisticRegression(C=100.0, max_iter=1000).fit(X[fit], p.loc[fit, "outcome"])
        p.loc[~fit, "combined"] = model.predict_proba(X[~fit])[:, 1]
    auc = lambda col: np.mean([roc_auc_score(g["outcome"], g[col]) for _, g in p.groupby("agent")
                               if g["outcome"].nunique() == 2])
    rows += [{"check": "brand-new first guess: AUC", "value": auc("f")},
             {"check": "brand-new first guess + the agent's strength in the repository: AUC", "value": auc("combined")}]

    # 3. a new benchmark's first agents: agent m has m - 1 earlier agents. The curve is interpolated
    # on log(k + 1) between the measured numbers; "all" is the training agents of a cell.
    measured = {0: "0", 1: "1", 2: "2", 3: "3", 5: "5", 10: "10",
                len(agents) * (N_AGENT_FOLDS - 1) / N_AGENT_FOLDS: "all"}
    ks, vals = [], []
    for k, name in measured.items():
        path = results / f"new_tasks_new_p{name}_policy.csv"
        if not path.exists():
            raise SystemExit(f"{path} is missing: run new --priors {name}, then evaluate.py")
        ks.append(k)
        vals.append(geo(pd.read_csv(path).query("policy == 'tracking'")["relative_compute"]))
    curve = lambda k: float(np.interp(np.log1p(k), np.log1p(ks), vals))
    rows += [{"check": f"average compute over a new benchmark's first {m} agents",
              "value": np.mean([curve(j) for j in range(m)])} for m in (1, 2, 4, 6, 11, 20)]

    out = pd.DataFrame(rows)
    out.to_csv(results / "new_tasks_checks.csv", index=False)
    print(out.round(3).to_string(index=False))
    print(f"wrote {results / 'new_tasks_checks.csv'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("mode", choices=["known", "new", "summary", "checks"])
    parser.add_argument("--priors", default="0",
                        help="how many agents ran the scored tasks before: a number, or 'all'")
    parser.add_argument("--task-cols", nargs="*", default=[], choices=list(TASK_GROUPS),
                        help="task_features.py column groups for a task-difficulty guess")
    parser.add_argument("--guess-as", choices=["feature", "offset"], default="feature",
                        help="give the task guess to the step model as a feature, or as the starting "
                             "score its trees improve on (LightGBM's init_score)")
    parser.add_argument("--task-split", choices=["repo", "random"], default="repo",
                        help="hold out tasks by repository, or at random (new tasks, same repositories)")
    parser.add_argument("--scouts", choices=["random", "weakest", "strongest", "cheapest"],
                        help="the same k training agents ran every task first (scouts): drawn at random per "
                             "cell, or the k weakest, strongest or cheapest (mean tokens per run). The model "
                             "trains on their solve rate and not on their own runs. Without it, each agent's "
                             "k earlier agents are drawn separately and the model does not know who they are")
    parser.add_argument("--data", type=Path, default=Path("data/swebench_verified"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    if args.mode == "summary":
        summarize()
        return
    if args.mode == "checks":
        checks(args.data)
        return
    k = None if args.priors == "all" else int(args.priors)
    if args.mode == "known" and (args.priors != "0" or args.task_cols or args.task_split != "repo"):
        raise SystemExit("known takes no --priors, --task-cols or --task-split: it holds out no tasks")

    features = pd.read_pickle(args.data / "features_rich.pkl")
    features["task"] = features["task_id"].str.split("@").str[0]
    outcomes = features[features["k"] == 0].pivot_table(index="task", columns="agent",
                                                        values="outcome", aggfunc="mean").dropna()
    features = features[features["task"].isin(outcomes.index)].copy()
    agents = sorted(outcomes.columns)
    afold = agent_folds(agents, args.seed)
    features["agent_fold"] = features["agent"].map(afold)
    if args.task_split == "repo":
        folds = task_folds(pd.Series(outcomes.index, index=outcomes.index))
    else:
        perm = np.random.default_rng(args.seed).permutation(len(outcomes))
        folds = pd.Series(perm % len(REPO_FOLDS), index=outcomes.index)
    features["task_fold"] = features["task"].map(folds).to_numpy()
    order = None
    if args.scouts:
        if args.mode != "new" or k in (0, None):
            raise SystemExit("--scouts needs new mode with a number of priors above 0")
        key = {"weakest": outcomes.mean(), "strongest": -outcomes.mean(),
               "cheapest": features.groupby(["agent", "task"])["next_cost"].sum().groupby("agent").mean()}
        order = list(key[args.scouts].sort_values().index) if args.scouts in key else None

    cols = list(GROUPS["gold_notask"] if args.mode == "new" and k == 0 else GROUPS["gold"])
    table = None
    if args.task_cols:
        table = pd.read_pickle(TASK_TABLE)
        prefixes = tuple(TASK_GROUPS[g] for g in args.task_cols)
        table = table[[c for c in table.columns if c.startswith(prefixes)]].astype(float)
        if args.guess_as == "feature":
            cols.append("task_guess")

    if args.mode == "known":
        cells = [(i, None) for i in range(N_AGENT_FOLDS)]
    else:
        cells = [(i, j) for i in range(N_AGENT_FOLDS) for j in range(len(REPO_FOLDS))]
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
            if k != 0 and args.scouts:
                scouts = pick_scouts(train_agents, k, order, np.random.default_rng([args.seed, k, i, j, 7]))
                train = train[~train["agent"].isin(scouts)].copy()
                rate = outcomes[scouts].mean(axis=1)
                train["task_rate"] = train["task"].map(rate)
                test["task_rate"] = test["task"].map(rate)
            elif k != 0:
                train["task_rate"] = train_task_rate(train, outcomes, train_agents, k, args.seed)
                rng = np.random.default_rng([args.seed, 10**6 if k is None else k, i, j])
                test["task_rate"] = test_task_rate(test, outcomes, train_agents, k, rng)
            if table is not None:
                guess = task_guess(table, outcomes, train_agents, sorted(train["task"].unique()),
                                   sorted(test["task"].unique()), folds)
                train["task_guess"] = train["task"].map(guess)
                test["task_guess"] = test["task"].map(guess)
            offset = train["task_guess"].to_numpy() if table is not None and args.guess_as == "offset" else None
            model = fit_new_tasks(train, cols, args.seed, offset)
        if args.mode == "new" and args.guess_as == "offset" and table is not None:
            raw = model.predict(test[cols], num_iteration=model.best_iteration, raw_score=True)
            f[is_test] = 1 / (1 + np.exp(-(raw + test["task_guess"].to_numpy())))
        else:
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
    name += "".join(f"_{g}" for g in args.task_cols) + ("_offset" if args.task_cols and args.guess_as == "offset" else "")
    name += ("_randomtasks" if args.task_split == "random" else "") + (f"_{args.tag}" if args.tag else "")
    name += f"_scouts-{args.scouts}" if args.scouts else ""
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_pickle(OUT / f"predictions_{name}.pkl")

    first = out[out["k"] == 0]
    per_agent = first.groupby("agent").apply(
        lambda g: pd.Series({"auc": roc_auc_score(g["outcome"], g["f"]),
                             "brier": ((g["f"] - g["outcome"]) ** 2).mean()}), include_groups=False)
    print(f"{name}: step-0 AUC {per_agent['auc'].mean():.3f}, step-0 Brier {per_agent['brier'].mean():.4f} "
          f"(means over {len(per_agent)} agents)")
    print(f"wrote {OUT / f'predictions_{name}.pkl'}")


if __name__ == "__main__":
    main()
