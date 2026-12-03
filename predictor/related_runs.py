"""Brand-new tasks: does an earlier run of a related agent bring the saving back?

    python -I predictor/related_runs.py          # -> results/related_runs.csv

Five runs of Qwen3-Coder-30B with mini-swe-agent on the same 100 SWE-bench Verified tasks, as
tool_ab/convert.py writes them: Rishi's four tool A/B arms of Nov 23 (data/tool_ab: baseline, tool
descriptions, a search tool, compressed output) and a second run of the baseline arm made for the
probes (data/probes/qwen-baseline.jsonl, see probes.py). The two baseline runs are the same agent
and config run twice; each other arm changes one thing.

The starting predictor knows nothing about the tasks: new_tasks.py's gold_notask LightGBM, trained
on the 37 Verified agents' runs of the other repository folds, as in probe_gain.py. On top of it, a
logistic regression fitted on the scored run's other tasks (probe_gain.with_probe's recipe: 5 folds
of tasks, each run weighted equally) adds earlier solve rates of the task, each as a smoothed logit
with a flag for a task it does not cover:

    nothing                              recalibration only
    1 / 3 earlier agents                 random agents of the 37 (--draws draws each)
    37 earlier agents                    all of them: the solve rate of the earlier experiments
    earlier run: <arm>                   one run of a related Qwen arm
    earlier run: <arm> + 3 earlier agents  both; <arm> is the run that would come first (FIRST)

Compute and coverage are probe_gain.score's: the tracking policy at its best kappa on the run, so
every variant gets the same advantage; coverage of the 95% interval is simulated.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe_gain as pg
from new_tasks import REPO_FOLDS, fit_new_tasks, task_folds
from runtime import Runtime
from train_lgbm import GROUPS

from shortstop import load_trajectories

DATA = HERE.parent / "data"
RUNS = {"second baseline run": DATA / "probes" / "qwen-baseline.jsonl",
        "baseline": DATA / "tool_ab" / "qwen-baseline.jsonl",
        "descriptions": DATA / "tool_ab" / "qwen-descriptions.jsonl",
        "search": DATA / "tool_ab" / "qwen-search.jsonl",
        "compressed": DATA / "tool_ab" / "qwen-compressed.jsonl"}
# The run each one would follow in practice: the variants follow the baseline, and the two
# baseline runs follow each other.
FIRST = {"descriptions": "baseline", "search": "baseline", "compressed": "baseline",
         "second baseline run": "baseline", "baseline": "second baseline run"}
RERUN = {"second baseline run", "baseline"}


def with_rates(rows: pd.DataFrame, base: np.ndarray, sources: list[tuple[pd.Series, pd.Series]],
               seed: int = 0) -> np.ndarray:
    """Cross-fitted logistic regression of the outcome on logit(base) and, per source (tasks solved,
    runs) of earlier results, the smoothed logit of its solve rate and a flag for tasks it lacks."""
    z = np.log(np.clip(base, 1e-4, 1 - 1e-4) / (1 - np.clip(base, 1e-4, 1 - 1e-4)))
    columns = [z]
    for solved, n in sources:
        s, m = rows["task"].map(solved).to_numpy(float), rows["task"].map(n).to_numpy(float)
        missing = np.isnan(s) | np.isnan(m)
        s, m = np.nan_to_num(s), np.nan_to_num(m)
        columns += [np.where(missing, 0.0, np.log((s + 0.5) / (m - s + 0.5))), missing.astype(float)]
    X = np.column_stack(columns)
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runtime", type=Path, default=DATA / "predictor" / "runtime" / "all")
    parser.add_argument("--data", type=Path, default=DATA / "swebench_verified")
    parser.add_argument("--replicates", type=int, default=1000)
    parser.add_argument("--draws", type=int, default=5, help="random sets of earlier agents per variant")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rt = Runtime.load(args.runtime)
    features = pd.read_pickle(args.data / "features_rich.pkl")
    features["task"] = features["task_id"].str.split("@").str[0]
    features["task_fold"] = task_folds(features["task"]).to_numpy()
    outcomes = features[features["k"] == 0].pivot_table(index="task", columns="agent", values="outcome",
                                                        aggfunc="mean")
    cols = GROUPS["gold_notask"]
    models = {j: fit_new_tasks(features[features["task_fold"] != j], cols, args.seed) for j in range(len(REPO_FOLDS))}

    def new_task_predictions(x: pd.DataFrame) -> np.ndarray:
        fold = task_folds(x["task"]).to_numpy()
        f = np.full(len(x), np.nan)
        for j, model in models.items():
            if (fold == j).any():
                f[fold == j] = model.predict(x.loc[fold == j, cols], num_iteration=model.best_iteration)
        return f

    X, final = {}, {}
    for name, path in RUNS.items():
        x = pg.feature_rows(rt, load_trajectories(path))
        x["task"] = x["task_id"].str.split("@").str[0]
        X[name], final[name] = x, x.groupby("task")["outcome"].first()
        print(f"{name:20s} {len(final[name])} tasks, resolve rate {final[name].mean():.2f}")

    def agents(pick: list[str]) -> tuple[pd.Series, pd.Series]:
        return outcomes[pick].sum(axis=1), pd.Series(len(pick), index=outcomes.index)

    def run(name: str) -> tuple[pd.Series, pd.Series]:
        return final[name], pd.Series(1, index=final[name].index)

    results = []
    for target, x in X.items():
        rows = x[["agent", "task_id", "task", "k", "next_cost", "outcome"]]
        base = new_task_predictions(x)

        def add(variant: str, kind: str, f: np.ndarray, draw: int = 0, rows=rows, target=target) -> None:
            s = pg.score(rows, f, args.replicates, args.seed)
            results.append({"scored run": target, "variant": variant, "kind": kind, "draw": draw,
                            "compute": s["compute"], "coverage": s["coverage"], "AUC at 0%": s["AUC at 0%"]})

        add("nothing (recalibrated only)", "nothing", pg.with_probe(rows, base, args.seed, probe=False))
        add("37 earlier agents", "37 earlier agents", with_rates(rows, base, [agents(list(outcomes.columns))]))
        for ref in RUNS:
            if ref != target:
                add(f"earlier run: {ref}", "earlier run: rerun" if {ref, target} == RERUN else "earlier run: ablation",
                    with_rates(rows, base, [run(ref)]))
        rng = np.random.default_rng(args.seed)
        for d in range(args.draws):
            one, three = (list(rng.choice(outcomes.columns, size=k, replace=False)) for k in (1, 3))
            add("1 earlier agent", "1 earlier agent", with_rates(rows, base, [agents(one)]), d)
            add("3 earlier agents", "3 earlier agents", with_rates(rows, base, [agents(three)]), d)
            add(f"earlier run: {FIRST[target]} + 3 earlier agents", "earlier run + 3 earlier agents",
                with_rates(rows, base, [run(FIRST[target]), agents(three)]), d)
        print(f"{target} done", flush=True)

    res = pd.DataFrame(results)
    out = HERE / "results" / "related_runs.csv"
    res.to_csv(out, index=False)
    geo = lambda v: float(np.exp(np.mean(np.log(v))))
    print("\nCompute by variant and scored run (random draws averaged geometrically):")
    print(res.groupby(["variant", "scored run"])["compute"].apply(geo).unstack().round(3).to_string())
    first = res[res.apply(lambda r: r["variant"] == f"earlier run: {FIRST[r['scored run']]}", axis=1)]
    print("\nBy kind, geometric mean over scored runs (and directions, draws):")
    summary = res.groupby("kind").agg(compute=("compute", geo), coverage=("coverage", "mean"),
                                      auc0=("AUC at 0%", "mean"), n=("compute", "size"))
    summary.loc["earlier run: the run that would come first"] = [geo(first["compute"]), first["coverage"].mean(),
                                                                first["AUC at 0%"].mean(), len(first)]
    print(summary.round(3).to_string())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
