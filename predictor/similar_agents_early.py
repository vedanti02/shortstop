"""Plain recalibration early in an evaluation, when only 10% or 20% of the new agent's tasks have finished.

    python -I predictor/similar_agents_early.py build --priors 3      # -> predictions_early_p3_<condition>.pkl
    python -I predictor/evaluate.py data/predictor/similar_agents/predictions_early_p3_f10.pkl \\
        --name similar_agents_early_p3_f10
    python -I predictor/similar_agents_early.py summary               # -> results/similar_agents_early_summary.csv

similar_agents.py fitted the recalibration on half of each scored agent's tasks. Here each scored
agent's 500 tasks are split once (seeded per agent) into 400 held-out tasks, scored in every
condition, and 100 that may have finished; the first 50 of those make the 10% share, so the 10%
tasks are among the 20% ones. Conditions, all scored on the same 400 held-out tasks per agent:

    none    the starting predictions, not recalibrated: similar_agents.py's (fixed earlier agents)
            for k = 3 and 10, new_tasks.py's predictions_new_pall.pkl for all
    f10     plain recalibration (similar_agents.py's control: logit f and the smoothed logit of
            the earlier agents' plain solve rate) fitted on 10% of the tasks (50)
    f20     the same, fitted on 20% (100)
    repos   the same, fitted for each repository fold on the agent's tasks in the other folds
            (all of them, held out or not): the agent's earlier results on another benchmark. A
            task's own fold never enters its recalibration, so neither does its own outcome.

Output: data/predictor/similar_agents/predictions_early_p<k>_<condition>.pkl with the held-out rows
only; results/similar_agents_early_coefs_p<k>.csv, the fitted coefficients per agent.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from new_tasks import task_folds
from similar_agents import OUT, RESULTS, Agent, fit_logit, geo, starting_point

SALT_EARLY = 404
POOL = 100                          # tasks that may have finished; the other 400 are scored
SHARES = {"f10": 50, "f20": 100}    # finished tasks per condition
CONDITIONS = ["none", "f10", "f20", "repos"]


def build(priors: str, seed: int) -> None:
    P, outcomes, agents, masks, _ = starting_point(priors, "fixed", seed)
    tfold = task_folds(pd.Series(outcomes.index, index=outcomes.index)).to_numpy()
    f = {c: pd.Series(np.nan, index=P.index) for c in CONDITIONS}
    keep = pd.Series(False, index=P.index)
    coefs = []
    for n, a in enumerate(agents):
        rows = P[P["agent"] == a]
        ag = Agent(rows, outcomes, masks[a], a)
        rank = np.empty(len(outcomes), dtype=int)
        rank[np.random.default_rng([seed, SALT_EARLY, n]).permutation(len(outcomes))] = np.arange(len(outcomes))
        target_r = (rank >= POOL)[ag.t]
        keep[rows.index[target_r]] = True
        f["none"][rows.index] = rows["f"].to_numpy()
        X, pen = ag.design("plain")
        for c, size in SHARES.items():
            fit_r = (rank < size)[ag.t]
            beta = fit_logit(X[fit_r], ag.y[fit_r], ag.w[fit_r], pen)
            f[c][rows.index[target_r]] = expit(X[target_r] @ beta)
            coefs.append({"agent": a, "condition": c, "fold": "", "intercept": beta[0], "logit f": beta[1],
                          "logit rate": beta[2], "finished tasks": size, "passed": int(ag.ya[rank < size].sum())})
        for j in np.unique(tfold):
            fit_r = (tfold != j)[ag.t]
            here = target_r & (tfold == j)[ag.t]
            beta = fit_logit(X[fit_r], ag.y[fit_r], ag.w[fit_r], pen)
            f["repos"][rows.index[here]] = expit(X[here] @ beta)
            coefs.append({"agent": a, "condition": "repos", "fold": int(j), "intercept": beta[0], "logit f": beta[1],
                          "logit rate": beta[2], "finished tasks": int((tfold != j).sum()),
                          "passed": int(ag.ya[tfold != j].sum())})

    OUT.mkdir(parents=True, exist_ok=True)
    held = P.loc[keep, ["agent", "task_id", "k", "next_cost", "outcome"]]
    for c in CONDITIONS:
        out = held.copy()
        out["f"] = f[c][keep].to_numpy()
        if out["f"].isna().any():
            raise SystemExit(f"{c}: some held-out rows got no prediction")
        out.to_pickle(OUT / f"predictions_early_p{priors}_{c}.pkl")
    coefs = pd.DataFrame(coefs)
    coefs.to_csv(RESULTS / f"similar_agents_early_coefs_p{priors}.csv", index=False)
    first = held.assign(**{c: f[c][keep].to_numpy() for c in CONDITIONS})
    first = first[first["k"] == 0]
    ll = {c: float(-np.mean(np.log(np.where(first["outcome"] == 1, first[c], 1 - first[c]).clip(1e-6))))
          for c in CONDITIONS}
    print(f"p{priors}: {held['task_id'].nunique()} held-out tasks, {held.groupby('agent')['task_id'].nunique().iloc[0]} "
          f"per agent; first-guess log loss " + ", ".join(f"{c} {v:.4f}" for c, v in ll.items()))
    print(coefs.groupby("condition")[["intercept", "logit f", "logit rate"]].describe().T.round(2).to_string())
    print(f"wrote {OUT}/predictions_early_p{priors}_<condition>.pkl")


def summary() -> None:
    rows = []
    for priors in ["3", "10", "all"]:
        base = None
        for c in CONDITIONS:
            stem = f"similar_agents_early_p{priors}_{c}"
            policy, signal = RESULTS / f"{stem}_policy.csv", RESULTS / f"{stem}_signal.csv"
            if not policy.exists():
                continue
            track = pd.read_csv(policy).query("policy == 'tracking'").set_index("agent")
            row = {"earlier agents": priors, "condition": c, "first-guess AUC": pd.read_csv(signal)["auc_0.0"].mean(),
                   "compute (geo. mean)": geo(track["relative_compute"]),
                   "compute (median)": track["relative_compute"].median(), "coverage": track["coverage"].mean(),
                   "worst coverage": track["coverage"].min(),
                   "worst-coverage agent": track["coverage"].idxmin().split("_", 2)[-1],
                   "agents above 100%": int((track["relative_compute"] > 1).sum())}
            if c == "none":
                base = track
            elif base is not None:
                ratio = track["relative_compute"] / base.loc[track.index, "relative_compute"]
                row["vs none: compute ratio (geo. mean)"] = geo(ratio)
                row["vs none: agents better / worse"] = f"{int((ratio < 1).sum())} / {int((ratio > 1).sum())}"
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "similar_agents_early_summary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(out.round(3).to_string(index=False))
    print(f"wrote {RESULTS / 'similar_agents_early_summary.csv'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("mode", choices=["build", "summary"])
    parser.add_argument("--priors", default="3", help="how many earlier agents: 3, 10 or all")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.mode == "build":
        build(args.priors, args.seed)
    else:
        summary()


if __name__ == "__main__":
    main()
