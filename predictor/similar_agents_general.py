"""Does the recalibration of similar_agents.py generalize across agents and benchmarks?

    python -I predictor/similar_agents_general.py verified --priors 3     # 1. Verified, all tasks
    python -I predictor/similar_agents_general.py rebench --priors 3      # 2. SWE-rebench (add --nostatic)
    python -I predictor/similar_agents_general.py cross --priors 3        # 3. calibrated on the other benchmark
    python -I predictor/similar_agents_general.py crossown --priors 3     # 3. the same with each one's own predictor
    python -I predictor/evaluate.py data/predictor/similar_agents/predictions_general_verified_p3_repos.pkl \\
        --name similar_agents_general_verified_p3_repos
    python -I predictor/similar_agents_general.py summary                 # -> results/similar_agents_general_*.csv

The recalibration is similar_agents.py's plain one: per scored agent, a logistic regression of the
outcome on logit f and the smoothed logit of the earlier agents' plain solve rate, each run weighted
equally. "repos" fits it, for each repository fold, on the agent's runs of the other folds, so no
run of a scored task (by this agent or any other) enters its own recalibration.

1. verified: "repos" on all 500 tasks of each Verified agent, from similar_agents.py's starting
   predictions (fixed earlier agents for k = 3 and 10, new_tasks.py's for all). summary relates each
   agent's compute ratio to its strength and to how unlike the training agents it is.
2. rebench: "repos" on new_tasks_rebench.py's predictions (36 configurations, 110 tasks in 5
   repository folds, 5 runs per task). Its per-cell draws of earlier configurations are replayed from
   its seeds, and one cell model per file is refitted to check that the replay matches the file.
3. cross: models that are on both benchmarks, matched by LLM (MATCHES). Verified side: the Verified
   cell models of the agent's fold are applied to the same LLM's rebench runs (with the rebench
   earlier configurations' solve rate), the recalibration is fitted there, on every run of the 5
   repository-fold models, and applied to the Verified predictions. Rebench side, the reverse: the
   rebench cell models applied to the LLM's Verified runs. The other agents keep "repos", so the
   tracking policy is tuned on the same agents as in "repos". crossown instead fits the coefficients
   on the LLM's runs of one benchmark under that benchmark's own predictions and carries them over.

Outputs: data/predictor/similar_agents/predictions_general_<name>.pkl; results/similar_agents_general_*.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from new_tasks import agent_folds, fit_new_tasks, task_folds, test_task_rate, train_task_rate
from new_tasks_rebench import STATIC, repo_folds
from similar_agents import (
    DATA,
    NEW,
    OUT,
    RESULTS,
    RIDGE,
    Agent,
    earlier_masks,
    fit_logit,
    geo,
    k_of,
    load_features,
    rng_key,
    starting_point,
)
from train_lgbm import GROUPS

REBENCH = DATA / "rebench_lb"
REBENCH_PRED = DATA / "predictor" / "new_tasks_rebench"
N_TASK_FOLDS = 5
# Check 3: the same LLM among the 37 Verified agents and the 36 rebench configurations. No other
# version matches: Verified has Opus 4.5/4.6, GPT-5 to 5.2, Gemini 2.5/3, GLM-4.5 to 5, Kimi K2/K2.5,
# MiniMax M2/2.5, DeepSeek V3.2; rebench has Opus 4.6 to 5, GPT-5.4 to 5.6, Gemini 3.1/3.5, GLM-4.7
# to 5.2, Kimi K2.6, MiniMax M3, DeepSeek V3.2/V4.
MATCHES = {"Claude Opus 4.6": (["20260217_mini-v2.0.0_claude-4-6-opus"],
                               ["swelike-py__claude-opus-4-6-tools-2026"]),
           "DeepSeek V3.2": (["20251201_mini-v1.17.1_deepseek-v3.2-reasoner", "20260217_mini-v2.0.0_deepseek-3-2-high"],
                             ["swelike-py__deepseek-v32-tools-no-demo"])}


def repos_recal(P: pd.DataFrame, outcomes: pd.DataFrame, agents: list[str], masks: dict, tfold: np.ndarray) -> pd.Series:
    """Plain recalibration per agent and repository fold, fitted on the agent's runs of the other folds."""
    f = pd.Series(np.nan, index=P.index)
    for a in agents:
        rows = P[P["agent"] == a]
        ag = Agent(rows, outcomes, masks[a], a)
        X, pen = ag.design("plain")
        fold = tfold[ag.t]
        for j in np.unique(tfold):
            beta = fit_logit(X[fold != j], ag.y[fold != j], ag.w[fold != j], pen)
            f[rows.index[fold == j]] = expit(X[fold == j] @ beta)
    return f


def save(P: pd.DataFrame, f: pd.Series, name: str) -> None:
    out = P[["agent", "task_id", "k", "next_cost", "outcome"]].copy()
    out["f"] = f.to_numpy()
    if out["f"].isna().any():
        raise SystemExit(f"{name}: some rows got no prediction")
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_pickle(OUT / f"predictions_general_{name}.pkl")
    print(f"wrote {OUT / f'predictions_general_{name}.pkl'}")


def verified(priors: str, seed: int) -> None:
    P, outcomes, agents, masks, _ = starting_point(priors, "fixed", seed)
    tfold = task_folds(pd.Series(outcomes.index, index=outcomes.index)).to_numpy()
    save(P, repos_recal(P, outcomes, agents, masks, tfold), f"verified_p{priors}_repos")


class Rebench:
    """new_tasks_rebench.py's predictions with the data, folds and draws they were made with."""

    def __init__(self, priors: str, nostatic: bool, seed: int):
        self.k, self.seed = k_of(priors), seed
        self.name = f"p{priors}" + ("_nostatic" if nostatic else "")
        self.P = pd.read_pickle(REBENCH_PRED / f"predictions_new_p{priors}{'_nostatic' if nostatic else ''}.pkl")
        self.P["task"] = self.P["task_id"].str.split("@").str[0]
        features = pd.read_pickle(REBENCH / "features_rich.pkl")
        features["task"] = features["task_id"].str.split("@").str[0]
        self.outcomes = features[features["k"] == 0].pivot_table(index="task", columns="agent",
                                                                 values="outcome", aggfunc="mean").dropna()
        self.features = features[features["task"].isin(self.outcomes.index)].copy()
        if not (self.P.index.equals(self.features.index)
                and (self.P["task_id"].to_numpy() == self.features["task_id"].to_numpy()).all()):
            raise SystemExit("the rebench predictions do not follow features_rich.pkl's rows")
        self.agents = sorted(self.outcomes.columns)
        self.afold = agent_folds(self.agents, seed)
        self.folds = repo_folds(self.features, seed)
        self.tfold = self.folds.reindex(self.outcomes.index).to_numpy()
        self.masks = earlier_masks("cells", self.agents, self.afold, self.k, seed, self.outcomes.index, self.tfold)
        self.cols = [c for c in GROUPS["gold"] if not (nostatic and c in STATIC)]
        self.models: dict[tuple[int, int], object] = {}

    def model(self, i: int, j: int):
        """Cell (i, j) refitted as new_tasks_rebench.py fits it."""
        if (i, j) not in self.models:
            train_agents = [a for a in self.agents if self.afold[a] != i]
            tf = self.features["task"].map(self.folds).to_numpy()
            train = self.features[self.features["agent"].isin(train_agents) & (tf != j)].copy()
            train["task_rate"] = train_task_rate(train, self.outcomes, train_agents, self.k, self.seed)
            self.models[i, j] = fit_new_tasks(train, self.cols, self.seed)
        return self.models[i, j]

    def check(self, i: int = 0, j: int = 0) -> None:
        """The replayed draws give test_task_rate's rates, and a refitted cell gives the file's predictions."""
        train_agents = [a for a in self.agents if self.afold[a] != i]
        tf = self.features["task"].map(self.folds).to_numpy()
        test = self.features[(self.features["agent"].map(self.afold) == i) & (tf == j)].copy()
        test["task_rate"] = test_task_rate(test, self.outcomes, train_agents, self.k,
                                           np.random.default_rng([self.seed, rng_key(self.k), i, j]))
        mine = np.empty(len(test))
        for a in test["agent"].unique():
            here = (test["agent"] == a).to_numpy()
            m = self.masks[a]
            rate = pd.Series((self.outcomes.to_numpy() * m).sum(axis=1) / m.sum(axis=1), index=self.outcomes.index)
            mine[here] = test.loc[here, "task"].map(rate).to_numpy()
        model = self.model(i, j)
        f = model.predict(test[self.cols], num_iteration=model.best_iteration)
        print(f"check cell {i},{j}: replayed rates vs test_task_rate, largest gap {np.abs(mine - test['task_rate']).max():.1e}; "
              f"refit vs the file, largest gap {np.abs(f - self.P.loc[test.index, 'f']).max():.1e}", flush=True)


def rebench(priors: str, nostatic: bool, seed: int) -> None:
    rb = Rebench(priors, nostatic, seed)
    rb.check()
    save(rb.P, repos_recal(rb.P, rb.outcomes, rb.agents, rb.masks, rb.tfold), f"rebench_{rb.name}_repos")


def verified_models(priors: str, seed: int, folds_needed: set[int]):
    """new_tasks.py's cell models for the given agent folds, refitted (bit-identical, see similar_agents.base)."""
    k = k_of(priors)
    features, outcomes = load_features(DATA / "swebench_verified")
    agents = sorted(outcomes.columns)
    afold = agent_folds(agents, seed)
    folds = task_folds(pd.Series(outcomes.index, index=outcomes.index))
    tf = features["task"].map(folds).to_numpy()
    models = {}
    for i in sorted(folds_needed):
        train_agents = [a for a in agents if afold[a] != i]
        for j in range(N_TASK_FOLDS):
            train = features[features["agent"].isin(train_agents) & (tf != j)].copy()
            train["task_rate"] = train_task_rate(train, outcomes, train_agents, k, seed)
            models[i, j] = fit_new_tasks(train, list(GROUPS["gold"]), seed)
    return features, afold, models


def transfer(models: list, cols: list[str], runs: list[tuple[pd.DataFrame, Agent]]) -> np.ndarray:
    """Recalibration coefficients fitted on other-benchmark runs: every run under each of the cell models
    (logit f, smoothed logit of that benchmark's earlier solve rate), weighted so each run counts once."""
    X, y, w = [], [], []
    for feats, ag in runs:
        for model in models:
            f = model.predict(feats[cols], num_iteration=model.best_iteration)
            X.append(np.column_stack([np.ones(len(f)), np.log(np.clip(f, 1e-4, 1 - 1e-4) / (1 - np.clip(f, 1e-4, 1 - 1e-4))),
                                      ag.L[ag.t]]))
            y.append(ag.y)
            w.append(ag.w / len(models))
    return fit_logit(np.vstack(X), np.concatenate(y), np.concatenate(w), np.array([0.0, RIDGE, RIDGE]))


def with_rate(feats: pd.DataFrame, ag: Agent) -> pd.DataFrame:
    """Feature rows with task_rate set to the agent's earlier solve rate on each task."""
    rate = (ag.Ys * ag.Ms).sum(axis=1) / ag.n
    return feats.assign(task_rate=rate[ag.t])


def cross(priors: str, seed: int) -> None:
    # Verified side: starting predictions, earlier agents, and the "repos" predictions for everyone else
    VP, voutcomes, vagents, vmasks, _ = starting_point(priors, "fixed", seed)
    vrepos = pd.read_pickle(OUT / f"predictions_general_verified_p{priors}_repos.pkl")
    rb = Rebench(priors, False, seed)
    rrepos = pd.read_pickle(OUT / f"predictions_general_rebench_p{priors}_repos.pkl")
    vafold = agent_folds(vagents, seed)
    vfeatures, _, vmodels = verified_models(priors, seed, {vafold[a] for vs, _ in MATCHES.values() for a in vs})
    vf, rf = vrepos["f"].copy(), rrepos["f"].copy()
    rows = []
    for llm, (vs, rs) in MATCHES.items():
        r_runs = []
        for r in rs:
            rows_r = rb.P[rb.P["agent"] == r]
            ag_r = Agent(rows_r, rb.outcomes, rb.masks[r], r)
            r_runs.append((with_rate(rb.features.loc[rows_r.index], ag_r), ag_r, rows_r))
        v_runs = []
        for v in vs:
            rows_v = VP[VP["agent"] == v]
            ag_v = Agent(rows_v, voutcomes, vmasks[v], v)
            v_runs.append((with_rate(vfeatures.loc[rows_v.index], ag_v), ag_v, rows_v))
        # Verified agents calibrated on the LLM's rebench runs, through their own fold's Verified models
        for feats_v, ag_v, rows_v in v_runs:
            i = vafold[rows_v["agent"].iloc[0]]
            beta = transfer([vmodels[i, j] for j in range(N_TASK_FOLDS)], list(GROUPS["gold"]),
                            [(feats, ag) for feats, ag, _ in r_runs])
            X, _ = ag_v.design("plain")
            vf[rows_v.index] = expit(X @ beta)
            rows.append({"llm": llm, "calibrated": rows_v["agent"].iloc[0], "on": ", ".join(rs), "benchmark": "Verified",
                         "intercept": beta[0], "logit f": beta[1], "logit rate": beta[2]})
        # rebench configurations calibrated on the LLM's Verified runs, through their fold's rebench models
        for feats_r, ag_r, rows_r in r_runs:
            i = rb.afold[rows_r["agent"].iloc[0]]
            beta = transfer([rb.model(i, j) for j in range(N_TASK_FOLDS)], rb.cols,
                            [(feats, ag) for feats, ag, _ in v_runs])
            X, _ = ag_r.design("plain")
            rf[rows_r.index] = expit(X @ beta)
            rows.append({"llm": llm, "calibrated": rows_r["agent"].iloc[0], "on": ", ".join(vs), "benchmark": "rebench",
                         "intercept": beta[0], "logit f": beta[1], "logit rate": beta[2]})
    save(VP, vf, f"cross_verified_p{priors}")
    save(rb.P, rf, f"cross_rebench_p{priors}")
    coefs = pd.DataFrame(rows)
    coefs.to_csv(RESULTS / f"similar_agents_general_cross_coefs_p{priors}.csv", index=False)
    print(coefs.round(2).to_string(index=False))


def cross_own(priors: str, seed: int) -> None:
    """Check 3 with each benchmark's own predictor: the recalibration coefficients are fitted on the
    LLM's runs of one benchmark under that benchmark's predictions, and carried to the other's."""
    VP, voutcomes, _, vmasks, _ = starting_point(priors, "fixed", seed)
    vrepos = pd.read_pickle(OUT / f"predictions_general_verified_p{priors}_repos.pkl")
    rb = Rebench(priors, False, seed)
    rrepos = pd.read_pickle(OUT / f"predictions_general_rebench_p{priors}_repos.pkl")
    vf, rf = vrepos["f"].copy(), rrepos["f"].copy()

    def design(P, outcomes, masks, names):
        out = []
        for a in names:
            rows = P[P["agent"] == a]
            ag = Agent(rows, outcomes, masks[a], a)
            out.append((rows.index, ag, *ag.design("plain")))
        return out

    rows = []
    for llm, (vs, rs) in MATCHES.items():
        v, r = design(VP, voutcomes, vmasks, vs), design(rb.P, rb.outcomes, rb.masks, rs)
        for target, source, f in [(v, r, vf), (r, v, rf)]:
            X = np.vstack([s[2] for s in source])
            beta = fit_logit(X, np.concatenate([s[1].y for s in source]), np.concatenate([s[1].w for s in source]),
                             source[0][3])
            for index, _, Xt, _ in target:
                f[index] = expit(Xt @ beta)
            rows.append({"llm": llm, "calibrated": "Verified" if target is v else "rebench",
                         "intercept": beta[0], "logit f": beta[1], "logit rate": beta[2]})
    save(VP, vf, f"crossown_verified_p{priors}")
    save(rb.P, rf, f"crossown_rebench_p{priors}")
    print(pd.DataFrame(rows).round(2).to_string(index=False))


def tracking(stem: str) -> pd.DataFrame | None:
    path = RESULTS / f"{stem}_policy.csv"
    return pd.read_csv(path).query("policy == 'tracking'").set_index("agent") if path.exists() else None


def none_stem(priors: str) -> str:
    """evaluate.py's scores of the Verified starting predictions, on all 500 tasks."""
    return "new_tasks_new_pall" if priors == "all" else f"similar_agents_p{priors}_fixed_lgbm"


def summary(seed: int) -> None:
    # 1. across Verified agents
    P = pd.read_pickle(NEW / "predictions_new_pall.pkl")
    first = P[P["k"] == 0].assign(task=lambda d: d["task_id"].str.split("@").str[0])
    Y = first.pivot_table(index="task", columns="agent", values="outcome")
    agents = sorted(Y.columns)
    afold = agent_folds(agents, seed)
    C = np.corrcoef(Y[agents].to_numpy().T)
    unlike = pd.Series({a: 1 - np.mean([C[n, m] for m, b in enumerate(agents) if afold[b] != afold[a]])
                        for n, a in enumerate(agents)})
    rows, per_agent = [], []
    for priors in ["3", "10", "all"]:
        none, repos = tracking(none_stem(priors)), tracking(f"similar_agents_general_verified_p{priors}_repos")
        if none is None or repos is None:
            continue
        start = pd.read_pickle(NEW / "predictions_new_pall.pkl") if priors == "all" else \
            pd.read_pickle(OUT / f"predictions_p{priors}_fixed_lgbm.pkl")
        f0 = start[start["k"] == 0].groupby("agent")["f"].mean()
        d = pd.DataFrame({"ratio": repos["relative_compute"] / none.loc[repos.index, "relative_compute"],
                          "strength": none.loc[repos.index, "true_rate"], "unlike": unlike[repos.index]})
        d["first guess - resolve rate"] = f0[d.index] - d["strength"]
        d["|first guess - resolve rate|"] = d["first guess - resolve rate"].abs()
        q = d["ratio"].quantile([0.25, 0.5, 0.75])
        row = {"earlier agents": priors, "compute: none": geo(none["relative_compute"]),
               "compute: repos": geo(repos["relative_compute"]), "ratio: 25%": q[0.25], "ratio: median": q[0.5],
               "ratio: 75%": q[0.75], "ratio: worst": d["ratio"].max(), "agents worse": int((d["ratio"] > 1).sum()),
               "coverage: none / repos": f"{none['coverage'].mean():.3f} / {repos['coverage'].mean():.3f}",
               "worst coverage: none / repos": f"{none['coverage'].min():.3f} / {repos['coverage'].min():.3f}"}
        for col in ["strength", "unlike", "|first guess - resolve rate|"]:
            rho, p = spearmanr(np.log(d["ratio"]), d[col])
            row[f"rank corr. with {col} (p)"] = f"{rho:+.2f} ({p:.3f})"
        rows.append(row)
        per_agent.append(d.assign(**{"earlier agents": priors}).reset_index(names="agent"))
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "similar_agents_general_agents.csv", index=False)
    if per_agent:
        pd.concat(per_agent).to_csv(RESULTS / "similar_agents_general_agents_per_agent.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print("1. across Verified agents (repos vs none, per agent)\n" + out.round(3).to_string(index=False))

    # 2. SWE-rebench
    rows = []
    for priors in ["3", "10", "all"]:
        for tag in ["", "_nostatic"]:
            none, repos = tracking(f"new_tasks_rebench_new_p{priors}{tag}"), tracking(f"similar_agents_general_rebench_p{priors}{tag}_repos")
            if none is None or repos is None:
                continue
            for subset, keep in [("all 36", none.index), ("34 at 20-80%", none.index[(none["true_rate"] >= 0.2) & (none["true_rate"] <= 0.8)])]:
                rows.append({"earlier configurations": priors, "predictor": "no task-level columns" if tag else "default",
                             "configurations": subset, "n": len(keep),
                             "compute: none": geo(none.loc[keep, "relative_compute"]),
                             "compute: repos": geo(repos.loc[keep, "relative_compute"]),
                             "agents worse": int((repos.loc[keep, "relative_compute"] > none.loc[keep, "relative_compute"]).sum()),
                             "coverage: none": none.loc[keep, "coverage"].mean(), "coverage: repos": repos.loc[keep, "coverage"].mean(),
                             "worst coverage: none": none.loc[keep, "coverage"].min(),
                             "worst coverage: repos": repos.loc[keep, "coverage"].min()})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "similar_agents_general_rebench.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print("\n2. SWE-rebench\n" + out.round(3).to_string(index=False))

    # 3. across benchmarks, matched LLMs
    rows = []
    for priors in ["3", "10", "all"]:
        stems = {"Verified": (none_stem(priors), f"similar_agents_general_verified_p{priors}_repos",
                              f"similar_agents_general_cross_verified_p{priors}",
                              f"similar_agents_general_crossown_verified_p{priors}"),
                 "rebench": (f"new_tasks_rebench_new_p{priors}", f"similar_agents_general_rebench_p{priors}_repos",
                             f"similar_agents_general_cross_rebench_p{priors}",
                             f"similar_agents_general_crossown_rebench_p{priors}")}
        for bench, names in stems.items():
            t = {c: tracking(s) for c, s in zip(["none", "repos", "cross", "cross, own predictor"], names)}
            if any(v is None for v in t.values()):
                continue
            for llm, (vs, rs) in MATCHES.items():
                for a in (vs if bench == "Verified" else rs):
                    rows.append({"earlier agents": priors, "benchmark": bench, "llm": llm, "agent": a,
                                 "resolve rate": t["none"].loc[a, "true_rate"],
                                 **{f"compute: {c}": t[c].loc[a, "relative_compute"] for c in t},
                                 **{f"coverage: {c}": t[c].loc[a, "coverage"] for c in t}})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "similar_agents_general_cross.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print("\n3. matched LLMs, calibrated on the other benchmark\n" + out.round(3).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("mode", choices=["verified", "rebench", "cross", "crossown", "summary"])
    parser.add_argument("--priors", default="3", help="earlier agents: 3, 10 or all")
    parser.add_argument("--nostatic", action="store_true", help="rebench: the predictions without task-level columns")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.mode == "verified":
        verified(args.priors, args.seed)
    elif args.mode == "rebench":
        rebench(args.priors, args.nostatic, args.seed)
    elif args.mode == "cross":
        cross(args.priors, args.seed)
    elif args.mode == "crossown":
        cross_own(args.priors, args.seed)
    else:
        summary(args.seed)


if __name__ == "__main__":
    main()
