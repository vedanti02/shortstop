"""Brand-new tasks with k earlier agents: weight them by how much they resemble the new agent.

    python -I predictor/similar_agents.py base --priors 3                 # fixed earlier agents (k = 3, 10)
    python -I predictor/similar_agents.py weigh --priors 3                # the four variants below
    python -I predictor/similar_agents.py weigh --priors 3 --sets cells   # on new_tasks.py's own draws
    python -I predictor/evaluate.py data/predictor/similar_agents/predictions_p3_fixed_lr.pkl \\
        --name similar_agents_p3_fixed_lr
    python -I predictor/similar_agents.py summary                         # -> results/similar_agents_summary.csv
    python -I predictor/similar_agents.py check        # first guess when 20, 50 or 80% of tasks have finished

new_tasks.py holds agents and tasks out in 5 agent folds x 5 repository folds. All its LightGBM
knows about a scored task is the plain solve rate of k earlier agents. Here the new agent's results
on tasks it has already finished say which earlier agents it resembles, and those count for more.

Earlier agents (--sets):
    fixed   one set of k training agents per scored agent, drawn once (seeded) and used for all
            500 of its tasks, as on a real benchmark. `base` refits new_tasks.py's cell models
            exactly as it fits them, checks the refit against predictions_new_p<k>.pkl with
            new_tasks.py's draws, and re-predicts the scored rows with the fixed set's solve rate.
            predictions_p<k>_fixed_lgbm.pkl is the plain-rate baseline rescored this way.
    cells   new_tasks.py's own draws, replayed from its seeds: a new set per scored agent and
            repository fold, so an earlier agent's weight is learned only on the folds where it
            was drawn. The starting predictions are predictions_new_p<k>.pkl, unchanged.
With --priors all, both are every training agent of the cell, and the start is predictions_new_pall.pkl.

Finished tasks. Each scored agent's tasks are split into two random halves (seeded per agent).
Everything that sets a prediction in one half is fitted on the other half alone: the weights, the
recalibration and how strongly to weight. A run's own outcome never feeds its own prediction; the
other agents' outcomes enter only as earlier results.

Variants: one logistic regression per scored agent on its step rows, each run weighted equally,
as related_runs.with_rates does (L2 penalty 1/C = 0.01 on every slope unless noted):
    recal   logit f                     recalibration only
    plain   logit f, logit r            r: the earlier agents' plain solve rate, smoothed as
                                        with_rates does: log((solved + 0.5) / (k - solved + 0.5))
    agree   logit f, logit r_w          r_w: the rate with weights (A_s / (1 - A_s))^tau, where A_s is
                                        how often earlier agent s had the new agent's outcome on the
                                        finished tasks (smoothed +1 / +2); tau = 0 is plain
    lr      logit f, logit r and, per earlier agent s, y_s - r: an L2-regularized logistic
            regression on the earlier agents' outcomes, shrunk towards equal weights by a penalty
            lambda on the y_s - r coefficients (lambda = infinity is plain)
tau and lambda are chosen per agent and half by 5-fold cross-validation on the finished half
(weighted log loss), from grids that include plain.

Outputs (data/predictor/similar_agents/): predictions_p<k>_<sets>_<variant>.pkl with new_tasks.py's
columns, for evaluate.py; results/similar_agents_weights_p<k>_<sets>.csv, per agent and half:
the chosen tau and lambda, the earlier agent weighted most, and the first guess's log loss and AUC
on the other half for each variant; results/similar_agents_finished.csv from check;
results/similar_agents_summary.csv and results/similar_agents_relatives.csv from summary.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from new_tasks import (
    N_AGENT_FOLDS,
    REPO_FOLDS,
    agent_folds,
    draw,
    fit_new_tasks,
    task_folds,
    test_task_rate,
    train_task_rate,
)
from train_lgbm import GROUPS

DATA = HERE.parent / "data"
NEW = DATA / "predictor" / "new_tasks"
OUT = DATA / "predictor" / "similar_agents"
RESULTS = HERE / "results"
RIDGE = 0.01  # 1 / C of related_runs.with_rates and probe_gain.with_probe
LAMBDAS = [np.inf, 100.0, 30.0, 10.0, 3.0, 1.0, 0.3]  # plain first: it wins ties
TAUS = [0.0, 0.5, 1.0, 2.0, 4.0]
INNER_FOLDS = 5
SALT_SETS, SALT_HALVES, SALT_INNER = 101, 202, 303
VARIANTS = ["recal", "plain", "agree", "lr"]


def k_of(priors: str) -> int | None:
    return None if priors == "all" else int(priors)


def rng_key(k: int | None) -> int:
    """new_tasks.py's seed key for a number of earlier agents."""
    return 10**6 if k is None else k


def fixed_sets(agents: list[str], afold: dict[str, int], k: int | None, seed: int) -> dict[str, list[str]]:
    """One set of k earlier agents per scored agent, from the training agents of its cells."""
    sets = {}
    for n, a in enumerate(agents):
        pool = [b for b in agents if afold[b] != afold[a]]
        rng = np.random.default_rng([seed, SALT_SETS, rng_key(k), n])
        sets[a] = sorted(str(b) for b in draw(pool, k, rng))
    return sets


def cell_sets(agents: list[str], afold: dict[str, int], k: int | None, seed: int) -> dict[tuple[str, int], list[str]]:
    """new_tasks.test_task_rate's draws, replayed: per cell, one draw per scored agent in sorted order."""
    sets = {}
    for i in range(N_AGENT_FOLDS):
        pool = [a for a in agents if afold[a] != i]
        for j in range(len(REPO_FOLDS)):
            rng = np.random.default_rng([seed, rng_key(k), i, j])
            for a in sorted(a for a in agents if afold[a] == i):
                sets[a, j] = [str(b) for b in draw(pool, k, rng)]
    return sets


def load_features(data: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """features_rich.pkl and the outcomes matrix (tasks x agents), as new_tasks.py builds them."""
    features = pd.read_pickle(data / "features_rich.pkl")
    features["task"] = features["task_id"].str.split("@").str[0]
    outcomes = features[features["k"] == 0].pivot_table(index="task", columns="agent",
                                                        values="outcome", aggfunc="mean").dropna()
    return features[features["task"].isin(outcomes.index)].copy(), outcomes


def base(priors: str, data: Path, seed: int) -> None:
    """Refit new_tasks.py's cell models for --priors k and predict with fixed earlier agents."""
    k = k_of(priors)
    if k is None or k == 0:
        raise SystemExit("base is for k = 1, 2, ...: with all, every scored agent's earlier agents are the "
                         "cell's training agents, and weigh starts from predictions_new_pall.pkl")
    features, outcomes = load_features(data)
    agents = sorted(outcomes.columns)
    afold = agent_folds(agents, seed)
    features["agent_fold"] = features["agent"].map(afold)
    folds = task_folds(pd.Series(outcomes.index, index=outcomes.index))
    features["task_fold"] = features["task"].map(folds).to_numpy()
    cols = list(GROUPS["gold"])
    sets = fixed_sets(agents, afold, k, seed)
    reference = pd.read_pickle(NEW / f"predictions_new_p{priors}.pkl")
    same_rows = (reference.index.equals(features.index)
                 and (reference["task_id"].to_numpy() == features["task_id"].to_numpy()).all()
                 and (reference["agent"].to_numpy() == features["agent"].to_numpy()).all())
    if not same_rows:
        raise SystemExit(f"predictions_new_p{priors}.pkl does not follow features_rich.pkl's rows")

    refit = pd.Series(np.nan, index=features.index)
    fixed = pd.Series(np.nan, index=features.index)
    for i in range(N_AGENT_FOLDS):
        train_agents = [a for a in agents if afold[a] != i]
        for j in range(len(REPO_FOLDS)):
            start = time.time()
            train = features[features["agent"].isin(train_agents) & (features["task_fold"] != j)].copy()
            is_test = (features["agent_fold"] == i) & (features["task_fold"] == j)
            test = features[is_test].copy()
            train["task_rate"] = train_task_rate(train, outcomes, train_agents, k, seed)
            test["task_rate"] = test_task_rate(test, outcomes, train_agents, k,
                                               np.random.default_rng([seed, rng_key(k), i, j]))
            model = fit_new_tasks(train, cols, seed)
            refit[is_test] = model.predict(test[cols], num_iteration=model.best_iteration)
            for a in test["agent"].unique():
                here = test["agent"] == a
                test.loc[here, "task_rate"] = test.loc[here, "task"].map(outcomes[sets[a]].mean(axis=1))
            fixed[is_test] = model.predict(test[cols], num_iteration=model.best_iteration)
            gap = (refit[is_test] - reference.loc[is_test, "f"]).abs().max()
            print(f"cell {i},{j}: {model.best_iteration} trees, largest gap to new_tasks.py {gap:.1e}, "
                  f"{time.time() - start:.0f}s", flush=True)

    gap = (refit - reference["f"]).abs()
    print(f"refit vs new_tasks.py's predictions: largest gap {gap.max():.1e}, rows within 1e-9 {(gap < 1e-9).mean():.1%}")
    OUT.mkdir(parents=True, exist_ok=True)
    out = features[["agent", "task_id", "k", "next_cost", "outcome"]].copy()
    out["f"] = fixed
    if out["f"].isna().any():
        raise SystemExit("some rows got no prediction")
    out.to_pickle(OUT / f"predictions_p{priors}_fixed_lgbm.pkl")
    (OUT / f"earlier_p{priors}_fixed.json").write_text(json.dumps(sets, indent=1))
    first = out[out["k"] == 0]
    auc = first.groupby("agent").apply(lambda g: roc_auc_score(g["outcome"], g["f"]), include_groups=False)
    print(f"fixed earlier agents: step-0 AUC {auc.mean():.3f} (mean over {len(auc)} agents)")
    print(f"wrote {OUT / f'predictions_p{priors}_fixed_lgbm.pkl'}")


def earlier_masks(sets: str, agents: list[str], afold: dict[str, int], k: int | None, seed: int,
                  tasks: pd.Index, tfold: np.ndarray) -> dict[str, np.ndarray]:
    """Per scored agent, a (task x agent) 0/1 array: whose results on the task are known before it."""
    masks = {}
    if sets == "fixed" or k is None:
        chosen = fixed_sets(agents, afold, k, seed)
        for a in agents:
            masks[a] = np.tile(np.isin(agents, chosen[a]), (len(tasks), 1)).astype(float)
        return masks
    chosen = cell_sets(agents, afold, k, seed)
    for a in agents:
        m = np.zeros((len(tasks), len(agents)))
        for j in range(len(REPO_FOLDS)):
            m[np.ix_(tfold == j, np.isin(agents, chosen[a, j]))] = 1.0
        masks[a] = m
    return masks


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def smoothed(solved: np.ndarray, n: np.ndarray) -> np.ndarray:
    """related_runs.with_rates' smoothed logit of a solve rate."""
    return np.log((solved + 0.5) / (n - solved + 0.5))


def fit_logit(X: np.ndarray, y: np.ndarray, w: np.ndarray, pen: np.ndarray) -> np.ndarray:
    """Weighted logistic regression with an L2 penalty per column (0: unpenalized)."""
    def loss(beta):
        z = X @ beta
        value = w @ (np.logaddexp(0.0, z) - y * z) + 0.5 * pen @ beta**2
        return value, X.T @ (w * (expit(z) - y)) + pen * beta
    return minimize(loss, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B",
                    options={"maxiter": 5000}).x


def log_loss(X: np.ndarray, y: np.ndarray, w: np.ndarray, beta: np.ndarray) -> float:
    z = X @ beta
    return float(w @ (np.logaddexp(0.0, z) - y * z))


class Agent:
    """One scored agent's step rows, its earlier agents' results and the variants' design matrices."""

    def __init__(self, rows: pd.DataFrame, outcomes: pd.DataFrame, mask: np.ndarray, own: str):
        tasks = outcomes.index
        self.t = tasks.get_indexer(rows["task"])
        self.z = logit(rows["f"].to_numpy())
        self.y = rows["outcome"].to_numpy(float)
        self.w = 1 / rows.groupby("task_id")["k"].transform("size").to_numpy()
        self.first = (rows["k"] == 0).to_numpy()
        used = mask.any(axis=0)
        self.names = list(outcomes.columns[used])
        self.Ys, self.Ms = outcomes.to_numpy()[:, used], mask[:, used]
        self.ya = outcomes[own].to_numpy()
        self.n = self.Ms.sum(axis=1)
        solved = (self.Ys * self.Ms).sum(axis=1)
        self.L = smoothed(solved, self.n)
        self.dev = self.Ms * (self.Ys - (solved / self.n)[:, None])

    def agreement(self, finished: np.ndarray) -> np.ndarray:
        """A_s: how often each earlier agent had the new agent's outcome on finished tasks it ran."""
        seen = (self.Ms > 0) & finished[:, None]
        same = seen & (self.Ys == self.ya[:, None])
        return (same.sum(axis=0) + 1) / (seen.sum(axis=0) + 2)

    def weighted_L(self, A: np.ndarray, tau: float) -> np.ndarray:
        wts = np.exp(tau * np.log(A / (1 - A)))
        share = (self.Ms * wts * self.Ys).sum(axis=1) / (self.Ms * wts).sum(axis=1)
        return smoothed(share * self.n, self.n)

    def design(self, variant: str, task_col: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Row-level design matrix (intercept first) and per-column penalties, before lambda."""
        ones = np.ones(len(self.z))
        if variant == "recal":
            return np.column_stack([ones, self.z]), np.array([0.0, RIDGE])
        if variant in ("plain", "agree"):
            col = self.L if task_col is None else task_col
            return np.column_stack([ones, self.z, col[self.t]]), np.array([0.0, RIDGE, RIDGE])
        X = np.column_stack([ones, self.z, self.L[self.t], self.dev[self.t]])
        return X, np.r_[0.0, RIDGE, RIDGE, np.ones(self.dev.shape[1])]


def choose(candidates: list, build, rows_of_fold: list[tuple[np.ndarray, np.ndarray]], y, w):
    """The candidate with the lowest cross-validated weighted log loss (ties go to the first)."""
    best, best_loss = None, np.inf
    for c in candidates:
        total = 0.0
        for m, (fit_r, held_r) in enumerate(rows_of_fold):
            X, pen = build(c, m)
            beta = fit_logit(X[fit_r], y[fit_r], w[fit_r], pen)
            total += log_loss(X[held_r], y[held_r], w[held_r], beta)
        if total < best_loss - 1e-9:
            best, best_loss = c, total
    return best


def weigh_agent(ag: Agent, splits: list[tuple[np.ndarray, np.ndarray]], inner: np.ndarray) -> tuple[dict, list[dict]]:
    """Predictions of every variant for one agent's target tasks of each split, fitted on its finished
    tasks alone. splits: (finished, target) task masks; with halves, each task is a target once."""
    f = {v: np.full(len(ag.z), np.nan) for v in VARIANTS}
    notes = []
    for b, (finished, target) in enumerate(splits):
        fit_r, target_r = finished[ag.t], target[ag.t]
        folds = [((finished & (inner != m))[ag.t], (finished & (inner == m))[ag.t]) for m in range(INNER_FOLDS)]
        note = {"split": b, "finished tasks": int(finished.sum())}

        for v in ("recal", "plain"):
            X, pen = ag.design(v)
            f[v][target_r] = expit(X[target_r] @ fit_logit(X[fit_r], ag.y[fit_r], ag.w[fit_r], pen))

        # agree: weights from the finished tasks (inside the cross-validation, from its training folds)
        def agree_build(tau, m, finished=finished):
            A = ag.agreement(finished & (inner != m)) if m is not None else ag.agreement(finished)
            return ag.design("agree", ag.weighted_L(A, tau))
        tau = choose(TAUS, agree_build, folds, ag.y, ag.w)
        X, pen = agree_build(tau, None)
        f["agree"][target_r] = expit(X[target_r] @ fit_logit(X[fit_r], ag.y[fit_r], ag.w[fit_r], pen))
        A = ag.agreement(finished)
        note.update(tau=tau, top_agree=ag.names[int(np.argmax(A))], top_agree_A=float(A.max()))

        # lr: earlier agents' outcomes around the plain rate, shrunk towards equal weights
        X_lr, pen_lr = ag.design("lr")
        X_plain, pen_plain = ag.design("plain")

        def lr_build(lam, m, X_lr=X_lr, pen_lr=pen_lr, X_plain=X_plain, pen_plain=pen_plain):
            if np.isinf(lam):
                return X_plain, pen_plain
            return X_lr, np.where(np.arange(len(pen_lr)) >= 3, lam, pen_lr)
        lam = choose(LAMBDAS, lr_build, folds, ag.y, ag.w)
        X, pen = lr_build(lam, None)
        beta = fit_logit(X[fit_r], ag.y[fit_r], ag.w[fit_r], pen)
        f["lr"][target_r] = expit(X[target_r] @ beta)
        delta = beta[3:] if not np.isinf(lam) else np.zeros(len(ag.names))
        note.update(lam=lam, top_lr=ag.names[int(np.argmax(delta))] if delta.any() else "",
                    top_lr_delta=float(delta.max()), coef_plain_rate=float(beta[2]))

        first = target_r & ag.first
        for v in VARIANTS:
            p = np.clip(f[v][first], 1e-6, 1 - 1e-6)
            y = ag.y[first]
            note[f"logloss_{v}"] = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
            note[f"auc_{v}"] = roc_auc_score(y, p) if 0 < y.mean() < 1 else np.nan
        notes.append(note)
    return f, notes


def starting_point(priors: str, sets: str, seed: int):
    """The starting predictions, the outcomes matrix and each scored agent's earlier-agent mask."""
    k = k_of(priors)
    if k == 0:
        raise SystemExit("with no earlier agents there is nothing to weight")
    if k is None:
        sets = "fixed"  # every training agent: the same for both kinds of sets
        start_from = NEW / "predictions_new_pall.pkl"
    elif sets == "fixed":
        start_from = OUT / f"predictions_p{priors}_fixed_lgbm.pkl"
        if not start_from.exists():
            raise SystemExit(f"{start_from} is missing: run base --priors {priors} first")
    else:
        start_from = NEW / f"predictions_new_p{priors}.pkl"
    P = pd.read_pickle(start_from)
    P["task"] = P["task_id"].str.split("@").str[0]
    outcomes = P[P["k"] == 0].pivot_table(index="task", columns="agent", values="outcome", aggfunc="mean")
    if outcomes.isna().any().any():
        raise SystemExit("every agent must have run every task")
    agents = sorted(outcomes.columns)
    afold = agent_folds(agents, seed)
    tfold = task_folds(pd.Series(outcomes.index, index=outcomes.index)).to_numpy()
    masks = earlier_masks(sets, agents, afold, k, seed, outcomes.index, tfold)
    print(f"start: {start_from.name}; earlier agents per task: {sorted({int(m.sum(axis=1).max()) for m in masks.values()})}; "
          f"distinct earlier agents per scored agent: median {np.median([m.any(axis=0).sum() for m in masks.values()]):.0f}")
    return P, outcomes, agents, masks, sets


def parts_of(n_tasks: int, parts: int, n: int, seed: int) -> np.ndarray:
    """Random parts of a scored agent's tasks (seeded per agent); parts = 2 gives weigh's halves."""
    return np.random.default_rng([seed, SALT_HALVES, n]).permutation(n_tasks) % parts


def weigh(priors: str, sets: str, seed: int) -> None:
    P, outcomes, agents, masks, sets = starting_point(priors, sets, seed)
    f = {v: pd.Series(np.nan, index=P.index) for v in VARIANTS}
    notes = []
    for n, a in enumerate(agents):
        start = time.time()
        rows = P[P["agent"] == a]
        ag = Agent(rows, outcomes, masks[a], a)
        half = parts_of(len(outcomes), 2, n, seed)
        inner = np.random.default_rng([seed, SALT_INNER, n]).permutation(len(outcomes)) % INNER_FOLDS
        pred, agent_notes = weigh_agent(ag, [(half != b, half == b) for b in (0, 1)], inner)
        for v in VARIANTS:
            f[v][rows.index] = pred[v]
        notes += [{"agent": a, **note} for note in agent_notes]
        last = pd.DataFrame(agent_notes)
        print(f"{a}: tau {list(last['tau'])}, lambda {list(last['lam'])}, first-guess log loss plain "
              f"{last['logloss_plain'].mean():.4f} agree {last['logloss_agree'].mean():.4f} "
              f"lr {last['logloss_lr'].mean():.4f}, {time.time() - start:.0f}s", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    name = f"p{priors}_{sets}"
    for v in VARIANTS:
        out = P[["agent", "task_id", "k", "next_cost", "outcome"]].copy()
        out["f"] = f[v].to_numpy()
        if out["f"].isna().any():
            raise SystemExit(f"{v}: some rows got no prediction")
        out.to_pickle(OUT / f"predictions_{name}_{v}.pkl")
    notes = pd.DataFrame(notes)
    RESULTS.mkdir(exist_ok=True)
    notes.to_csv(RESULTS / f"similar_agents_weights_{name}.csv", index=False)
    means = notes.groupby("agent")[[f"logloss_{v}" for v in VARIANTS] + [f"auc_{v}" for v in VARIANTS]].mean().mean()
    print(means.round(4).to_string())
    print(f"halves with weights (tau > 0): {(notes['tau'] > 0).mean():.0%}; (lambda finite): {np.isfinite(notes['lam']).mean():.0%}")
    print(f"wrote {OUT}/predictions_{name}_<variant>.pkl and {RESULTS / f'similar_agents_weights_{name}.csv'}")


def check(seed: int) -> None:
    """First guess only, fixed earlier agents: does weighting gain more when more of the new agent's
    tasks have finished? 20% (one fifth fitted, the rest predicted), 50% (weigh's halves), 80%."""
    rows = []
    for priors in ["3", "10", "all"]:
        P, outcomes, agents, masks, _ = starting_point(priors, "fixed", seed)
        for n, a in enumerate(agents):
            ag = Agent(P[P["agent"] == a], outcomes, masks[a], a)
            inner = np.random.default_rng([seed, SALT_INNER, n]).permutation(len(outcomes)) % INNER_FOLDS
            five, half = parts_of(len(outcomes), 5, n, seed), parts_of(len(outcomes), 2, n, seed)
            for share, splits in [(0.2, [(five == b, five != b) for b in range(5)]),
                                  (0.5, [(half != b, half == b) for b in (0, 1)]),
                                  (0.8, [(five != b, five == b) for b in range(5)])]:
                _, notes = weigh_agent(ag, splits, inner)
                rows += [{"earlier agents": priors, "finished share": share, "agent": a, **note} for note in notes]
        print(f"{priors} earlier agents done", flush=True)
    cols = [f"logloss_{v}" for v in VARIANTS] + [f"auc_{v}" for v in VARIANTS]
    keys = ["earlier agents", "finished share"]
    per_agent = pd.DataFrame(rows).groupby(keys + ["agent"], sort=False)[cols].mean()
    table = per_agent.groupby(keys, sort=False).mean()
    for v in ("agree", "lr"):
        table[f"agents better than plain: {v}"] = (per_agent[f"logloss_{v}"] < per_agent["logloss_plain"] - 1e-9
                                                   ).groupby(keys, sort=False).sum()
    table.to_csv(RESULTS / "similar_agents_finished.csv")
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(table.round(4).to_string())
    print(f"wrote {RESULTS / 'similar_agents_finished.csv'}")


def geo(x) -> float:
    return float(np.exp(np.mean(np.log(x))))


def resemblance(outcomes: pd.DataFrame) -> pd.DataFrame:
    """Diagnostic only, never used by a prediction: the partial correlation of two agents' outcomes
    beyond the other agents' solve rate (residuals of a quadratic in that rate), over all tasks."""
    Y, n = outcomes.to_numpy(), outcomes.shape[1]
    R = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(i + 1, n):
            rate = np.delete(Y, [i, j], axis=1).mean(axis=1)
            X = np.column_stack([np.ones_like(rate), rate, rate**2])
            res = [Y[:, c] - X @ np.linalg.lstsq(X, Y[:, c], rcond=None)[0] for c in (i, j)]
            R[i, j] = R[j, i] = np.corrcoef(*res)[0, 1]
    return pd.DataFrame(R, index=outcomes.columns, columns=outcomes.columns)


def relatives(seed: int, close: float = 0.2) -> None:
    """Is the gain of weighting over plain confined to agents with a close relative among their
    earlier agents (partial correlation >= close)? -> results/similar_agents_relatives.csv"""
    P = pd.read_pickle(NEW / "predictions_new_p3.pkl")
    P = P[P["k"] == 0].assign(task=lambda d: d["task_id"].str.split("@").str[0])
    outcomes = P.pivot_table(index="task", columns="agent", values="outcome", aggfunc="mean")
    agents = sorted(outcomes.columns)
    outcomes = outcomes[agents]
    R = resemblance(outcomes).to_numpy()
    afold = agent_folds(agents, seed)
    tfold = task_folds(pd.Series(outcomes.index, index=outcomes.index)).to_numpy()
    rows = []
    for priors, sets in [("3", "fixed"), ("3", "cells"), ("10", "fixed"), ("10", "cells"), ("all", "fixed")]:
        stems = {v: RESULTS / f"similar_agents_p{priors}_{sets}_{v}_policy.csv" for v in ("plain", "agree", "lr")}
        if not all(p.exists() for p in stems.values()):
            continue
        comp = {v: pd.read_csv(p).query("policy == 'tracking'").set_index("agent")["relative_compute"]
                for v, p in stems.items()}
        masks = earlier_masks(sets, agents, afold, k_of(priors), seed, outcomes.index, tfold)
        best = pd.Series({a: np.nanmax(np.where(masks[a].any(axis=0), R[i], np.nan)) for i, a in enumerate(agents)})
        near = best >= close
        for v in ("agree", "lr"):
            ratio = comp[v] / comp["plain"].loc[comp[v].index]
            rows.append({"earlier agents": priors, "sets": sets, "variant": v,
                         "agents with a close relative": int(near.sum()),
                         "vs plain: those agents": geo(ratio[near[ratio.index]]),
                         "vs plain: the others": geo(ratio[~near[ratio.index]])})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "similar_agents_relatives.csv", index=False)
    print(f"\ncompute ratio to plain, by whether an earlier agent is a close relative (partial correlation >= {close}):")
    print(out.round(3).to_string(index=False))
    print(f"wrote {RESULTS / 'similar_agents_relatives.csv'}")


def summary() -> None:
    """One row per scored predictions file, with the per-agent comparison to plain (same sets and k)."""
    def scores(stem: str) -> pd.DataFrame | None:
        policy, signal = RESULTS / f"{stem}_policy.csv", RESULTS / f"{stem}_signal.csv"
        if not policy.exists():
            return None
        track = pd.read_csv(policy).query("policy == 'tracking'").set_index("agent")
        return track.join(pd.read_csv(signal).set_index("agent")[["auc_0.0"]])

    rows = []
    for priors in ["3", "10", "all"]:
        entries = [("new_tasks.py (its draws)", "plain rate in LightGBM", f"new_tasks_new_p{priors}")]
        for sets in (["fixed"] if priors == "all" else ["fixed", "cells"]):
            entries += [(sets, v, f"similar_agents_p{priors}_{sets}_{v}") for v in ["lgbm"] + VARIANTS]
        for sets, variant, stem in entries:
            s = scores(stem)
            if s is None:
                continue
            row = {"earlier agents": priors, "sets": sets, "variant": variant, "file": stem,
                   "first-guess AUC": s["auc_0.0"].mean(), "compute (geo. mean)": geo(s["relative_compute"]),
                   "compute (median)": s["relative_compute"].median(), "coverage": s["coverage"].mean(),
                   "worst coverage": s["coverage"].min(),
                   "agents above 100%": int((s["relative_compute"] > 1).sum())}
            plain = scores(f"similar_agents_p{priors}_{sets}_plain") if variant in ("agree", "lr") else None
            if plain is not None:
                ratio = s["relative_compute"] / plain.loc[s.index, "relative_compute"]
                boot = np.random.default_rng(0).choice(np.log(ratio), size=(2000, len(ratio))).mean(axis=1)
                row["vs plain: compute ratio (geo. mean)"] = geo(ratio)
                row["vs plain: 90% interval (bootstrap over agents)"] = \
                    f"{np.exp(np.quantile(boot, 0.05)):.3f} to {np.exp(np.quantile(boot, 0.95)):.3f}"
                row["vs plain: agents better / worse"] = f"{int((ratio < 1 - 1e-9).sum())} / {int((ratio > 1 + 1e-9).sum())}"
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "similar_agents_summary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(out.drop(columns="file").round(3).to_string(index=False))
    print(f"wrote {RESULTS / 'similar_agents_summary.csv'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("mode", choices=["base", "weigh", "check", "summary"])
    parser.add_argument("--priors", default="3", help="how many earlier agents: a number, or 'all'")
    parser.add_argument("--sets", choices=["fixed", "cells"], default="fixed",
                        help="fixed: one set of earlier agents per scored agent; cells: new_tasks.py's draws")
    parser.add_argument("--data", type=Path, default=DATA / "swebench_verified")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.mode == "base":
        base(args.priors, args.data, args.seed)
    elif args.mode == "weigh":
        weigh(args.priors, args.sets, args.seed)
    elif args.mode == "check":
        check(args.seed)
    else:
        summary()
        relatives(args.seed)


if __name__ == "__main__":
    main()
