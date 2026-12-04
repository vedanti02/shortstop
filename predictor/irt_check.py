"""Does item response theory add anything to the plain solve rate on SWE-bench Verified?

    python -I predictor/irt_check.py

TITRATE, tinyBenchmarks and the IRT literature estimate each task's difficulty and each agent's
ability with item response theory (IRT): P(agent i solves task j) = sigmoid(a_j (theta_i - b_j)),
with a_j = 1 for the Rasch (1PL) model. On the 37 agents x 500 tasks of SWE-bench Verified:

    whole matrix   Rasch difficulty against the solve rate (Spearman), and the spread of the 2PL
                   discriminations a_j
    held out       for each agent, item parameters fitted on the other 36; its tasks ranked by the
                   solve rate over the 36, by Rasch difficulty, and by the 2PL probability at its
                   ability, estimated from n random tasks of its own (AUC on its other tasks, 5 draws)
                   or known exactly (a bound)

Fits are joint MAP with weak priors: theta ~ N(0, 1), b ~ N(0, 3^2), log a ~ N(0, 0.5^2).
Output: predictor/results/irt_check.csv (one row per held-out agent) and irt_check_summary.csv.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import roc_auc_score

RESULTS = Path(__file__).resolve().parent / "results"


def fit(Y: np.ndarray, two_pl: bool, sd_theta: float = 1.0, sd_b: float = 3.0, sd_loga: float = 0.5):
    """Joint MAP fit on a complete 0/1 matrix (agents x tasks). Returns theta, a, b."""
    n, m = Y.shape

    def unpack(p):
        return p[:n], p[n:n + m], (p[n + m:] if two_pl else np.zeros(m))

    def objective(p):
        theta, b, log_a = unpack(p)
        a = np.exp(log_a)
        z = a[None, :] * (theta[:, None] - b[None, :])
        q = expit(z)
        ll = (Y * np.log(np.clip(q, 1e-12, 1)) + (1 - Y) * np.log(np.clip(1 - q, 1e-12, 1))).sum()
        r = Y - q  # d ll / d z
        value = -ll + (theta**2).sum() / (2 * sd_theta**2) + (b**2).sum() / (2 * sd_b**2)
        grad = [-((r * a[None, :]).sum(1) - theta / sd_theta**2), -(-(r * a[None, :]).sum(0) - b / sd_b**2)]
        if two_pl:
            value += (log_a**2).sum() / (2 * sd_loga**2)
            grad.append(-((r * z).sum(0) - log_a / sd_loga**2))
        return value, np.concatenate(grad)

    res = minimize(objective, np.zeros(n + m + (m if two_pl else 0)), jac=True, method="L-BFGS-B",
                   options={"maxiter": 5000})
    theta, b, log_a = unpack(res.x)
    return theta, np.exp(log_a), b


def theta_for(y: np.ndarray, a: np.ndarray, b: np.ndarray, sd: float = 1.0) -> float:
    """MAP ability of one agent from its outcomes y on items (a, b)."""
    def objective(t):
        q = expit(a * (t[0] - b))
        ll = (y * np.log(np.clip(q, 1e-12, 1)) + (1 - y) * np.log(np.clip(1 - q, 1e-12, 1))).sum()
        return -ll + t[0] ** 2 / (2 * sd**2)
    return float(minimize(objective, [0.0], method="L-BFGS-B").x[0])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--features", type=Path, default=Path("data/swebench_verified/features.pkl"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    f = pd.read_pickle(args.features)
    table = f[f["k"] == 0].pivot(index="task_id", columns="agent", values="outcome").dropna()
    agents, M = list(table.columns), table.to_numpy(float).T  # agents x tasks
    rate = M.mean(0)
    _, _, b1 = fit(M, two_pl=False)
    _, a2, b2 = fit(M, two_pl=True)
    whole = {"agents": M.shape[0], "tasks": M.shape[1], "solved_by_all": int((rate == 1).sum()),
             "solved_by_none": int((rate == 0).sum()),
             "agent_solve_rate_min": float(M.mean(1).min()), "agent_solve_rate_max": float(M.mean(1).max()),
             "spearman_rasch_difficulty_vs_solve_rate": float(pd.Series(b1).corr(pd.Series(-rate), method="spearman")),
             "spearman_2pl_difficulty_vs_solve_rate": float(pd.Series(b2).corr(pd.Series(-rate), method="spearman")),
             "discrimination_median": float(np.median(a2)), "discrimination_p10": float(np.quantile(a2, 0.1)),
             "discrimination_p90": float(np.quantile(a2, 0.9))}
    print(", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in whole.items()), flush=True)

    rng = np.random.default_rng(args.seed)
    rows = []
    for i, agent in enumerate(agents):
        others, y = np.delete(M, i, axis=0), M[i]
        if y.min() == y.max():
            continue
        solve_rate = others.mean(0)
        _, _, rasch_b = fit(others, two_pl=False)
        _, a, b = fit(others, two_pl=True)
        row = {"agent": agent, "solve_rate": float(y.mean()), "auc_solve_rate": roc_auc_score(y, solve_rate),
               "auc_rasch": roc_auc_score(y, -rasch_b),
               "auc_2pl_true_ability": roc_auc_score(y, expit(a * (theta_for(y, a, b) - b)))}
        for n in (10, 25, 50):
            auc_2pl, auc_rate = [], []
            for _ in range(5):
                seen = rng.choice(len(y), n, replace=False)
                rest = np.setdiff1d(np.arange(len(y)), seen)
                if y[rest].min() == y[rest].max():
                    continue
                theta = theta_for(y[seen], a[seen], b[seen])
                auc_2pl.append(roc_auc_score(y[rest], expit(a[rest] * (theta - b[rest]))))
                auc_rate.append(roc_auc_score(y[rest], solve_rate[rest]))
            row[f"auc_2pl_ability_from_{n}"] = float(np.mean(auc_2pl))
            row[f"auc_solve_rate_same_tasks_{n}"] = float(np.mean(auc_rate))
        rows.append(row)
        print(f"{i + 1}/{len(agents)} {agent}: solve rate {row['auc_solve_rate']:.3f}, "
              f"2PL (ability from 25) {row['auc_2pl_ability_from_25']:.3f}", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "irt_check.csv", index=False)
    aucs = out[[c for c in out.columns if c.startswith("auc")]].mean().to_dict()
    gain = out["auc_2pl_ability_from_25"] - out["auc_solve_rate_same_tasks_25"]
    summary = {**whole, **{f"mean_{k}": v for k, v in aucs.items()},
               "mean_2pl_gain_over_solve_rate_25": float(gain.mean()), "agents_2pl_better_25": int((gain > 0).sum())}
    pd.DataFrame([summary]).to_csv(RESULTS / "irt_check_summary.csv", index=False)
    print(pd.Series(summary).to_string())
    print("wrote predictor/results/irt_check.csv and irt_check_summary.csv")


if __name__ == "__main__":
    main()
