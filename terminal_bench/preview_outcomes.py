"""What the outcomes alone say, on development agents only: luck and task history.

    .venv/bin/python -I terminal_bench/preview_outcomes.py data/tb2_sample

Reads the job-level outcomes (outcomes.py) and the proposed split (split.py). Test agents are
dropped before anything is computed. A missing reward counts as a failure (the leaderboard's
rule). For each development agent with at least 2 trials per task:

    luck share       within-task variance across its own trials / its outcome variance
                     (SWE-rebench leaderboard, 5 runs per task: median 30%)
    agree            chance that two of its trials on one task have the same outcome, against
                     the chance level p^2 + (1 - p)^2 (A3: 90% Nebius OpenHands, 77% our Qwen)
    task history     the task's solve rate over every other dev and history agent's trials (never
                     test agents, never its own twin group) as the step-0 prediction: AUC and
                     Brier score (SWE-bench Verified, held-out agents: AUC 0.92, Brier 0.126),
                     raw and after a logistic recalibration on the agent's own trials (in sample:
                     an optimistic bound for knowing the agent's strength, as in C1)

Output: terminal_bench/results/preview_outcomes.csv (one row per dev agent) and medians printed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    split = pd.read_csv(HERE / "split.csv").set_index("submission")
    o = pd.read_parquet(args.root / "outcomes_from_jobs.parquet")
    o = o[o["_merge"] == "both"] if "_merge" in o else o[o["eval"].notna()]
    o = o.assign(role=o["submission"].map(split["role"]), group=o["submission"].map(split["group"]))
    o = o[o["role"].isin(["dev", "history"])].copy()  # test agents never enter
    o["y"] = (o["reward"] == 1.0).astype(float)

    per_task = o.groupby(["task", "group", "submission"])["y"].agg(["sum", "count"]).reset_index()
    rows = []
    for agent, g in o[o["role"] == "dev"].groupby("submission"):
        group = g["group"].iloc[0]
        others = per_task[per_task["group"] != group].groupby("task")[["sum", "count"]].sum()
        rate = (others["sum"] / others["count"]).reindex(g["task"]).to_numpy()
        y = g["y"].to_numpy()
        stats = g.groupby("task")["y"].agg(["sum", "count", "var"])
        p = y.mean()
        logit = np.log(np.clip(rate, 0.01, 0.99) / (1 - np.clip(rate, 0.01, 0.99))).reshape(-1, 1)
        cal = (LogisticRegression(C=1e6).fit(logit, y).predict_proba(logit)[:, 1] if 0 < p < 1 else np.full(len(y), p))
        row = {"agent": agent, "trials": len(g), "tasks": g["task"].nunique(), "rate": p,
               "brier_recalibrated": float(np.mean((cal - y) ** 2)),
               "auc_task_rate": roc_auc_score(y, rate) if 0 < p < 1 else np.nan,
               "brier_task_rate": float(np.mean((rate - y) ** 2)), "brier_constant": p * (1 - p)}
        if stats["count"].min() >= 2:
            n, s = stats["count"], stats["sum"]
            agree = (s * (s - 1) + (n - s) * (n - s - 1)) / (n * (n - 1))
            row.update(luck_share=stats["var"].mean() / y.var(ddof=1) if y.var() > 0 else np.nan,
                       agree=agree.mean(), agree_chance=p ** 2 + (1 - p) ** 2,
                       all_same=float(((s == 0) | (s == n)).mean()))
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(HERE / "results" / "preview_outcomes.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.round(3).to_string(index=False))
    mid = out[(out["rate"] >= 0.2) & (out["rate"] <= 0.8)]
    print(f"\n{len(out)} dev agents; medians: luck share {out['luck_share'].median():.3f} "
          f"(agents with 20-80% solved: {mid['luck_share'].median():.3f}, n={len(mid)}), "
          f"agree {out['agree'].median():.3f} vs chance {out['agree_chance'].median():.3f}, "
          f"same result on all trials {out['all_same'].median():.3f}")
    print(f"task history as step-0 prediction: AUC median {out['auc_task_rate'].median():.3f}, "
          f"Brier median {out['brier_task_rate'].median():.3f} (mean {out['brier_task_rate'].mean():.3f}) "
          f"vs constant {out['brier_constant'].median():.3f}; recalibrated median {out['brier_recalibrated'].median():.3f} "
          f"(mean {out['brier_recalibrated'].mean():.3f}); luck floor (within-task variance) median "
          f"{(out['luck_share'] * out['brier_constant']).median():.3f}")


if __name__ == "__main__":
    main()
