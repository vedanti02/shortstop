"""Proposed development/test split of the Terminal-Bench 2.0 submissions, by agent.

    .venv/bin/python -I terminal_bench/split.py          # writes terminal_bench/split.csv

Roles:
    test      10 submissions with logged per-step tokens (tier 1) and a step log for at least 95%
              of their trials, drawn at random within thirds of the leaderboard score. Their
              per-trial outcomes and logs are not read until the predictor, its features and
              every tuning constant are frozen on the development agents.
    dev       every other submission with usable steps (tiers 1 and 2): training, tuning, the
              early-signal test (Step 8b) and the development replays.
    history   submissions without usable steps (tiers 3 and 4): their outcomes only feed the
              task history (other agents' solve rate on each task), for dev and test alike.

Near-identical submissions (same scaffold family, same model) form one group and go to the
same side, so a test agent's twin can never supply its task history:
CodeBrain-1/1.5 on GPT-5.3-Codex, LemonCode/LemonHarness on GPT-5.3-Codex, and Terminus-KIRA
with Meta-Harness (a KIRA variant) on Claude Opus 4.6.

The draw uses each submission's public leaderboard score (stratification only) and a fixed seed.
Output: terminal_bench/split.csv (submission, tier, group, mean_reward, log_coverage, role).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
SEED = 20261212
N_TEST = 10
MIN_COVERAGE = 0.95
TWINS = [
    ("CodeBrain-1__GPT-5.3-Codex", "CodeBrain-1.5__GPT-5.3-Codex"),
    ("LemonCode__GPT-5.3-Codex", "LemonHarness_GPT-5.3-CodeX"),
    ("Terminus-KIRA__Claude-Opus-4.6", "Meta-Harness__Claude-Opus-4.6"),
]


def main() -> None:
    u = pd.read_csv(HERE / "results" / "usability.csv")
    u["group"] = u["submission"]
    for twins in TWINS:
        u.loc[u["submission"].isin(twins), "group"] = twins[0]
    u["role"] = np.where(u["tier"] <= 2, "dev", "history")
    groups = u[u["tier"] <= 2].groupby("group").agg(
        tier=("tier", "max"), coverage=("log_coverage", "min"), reward=("mean_reward", "mean"),
        size=("submission", "size"))
    # Two submissions lack job-level results (WozCode, Crux): no score to stratify on, so not drawn.
    eligible = groups[(groups["tier"] == 1) & (groups["coverage"] >= MIN_COVERAGE) & groups["reward"].notna()].copy()
    eligible["third"] = pd.qcut(eligible["reward"].rank(method="first"), 3, labels=False)
    rng = np.random.default_rng(SEED)
    picked, need = [], N_TEST
    for third, g in eligible.groupby("third"):
        share = round(N_TEST * len(g) / len(eligible)) if third < 2 else need
        order = rng.permutation(g.index.to_numpy())
        for name in order:
            if share <= 0:
                break
            picked.append(name)
            share -= groups.loc[name, "size"]
            need -= groups.loc[name, "size"]
    u.loc[u["group"].isin(picked), "role"] = "test"
    out = u[["submission", "tier", "group", "mean_reward", "log_coverage", "trials", "role"]]
    out.sort_values(["role", "tier", "submission"]).to_csv(HERE / "split.csv", index=False)
    print(out.groupby("role").agg(submissions=("submission", "size"), trials=("trials", "sum"),
                                  reward_min=("mean_reward", "min"), reward_max=("mean_reward", "max")).round(3))
    print("\ntest:", ", ".join(sorted(out.loc[out["role"] == "test", "submission"])))
    print(f"wrote {HERE / 'split.csv'}")


if __name__ == "__main__":
    main()
