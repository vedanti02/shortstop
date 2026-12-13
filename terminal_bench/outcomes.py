"""Every trial's pass/fail from the job-level result.json files, checked against the listing.

    .venv/bin/python -I terminal_bench/outcomes.py data/tb2_sample

Harbor writes one result.json per job folder whose stats.evals.<agent>__<model>__<dataset> holds
reward_stats.reward: {"1.0": [trial names], "0.0": [...]} and exception_stats: {error type: [trial
names]}. That is every outcome in about 2 MB, against 155 MB for the 32,803 per-trial result.json
files (which add tokens, cost and timing; phase 2 needs those). This script reads the job-level
files only and reports how many trials in the listing they cover.

Output: data/tb2_sample/outcomes_from_jobs.parquet (submission, job, trial, task, reward,
exception) and terminal_bench/results/outcomes_by_submission.csv (per submission: trials,
covered, mean reward, tasks, trials per task, errors).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).parent / "results"


def read_jobs(root: Path) -> pd.DataFrame:
    rows = []
    base = root / "submissions" / "terminal-bench" / "2.0"
    for path in sorted(base.glob("*/*/result.json")):
        submission, job = path.parts[-3], path.parts[-2]
        try:
            stats = json.loads(path.read_text(errors="replace")).get("stats") or {}
        except (json.JSONDecodeError, OSError) as err:
            print(f"unreadable {path}: {type(err).__name__}")
            continue
        for eval_name, ev in (stats.get("evals") or {}).items():
            exceptions = {}
            for kind, trials in (ev.get("exception_stats") or {}).items():
                for trial in trials or []:
                    exceptions[str(trial)] = str(kind)
            seen = set()
            for metric, values in (ev.get("reward_stats") or {}).items():
                for reward, trials in (values or {}).items():
                    for trial in trials or []:
                        seen.add(str(trial))
                        rows.append({"submission": submission, "job": job, "eval": eval_name,
                                     "trial": str(trial), "metric": metric, "reward": float(reward),
                                     "exception": exceptions.get(str(trial))})
            for trial, kind in exceptions.items():  # errored trials with no reward
                if trial not in seen:
                    rows.append({"submission": submission, "job": job, "eval": eval_name, "trial": trial,
                                 "metric": None, "reward": None, "exception": kind})
    df = pd.DataFrame(rows)
    df["task"] = df["trial"].str.replace(r"__[A-Za-z0-9]+$", "", regex=True)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    jobs = read_jobs(args.root)
    print(f"{len(jobs)} trial outcomes from job files; metrics: {jobs['metric'].value_counts(dropna=False).to_dict()}")
    print(f"reward values: {jobs['reward'].value_counts(dropna=False).to_dict()}")

    t = pd.read_parquet(args.root / "tree.parquet")
    parts = t["path"].str.split("/")
    t = t.assign(depth=parts.str.len(), name=parts.str[-1], submission=parts.str[3], job=parts.str[4],
                 trial=parts.str[5])
    listed = t[(t["depth"] == 7) & (t["name"] == "result.json")][["submission", "job", "trial"]]
    listed["task"] = listed["trial"].str.replace(r"__[A-Za-z0-9]+$", "", regex=True)
    merged = listed.merge(jobs.drop(columns="task"), on=["submission", "job", "trial"], how="left",
                          indicator=True)
    extra = jobs.merge(listed, on=["submission", "job", "trial"], how="left", indicator=True)
    print(f"listed trials {len(listed)}; with a job-level outcome {int((merged['_merge'] == 'both').sum())}; "
          f"job-level outcomes without a trial folder {int((extra['_merge'] == 'left_only').sum())}")
    dup = jobs.duplicated(["submission", "job", "trial", "metric"]).sum()
    print(f"duplicate (submission, job, trial) entries: {dup}")

    per = []
    for sub, g in merged.groupby("submission"):
        have = g[g["_merge"] == "both"]
        per.append({"submission": sub, "trials": len(g), "covered": len(have),
                    "reward_missing": int(have["reward"].isna().sum()),
                    "mean_reward": have["reward"].mean(), "tasks": g["task"].nunique(),
                    "trials_per_task_min": g.groupby("task").size().min(),
                    "trials_per_task_max": g.groupby("task").size().max(),
                    "errors": int(have["exception"].notna().sum()),
                    "timeouts": int(have["exception"].fillna("").str.contains("Timeout").sum())})
    per = pd.DataFrame(per).sort_values("mean_reward", ascending=False)
    RESULTS.mkdir(parents=True, exist_ok=True)
    per.to_csv(RESULTS / "outcomes_by_submission.csv", index=False)
    merged.drop(columns="_merge").to_parquet(args.root / "outcomes_from_jobs.parquet")
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 100)
    print(per.round(3).to_string(index=False))
    print(f"\nexception types: {jobs['exception'].value_counts().head(15).to_dict()}")


if __name__ == "__main__":
    main()
