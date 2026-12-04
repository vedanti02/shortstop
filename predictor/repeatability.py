"""How repeatable is an agent? How often two runs of the same agent on a task agree.

    python -I predictor/repeatability.py

One earlier run of an agent is worth more as task history the more repeatable the agent is: on
Nebius's OpenHands runs one earlier run brings compute to 40-47% (Vedanti's openhands_warm_start.py),
on the Qwen arms about 64-71% (NEW_TASKS.md section 4). This measures the agreement directly:

    Nebius OpenHands   Qwen3-Coder-480B, repeated logged runs per task (data/openhands/nebius.jsonl.gz)
    Qwen baseline      the two full runs of the Qwen3-Coder-30B baseline arm on tasks 0-100 of
                       tool_ab/configs/tasks.txt (data/tool_ab and data/probes)

Per agent: tasks with two or more runs, the solve rate, how often two runs of a task agree (over all
pairs of its runs), what independent coin flips at that solve rate would give, and the share of tasks
with the same result on every run. Lines are scanned as text (task id first, outcome last) because
the Nebius file has millions of steps.
Output: predictor/results/repeatability.csv
"""

from __future__ import annotations

import argparse
import gzip
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parent / "results"


def outcomes(path: Path) -> dict[str, dict[int, float]]:
    """{task: {run: outcome}} from a step-per-line JSONL(.gz) whose task_id is "task@run"."""
    out: dict[str, dict[int, float]] = {}
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        for line in f:
            i = line.find('"task_id": "') + 12
            j = line.rfind('"outcome": ')
            if i < 12 or j < 0:
                continue
            task, _, run = line[i:line.find('"', i)].partition("@")
            out.setdefault(task, {})[int(run or 0)] = float(line[j + 11:].strip().rstrip("}").strip())
    return out


def summary(name: str, by_task: dict[str, dict[int, float]]) -> dict:
    multi = {t: r for t, r in by_task.items() if len(r) >= 2}
    pairs = [(r[a], r[b]) for r in multi.values() for a, b in itertools.combinations(sorted(r), 2)]
    rate = float(np.mean([v for r in multi.values() for v in r.values()]))
    return {"agent": name, "tasks": len(multi), "median_runs_per_task": float(np.median([len(r) for r in multi.values()])),
            "solve_rate": rate, "two_runs_agree": float(np.mean([x == y for x, y in pairs])),
            "agree_if_independent": rate**2 + (1 - rate) ** 2,
            "same_result_every_run": float(np.mean([len(set(r.values())) == 1 for r in multi.values()]))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--nebius", type=Path, default=Path("data/openhands/nebius.jsonl.gz"))
    parser.add_argument("--qwen", type=Path, nargs=2,
                        default=[Path("data/tool_ab/qwen-baseline.jsonl"), Path("data/probes/qwen-baseline.jsonl")])
    args = parser.parse_args()
    rows = [summary("Nebius OpenHands, Qwen3-Coder-480B", outcomes(args.nebius))]
    first, second = (outcomes(p) for p in args.qwen)
    rows.append(summary("Qwen3-Coder-30B baseline arm, two runs",
                        {t: {0: first[t][0], 1: second[t][0]} for t in first if t in second}))
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "repeatability.csv", index=False)
    print(out.round(3).to_string(index=False))
    print("wrote predictor/results/repeatability.csv")


if __name__ == "__main__":
    main()
