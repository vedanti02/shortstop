"""Benchmark-agnostic step features for Terminal-Bench 2.0 runs, one row per step prefix.

    .venv/bin/python -I terminal_bench/step_features_tb2.py data/tb2/steps/<submission>.jsonl.gz [--exit-codes-logged]

convert_tb2.py calls features() for every submission it converts and writes
data/tb2/features/<submission>.pkl; the command above rebuilds one file by hand.

Same layout as predictor/step_features.py: a run of T steps gives rows k = 0..T-1, row k describes
what is known after k steps and carries the cost of step k + 1 (next_cost). The counts come from
its RunFeatures, so they are identical to the SWE-bench ones, but the reference-solution (gold)
columns are dropped: Terminal-Bench's solutions and tests are never read. Added:

    exit_codes_logged   1 if the agent's log format shows exit codes; where it does not (the
                        Terminus family reads a tmux screen), nonzero_exits and last_nonzero_exit
                        are missing (NaN) instead of 0
    shell_errors        steps whose output shows a shell or compiler error (command not found,
                        No such file or directory, Permission denied, Segmentation fault, error:,
                        fatal:, ...), whatever the format; last_shell_error for the latest step
    check_runs          the agent's own checks: test runners of any language, make test/check,
                        scripts named test*/check*/verify*, py_compile, bash -n; last_check_status
                        (1 passed, -1 failed, 0 unclear) and steps_since_check
    elapsed_s           wall-clock seconds from the agent's start to the latest step (NaN when the
                        log has no timestamps)

The task's time limit and other agents' solve rate on the task (task history) are added at
training time, from data/tb2/task_time_limits.csv and data/tb2/outcomes.parquet.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "predictor"))
from step_features import RETURNCODE, RunFeatures, command

DROP = ["f2p_file_runs", "f2p_name_mentions", "f2p_last_status", "gold_viewed_frac", "gold_found_frac",
        "gold_edited_frac", "nongold_edited_n", "diff_gold_frac", "diff_nongold_n", "gold_lines",
        "gold_files_n", "f2p_n", "repo_code"]
SHELL_ERROR = re.compile(r"command not found|No such file or directory|Permission denied|Segmentation fault"
                         r"|core dumped|\bKilled\b|\bfatal:|\berror:|cannot access|\bpanic:|Illegal instruction"
                         r"|ModuleNotFoundError|ImportError|SyntaxError")
CHECK = re.compile(r"pytest|unittest|\bmake\s+(?:test|check)\b|\bctest\b|cargo\s+test|go\s+test|npm\s+(?:run\s+)?test"
                   r"|yarn\s+test|\bbats\b|\btest_\w*\.(?:py|sh|r|js|ts)\b|\b(?:run_)?tests?\.(?:py|sh)\b"
                   r"|\bverify\w*\.(?:py|sh)\b|\bcheck\w*\.(?:py|sh)\b|py_compile|\bbash\s+-n\b", re.IGNORECASE)
PASS_TEXT = re.compile(r"\b\d+ passed\b|\bPASS(?:ED)?\b|\bOK\b|\bAll tests passed\b", re.IGNORECASE)
FAIL_TEXT = re.compile(r"\b\d+ failed\b|\bFAIL(?:ED|URE)?\b|Traceback|\bError\b|AssertionError")


class ExtraFeatures:
    """The Terminal-Bench additions, updated one step at a time like RunFeatures."""

    def __init__(self) -> None:
        self.shell_errors, self.last_shell_error = 0, 0
        self.check_runs, self.last_check_status, self.since_check = 0, 0, -1
        self.elapsed = 0.0

    def row(self) -> dict:
        return {"shell_errors": self.shell_errors, "last_shell_error": self.last_shell_error,
                "check_runs": self.check_runs, "last_check_status": self.last_check_status,
                "steps_since_check": self.since_check, "elapsed_s": self.elapsed}

    def update(self, step: dict) -> None:
        obs, action = step["observation"], step["action"]
        self.last_shell_error = int(bool(SHELL_ERROR.search(obs)))
        self.shell_errors += self.last_shell_error
        if action and CHECK.search(command(action)):
            self.check_runs += 1
            self.since_check = 0
            m = RETURNCODE.search(obs)
            if m:
                self.last_check_status = 1 if int(m.group(1)) == 0 else -1
            elif FAIL_TEXT.search(obs):
                self.last_check_status = -1
            elif PASS_TEXT.search(obs):
                self.last_check_status = 1
            else:
                self.last_check_status = 0
        elif self.since_check >= 0:
            self.since_check += 1
        e = step.get("elapsed_s")
        self.elapsed = float(e) if e is not None else np.nan


def run_rows(steps: list[dict], exit_codes_logged: bool) -> list[dict]:
    base, extra = RunFeatures(None), ExtraFeatures()
    rows = []
    for step in steps:
        row = {"task_id": step["task_id"], "agent": step["agent"], **base.row(), **extra.row(),
               "next_cost": step["tokens_in"] + step["tokens_out"], "outcome": step["outcome"]}
        if base.k == 0:
            row["elapsed_s"] = 0.0
        rows.append(row)
        base.update(step)
        extra.update(step)
    for row in rows:
        for c in DROP:
            row.pop(c, None)
        row["exit_codes_logged"] = int(exit_codes_logged)
        if not exit_codes_logged:
            row["nonzero_exits"] = np.nan
            row["last_nonzero_exit"] = np.nan
    return rows


def features(steps: list[dict], exit_codes_logged: bool) -> pd.DataFrame:
    """Feature rows for one submission's steps (rows of one run are contiguous and in order)."""
    rows, run, key = [], [], None
    for step in steps:
        if step["task_id"] != key and run:
            rows += run_rows(run, exit_codes_logged)
            run = []
        key = step["task_id"]
        run.append(step)
    if run:
        rows += run_rows(run, exit_codes_logged)
    df = pd.DataFrame(rows)
    num = df.columns.difference(["task_id", "agent"])
    df[num] = df[num].astype(np.float32)
    df[["task_id", "agent"]] = df[["task_id", "agent"]].astype("category")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("steps", type=Path)
    parser.add_argument("--exit-codes-logged", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    with gzip.open(args.steps, "rt") as f:
        steps = [json.loads(line) for line in f]
    df = features(steps, args.exit_codes_logged)
    out = args.out or args.steps.with_suffix("").with_suffix(".features.pkl")
    df.to_pickle(out)
    print(f"wrote {out}: {len(df)} rows, {df.shape[1]} columns")


if __name__ == "__main__":
    main()
