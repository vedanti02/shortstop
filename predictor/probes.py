"""Mid-run test probes: the hidden tests run on the agent's code after each step, never shown to it.

    python -I predictor/probes.py rounds --runs data/probes/runs/baseline   # -> data/probes/rounds/
    python -I predictor/probes.py grade --python <env>/bin/python -w 16     # tool_ab/evaluate.py per round
    python -I predictor/probes.py table --report data/probes/eval/final.json
    python -I predictor/probes.py report                                   # -> results/probes.csv

The runs come from tool_ab/run_arm.py with save_diffs (on in tool_ab/configs/base.yaml): after each
step the agent saves `git diff` of the repository, new files included, taken in a throwaway git
index so neither the repository nor the model sees it (info.step_diffs). Each distinct diff of a
run is graded once by tool_ab/evaluate.py exactly as a submitted patch would be (FAIL_TO_PASS and
PASS_TO_PASS). The probe at a step is the grade of the latest diff taken by then; before the
agent changes anything there is no probe (the unchanged repository fails by construction).

evaluate.py grades one patch per task per run id, so round r holds the r-th distinct diff of every
run that has one. A run with more than --max-probes distinct diffs keeps evenly spaced ones and
always its last. A diff cut by the agent's 50,000-character limit is salvaged by dropping its last,
cut-off file (in the pilot, always a `.backup` copy the agent made of a source file; git lists the
real file first) and is marked `salvaged` in rounds/index.csv; files after the cut are lost.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "probes"
CUT_MARK = "[... diff cut at"


def load_runs(runs: Path) -> dict[str, dict]:
    out = {}
    for path in sorted(runs.glob("*/*.traj.json")):
        traj = json.loads(path.read_text())
        out[path.parent.name] = traj
    return out


def distinct_diffs(traj: dict) -> list[dict]:
    """The run's distinct non-empty diffs in order: [{step, diff}]."""
    rows = []
    for row in traj.get("info", {}).get("step_diffs", []):
        diff = row.get("diff")
        if row.get("unchanged") or not diff or not diff.strip():
            continue
        rows.append({"step": int(row["step"]), "diff": diff})
    return rows


def salvage(diff: str) -> str:
    """A cut diff without its last, cut-off file section ("" if nothing complete is left)."""
    if CUT_MARK not in diff:
        return diff
    sections = re.split(r"(?m)^(?=diff --git )", diff)
    complete = [s for s in sections[:-1] if s.startswith("diff --git ")]
    return "".join(complete)


def keep_evenly(rows: list[dict], limit: int) -> list[dict]:
    if len(rows) <= limit:
        return rows
    picks = sorted(set(np.linspace(0, len(rows) - 1, limit).round().astype(int)))
    return [rows[i] for i in picks]


def make_rounds(runs: Path, out: Path, max_probes: int) -> None:
    trajs = load_runs(runs)
    index, rounds = [], {}
    for task, traj in trajs.items():
        rows = []
        for row in distinct_diffs(traj):
            patch = salvage(row["diff"])
            if patch.strip():
                rows.append({**row, "patch": patch, "salvaged": CUT_MARK in row["diff"]})
        for r, row in enumerate(keep_evenly(rows, max_probes)):
            rounds.setdefault(r, {})[task] = {"instance_id": task, "model_name_or_path": f"probe-{r}",
                                              "model_patch": row["patch"]}
            index.append({"task": task, "round": r, "step": row["step"], "salvaged": row["salvaged"]})
    out.mkdir(parents=True, exist_ok=True)
    for r, preds in rounds.items():
        (out / f"round_{r:02d}.json").write_text(json.dumps(preds))
    pd.DataFrame(index).to_csv(out / "index.csv", index=False)
    idx = pd.DataFrame(index)
    n = idx.groupby("task").size() if index else pd.Series(dtype=int)
    print(f"{len(trajs)} runs, {len(index)} probes in {len(rounds)} rounds "
          f"(per run: median {n.median():.0f}, max {n.max() if len(n) else 0}); "
          f"{int(idx['salvaged'].sum()) if index else 0} salvaged from cut diffs")


def grade(rounds: Path, eval_dir: Path, python: str, workers: int) -> None:
    for path in sorted(rounds.glob("round_*.json")):
        run_id = f"probe_{path.stem.split('_')[1]}"
        if (eval_dir / f"{run_id}.json").exists():
            print(f"{run_id}: already graded")
            continue
        cmd = [python, "-I", str(ROOT / "tool_ab" / "evaluate.py"), "--preds", str(path), "--run-id", run_id,
               "--out", str(eval_dir), "-w", str(workers)]
        result = subprocess.run(cmd, check=False, capture_output=True, text=True)
        print((result.stdout.strip().splitlines() or [""])[-1], f"(exit {result.returncode})", flush=True)
        if result.returncode not in (0, 1):  # 1: some tasks could not be graded; they stay missing
            print(result.stderr[-2000:])


def table(runs: Path, rounds: Path, eval_dir: Path, report: Path, out: Path) -> None:
    """One row per run and step: the probe in force at that step and the run's final outcome."""
    trajs = load_runs(runs)
    index = pd.read_csv(rounds / "index.csv")
    graded = {}
    for path in sorted(eval_dir.glob("probe_*.json")):
        rep = json.loads(path.read_text())
        r = int(path.stem.split("_")[1])
        errors = set(rep.get("error_ids", []))
        for task in index.loc[index["round"] == r, "task"]:
            if task not in errors:
                graded[(task, r)] = task in set(rep.get("resolved_ids", []))
    final = json.loads(report.read_text())
    resolved, scored = set(final.get("resolved_ids", [])), set(final.get("error_ids", []))
    rows = []
    for task, traj in trajs.items():
        if task in scored:
            continue
        probes = index[index["task"] == task].sort_values("step")
        n_steps = max([int(r["step"]) for r in traj.get("info", {}).get("step_diffs", [])] or [0])
        for k in range(n_steps + 1):
            done = probes[probes["step"] <= k]
            status, step = np.nan, np.nan
            for _, p in done[::-1].iterrows():  # the latest graded probe at or before step k
                if (task, int(p["round"])) in graded:
                    status, step = float(graded[(task, int(p["round"]))]), int(p["step"])
                    break
            rows.append({"task": task, "k": k, "n_steps": n_steps, "probe": status, "probe_step": step,
                         "outcome": float(task in resolved)})
    df = pd.DataFrame(rows)
    df.to_pickle(out)
    print(f"{df['task'].nunique()} runs, {len(df)} step rows, {df['probe'].notna().mean():.0%} with a probe -> {out}")


def report(steps: Path) -> None:
    df = pd.read_pickle(steps)
    df["frac"] = df["k"] / df["n_steps"].clip(lower=1)
    print(f"{df['task'].nunique()} runs, final resolve rate {df.groupby('task')['outcome'].first().mean():.3f}")
    print("\nProbe against the final outcome, at a share of each run's steps:")
    print(f"{'share':>6} {'has probe':>10} {'probe = outcome':>16} {'(where probed)':>15}")
    out = []
    for frac in [0.1, 0.25, 0.5, 0.75, 0.9, 1.0]:
        at = df.loc[df.groupby("task")["frac"].apply(lambda f, frac=frac: (f - frac).abs().idxmin())]
        has = at["probe"].notna()
        agree = (at["probe"].fillna(0) == at["outcome"]).mean()
        agree_probed = (at.loc[has, "probe"] == at.loc[has, "outcome"]).mean() if has.any() else np.nan
        print(f"{frac:>6.0%} {has.mean():>10.0%} {agree:>16.0%} {agree_probed:>15.0%}")
        out.append({"measure": "probe = outcome, where probed", "share of run": frac, "value": agree_probed})
        out.append({"measure": "probe = outcome, no probe counted as fail", "share of run": frac, "value": agree})
        out.append({"measure": "runs with a probe", "share of run": frac, "value": has.mean()})
    # the step from which the probe never changes again and equals the outcome
    settle = []
    for task, g in df.groupby("task"):
        g = g.sort_values("k")
        ok = (g["probe"].fillna(0) == g["outcome"]).to_numpy()
        bad = np.where(~ok)[0]
        first = 0 if len(bad) == 0 else bad[-1] + 1
        settle.append({"task": task, "outcome": g["outcome"].iloc[0],
                       "settled_at": first / max(len(g) - 1, 1)})
    s = pd.DataFrame(settle)
    print("\nShare of the run after which the probe always equals the outcome (median, quartiles):")
    for name, g in [("passing runs", s[s["outcome"] == 1]), ("failing runs", s[s["outcome"] == 0])]:
        if len(g):
            q = g["settled_at"].quantile([0.25, 0.5, 0.75])
            print(f"  {name:13s} {len(g):3d} runs: {q[0.5]:.0%} ({q[0.25]:.0%}-{q[0.75]:.0%})")
            for quantile in (0.25, 0.5, 0.75):
                out.append({"measure": f"settled from, {name} (quantile {quantile})", "share of run": np.nan,
                            "value": q[quantile]})
    path = Path(__file__).resolve().parent / "results" / "probes.csv"
    pd.DataFrame(out).to_csv(path, index=False)
    print(f"wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["rounds", "grade", "table", "report"])
    parser.add_argument("--runs", type=Path, default=DATA / "runs" / "baseline")
    parser.add_argument("--rounds", type=Path, default=DATA / "rounds")
    parser.add_argument("--eval", type=Path, default=DATA / "eval")
    parser.add_argument("--report", type=Path, default=DATA / "eval" / "final.json",
                        help="evaluate.py's report on the runs' submitted patches")
    parser.add_argument("--steps", type=Path, default=DATA / "probe_steps.pkl")
    parser.add_argument("--max-probes", type=int, default=15)
    parser.add_argument("--python", default="python", help="the environment with modal and swebench")
    parser.add_argument("-w", "--workers", type=int, default=16)
    args = parser.parse_args()
    if args.command == "rounds":
        make_rounds(args.runs, args.rounds, args.max_probes)
    elif args.command == "grade":
        grade(args.rounds, args.eval, args.python, args.workers)
    elif args.command == "table":
        table(args.runs, args.rounds, args.eval, args.report, args.steps)
    else:
        report(args.steps)


if __name__ == "__main__":
    main()
