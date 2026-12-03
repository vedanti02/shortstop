"""Midway restarts: let the agent finish a run again from a point partway through it.

    <env>/bin/python predictor/restarts.py plan --n-runs 30        # -> data/probes/restarts/plan.csv
    <env>/bin/python predictor/restarts.py run -w 12               # needs the Qwen server (tool_ab/.env)
    <env>/bin/python predictor/restarts.py grade -w 16             # tool_ab/evaluate.py per round
    python -I predictor/restarts.py report                      # the project environment is enough

<env> is the environment of tool_ab/README.md (mini-swe-agent 2.4.6, swe-rex, modal, swebench).
For a chosen run of tool_ab/run_arm.py (with save_diffs) and a point k at 25, 50 and 75% of its
steps, a fresh sandbox of the task gets the repository as the agent left it after step k (the
saved step diff), and the agent continues from its own messages up to step k, sampling anew
(temperature 0.7) with the steps left of its budget of 100. Each point is restarted twice. If the
restarts from a point end like the original run, the outcome was already decided there; if they
split, what is left is luck, which no prediction made at that point can remove. Changes outside
the repository (installed packages, files under /tmp) are not restored.

Restarts are graded like submissions (tool_ab/evaluate.py). Round <point>_r<rep> holds one restart
per run, since evaluate.py grades one patch per task per run id.

report compares the restarts with the original runs and with a fresh rerun of the same agent and
config (--fresh: Rishi's Nov 23 baseline arm), counts what they cost in tokens, and writes
data/probes/restarts/restart_outcomes.csv (one row per restart) and results/restarts.csv.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import functools
import importlib.util
import json
import subprocess
import sys
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TOOL_AB = ROOT / "tool_ab"
DATA = ROOT / "data" / "probes"
OUT = DATA / "restarts"
RESULTS = Path(__file__).resolve().parent / "results"
POINTS = (0.25, 0.5, 0.75)
CHUNK = 20_000


def load_traj(runs: Path, task: str) -> dict:
    return json.loads((runs / task / f"{task}.traj.json").read_text())


@functools.lru_cache(maxsize=1)
def _plugin_steps():
    """shortstop_plugin/steps.py on its own: the plug-in package imports mini-swe-agent, which
    counting tokens does not need."""
    spec = importlib.util.spec_from_file_location("plugin_steps", TOOL_AB / "shortstop_plugin" / "steps.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_tokens(messages: list[dict]) -> np.ndarray:
    """Tokens of each model call, counted as tool_ab/convert.py counts them."""
    return np.array([s["tokens_in"] + s["tokens_out"] for s in _plugin_steps().messages_to_steps(messages)],
                    dtype=float)


def step_count(traj: dict) -> int:
    return sum(m.get("role") == "assistant" for m in traj["messages"])


def prefix_messages(traj: dict, k: int) -> list[dict]:
    """System and task messages, then the first k steps with their observations."""
    out, seen = [], 0
    for m in traj["messages"]:
        if m.get("role") == "assistant":
            if seen == k:
                break
            seen += 1
        if m.get("role") == "exit":
            break
        out.append(m)
    return out


def diff_at(traj: dict, k: int) -> str:
    """The repository diff in force after step k (empty before the first change); a diff cut at the
    agent's size limit loses its cut-off last file, as in probes.py."""
    from probes import salvage

    diff = ""
    for row in traj.get("info", {}).get("step_diffs", []):
        if int(row["step"]) > k:
            break
        if not row.get("unchanged"):
            diff = row.get("diff") or ""
    return salvage(diff)


def plan(runs: Path, report: Path, n_runs: int, reps: int, seed: int) -> None:
    final = json.loads(report.read_text())
    resolved, errors = set(final.get("resolved_ids", [])), set(final.get("error_ids", []))
    rows = []
    for path in sorted(runs.glob("*/*.traj.json")):
        task = path.parent.name
        traj = json.loads(path.read_text())
        n = step_count(traj)
        if task in errors or n < 8 or not traj.get("info", {}).get("step_diffs"):
            continue
        rows.append({"task": task, "n_steps": n, "outcome": float(task in resolved)})
    runs_df = pd.DataFrame(rows)
    rng = np.random.default_rng(seed)
    half = n_runs // 2
    picked = []
    for outcome, want in [(1.0, half), (0.0, n_runs - half)]:  # balanced, so both kinds of run are seen
        pool = runs_df[runs_df["outcome"] == outcome]
        picked.append(pool.iloc[rng.permutation(len(pool))[:want]])
    chosen = pd.concat(picked)
    out = []
    for _, r in chosen.iterrows():
        for frac in POINTS:
            k = max(1, int(np.rint(frac * r["n_steps"])))
            for rep in range(1, reps + 1):
                out.append({"task": r["task"], "n_steps": r["n_steps"], "outcome": r["outcome"],
                            "point": int(frac * 100), "k": k, "rep": rep})
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out).to_csv(OUT / "plan.csv", index=False)
    print(f"{len(chosen)} runs ({int(chosen['outcome'].sum())} resolved), {len(out)} restarts -> {OUT / 'plan.csv'}")


def resume(agent, task: str, prefix: list[dict], n_calls: int) -> dict:
    """mini-swe-agent's DefaultAgent.run loop (2.4.6), starting from a saved message history."""
    from minisweagent.exceptions import FormatError, InterruptAgentFlow

    agent.extra_template_vars |= {"task": task}
    agent.messages = [dict(m) for m in prefix]
    agent.n_calls = n_calls
    while True:
        try:
            agent.step()
            agent.n_consecutive_format_errors = 0
        except FormatError as e:
            agent.n_consecutive_format_errors += 1
            if 0 < agent.config.max_consecutive_format_errors <= agent.n_consecutive_format_errors:
                agent.add_messages(*e.messages, {"role": "exit", "content": "RepeatedFormatError",
                                                 "extra": {"exit_status": "RepeatedFormatError", "submission": ""}})
            else:
                agent.add_messages(*e.messages)
        except InterruptAgentFlow as e:
            agent.add_messages(*e.messages)
        if agent.messages[-1].get("role") == "exit":
            break
    return agent.messages[-1].get("extra", {})


def restore(env, diff: str) -> None:
    """Write the saved diff into the sandbox and apply it in /testbed."""
    if not diff.strip():
        return
    encoded = base64.b64encode(diff.encode()).decode()
    env.execute({"command": "rm -f /tmp/ckpt.b64 /tmp/ckpt.patch"})
    for i in range(0, len(encoded), CHUNK):
        env.execute({"command": f"printf '%s' '{encoded[i:i + CHUNK]}' >> /tmp/ckpt.b64"})
    out = env.execute({"command": "cd /testbed && base64 -d /tmp/ckpt.b64 > /tmp/ckpt.patch && "
                                  "(git apply --whitespace=nowarn /tmp/ckpt.patch || patch -p1 --fuzz=5 < /tmp/ckpt.patch) "
                                  "&& rm -f /tmp/ckpt.b64 /tmp/ckpt.patch && git status --short | head -5"})
    if out.get("returncode") != 0:
        raise RuntimeError(f"could not restore the step diff: {out.get('output', '')[:400]}")


def run_one(row: dict, runs: Path, config: dict, instances: dict, lock: threading.Lock) -> dict:
    from minisweagent.models import get_model
    from minisweagent.run.benchmarks import swebench
    from shortstop_plugin.agent import StoppingAgent

    task, k, name = row["task"], int(row["k"]), f"p{row['point']}_r{row['rep']}"
    traj_path = OUT / "runs" / task / f"{name}.traj.json"
    if traj_path.exists():
        return json.loads(traj_path.read_text())["info"]
    traj = load_traj(runs, task)
    instance = instances[task]
    env, agent, info = None, None, {}
    try:
        env = swebench.get_sb_environment(config, instance)
        restore(env, diff_at(traj, k))
        model = get_model(config=config.get("model", {}))
        agent = StoppingAgent(model, env, instance_id=task, **config.get("agent", {}))
        result = resume(agent, instance["problem_statement"], prefix_messages(traj, k), k)
        info = {"exit_status": result.get("exit_status"), "submission": result.get("submission", "")}
    except Exception as e:  # noqa: BLE001 -- recorded and left out of the analysis
        info = {"exit_status": type(e).__name__, "submission": "", "traceback": traceback.format_exc()[-3000:]}
    finally:
        if env is not None and hasattr(env, "stop"):
            with contextlib.suppress(Exception):  # the sandbox's own lifetime still ends it
                env.stop()
    info |= {"task": task, "k": k, "point": int(row["point"]), "rep": int(row["rep"])}
    traj_path.parent.mkdir(parents=True, exist_ok=True)
    if agent is not None:
        agent.save(traj_path, {"info": info, "instance_id": task})
    else:
        traj_path.write_text(json.dumps({"info": info, "instance_id": task}))
    with lock:
        preds_path = OUT / "preds" / f"{name}.json"
        preds_path.parent.mkdir(parents=True, exist_ok=True)
        preds = json.loads(preds_path.read_text()) if preds_path.exists() else {}
        preds[task] = {"instance_id": task, "model_name_or_path": f"restart-{name}", "model_patch": info["submission"]}
        preds_path.write_text(json.dumps(preds, indent=1))
    return info


def run_all(runs: Path, workers: int) -> None:
    from dotenv import load_dotenv

    load_dotenv(TOOL_AB / ".env")
    sys.path.insert(0, str(TOOL_AB))
    from datasets import load_dataset
    from minisweagent.run.benchmarks.swebench import DATASET_MAPPING
    from run_arm import arm_config
    from shortstop_plugin import environment

    environment.register()
    config = arm_config("baseline")
    plan_df = pd.read_csv(OUT / "plan.csv")
    data = load_dataset(DATASET_MAPPING["verified"], split="test")
    instances = {d["instance_id"]: d for d in data if d["instance_id"] in set(plan_df["task"])}
    lock = threading.Lock()
    done = 0
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(run_one, r, runs, config, instances, lock): r for r in plan_df.to_dict("records")}
        for future in as_completed(futures):
            info = future.result()
            done += 1
            print(f"[{done}/{len(futures)}] {info['task']} p{info['point']} r{info['rep']}: {info['exit_status']}",
                  flush=True)


def grade(python: str, workers: int) -> None:
    for path in sorted((OUT / "preds").glob("*.json")):
        run_id = f"restart_{path.stem}"
        if (OUT / "eval" / f"{run_id}.json").exists():
            print(f"{run_id}: already graded")
            continue
        cmd = [python, "-I", str(TOOL_AB / "evaluate.py"), "--preds", str(path), "--run-id", run_id,
               "--out", str(OUT / "eval"), "-w", str(workers)]
        result = subprocess.run(cmd, check=False, capture_output=True, text=True)
        print((result.stdout.strip().splitlines() or [""])[-1], f"(exit {result.returncode})", flush=True)


def report(runs: Path, fresh: Path, steps: Path, seed: int) -> None:
    """How often restarts end like the original run, what they cost, and how much luck they re-draw.

    Cost: tokens of the restart's own calls over the original run's tokens. Luck: with the state at
    the restart point fixed, the original's continuation and the restarts are independent draws, so
    half their pairwise disagreement estimates the luck left there, E[q(1 - q)]; a fresh rerun gives
    the luck at the start. A second run of a task cuts the noise of its mean by half the luck it
    re-draws, so a restart from a point is worth (luck left) / (luck at the start) of a fresh rerun.
    """
    plan_df = pd.read_csv(OUT / "plan.csv")
    rows, original_tokens = [], {}
    for _, r in plan_df.iterrows():
        name = f"p{r['point']}_r{r['rep']}"
        rep_path = OUT / "eval" / f"restart_{name}.json"
        traj_path = OUT / "runs" / r["task"] / f"{name}.traj.json"
        if not rep_path.exists() or not traj_path.exists():
            continue
        rep = json.loads(rep_path.read_text())
        traj = json.loads(traj_path.read_text())
        info = traj["info"]
        if r["task"] in set(rep.get("error_ids", [])) or info["exit_status"] in (None, "RuntimeError") \
                or "traceback" in info:
            continue
        if r["task"] not in original_tokens:
            original_tokens[r["task"]] = run_tokens(load_traj(runs, r["task"])["messages"])
        k, tokens, o = int(r["k"]), run_tokens(traj["messages"]), original_tokens[r["task"]]
        rows.append({**r, "restart": float(r["task"] in set(rep.get("resolved_ids", []))),
                     "exit_status": info["exit_status"], "restart_tokens": tokens[k:].sum(),
                     "restart_steps": len(tokens) - k, "run_tokens": o.sum(), "prefix_tokens": o[:k].sum(),
                     "run_steps_left": len(o) - k})
    df = pd.DataFrame(rows)
    if steps.exists():  # what the hidden tests said at the restart point (probes.py table)
        df = df.merge(pd.read_pickle(steps)[["task", "k", "probe"]], on=["task", "k"], how="left")
    df.to_csv(OUT / "restart_outcomes.csv", index=False)
    print(f"{len(df)} graded restarts of {df['task'].nunique()} runs "
          f"({int(df.groupby('task')['outcome'].first().sum())} of them passed)")
    print("\nShare of restarts that end like the original run:")
    print(f"{'point':>6} {'all':>6} {'passing runs':>13} {'failing runs':>13} {'both restarts agree':>20}")
    for point, g in df.groupby("point"):
        same = g["restart"] == g["outcome"]
        agree = g.groupby("task")["restart"].agg(lambda s: s.nunique() == 1 and len(s) > 1).mean()
        print(f"{point:>5}% {same.mean():>6.0%} {same[g['outcome'] == 1].mean():>13.0%} "
              f"{same[g['outcome'] == 0].mean():>13.0%} {agree:>20.0%}")

    original = df.groupby("task")["outcome"].first()
    earlier = {}
    for line in fresh.open():
        s = json.loads(line)
        earlier.setdefault(s["task_id"].split("@")[0], float(s["outcome"]))
    both = [t for t in original.index if t in earlier]
    if not both:
        raise SystemExit(f"no restarted run's task is in {fresh}")
    start = {t: float(earlier[t] != original[t]) for t in both}  # 1 if the fresh rerun ended otherwise
    print(f"\nA fresh rerun ({fresh.name}, {len(both)} of the runs) ends like the original "
          f"{1 - np.mean(list(start.values())):.0%}")
    if "probe" in df:
        status = df["probe"].map({1.0: "tests pass", 0.0: "tests fail"}).fillna("no change yet")
        print("\nRestarts that pass, by what the hidden tests said at the restart point:")
        for (s, o), g in df.groupby([status, "outcome"]):
            print(f"  {s:14s} original {'passed' if o else 'failed'}: {g['restart'].mean():.0%} pass ({len(g)} restarts)")

    # per run and point: disagreeing pairs among {original, restarts}, and tokens
    cells = []
    for (task, point), g in df[df["task"].isin(both)].groupby(["task", "point"]):
        pairs = list(combinations([g["outcome"].iloc[0]] + list(g["restart"]), 2))
        cells.append({"task": task, "point": point, "disagree": sum(a != b for a, b in pairs), "pairs": len(pairs),
                      "restart_tokens": g["restart_tokens"].sum(), "run_tokens": g["run_tokens"].sum()})
    cells = pd.DataFrame(cells)

    def worth_per_cost(c: pd.DataFrame, tasks) -> float:
        luck_start = np.mean([start[t] for t in tasks]) / 2
        luck = c["disagree"].sum() / c["pairs"].sum() / 2
        return luck / luck_start / (c["restart_tokens"].sum() / c["run_tokens"].sum()) if luck_start else np.nan

    rng = np.random.default_rng(seed)
    luck_start = np.mean(list(start.values())) / 2
    table = []
    for point, g in df[df["task"].isin(both)].groupby("point"):
        c = cells[cells["point"] == point].set_index("task")
        luck = c["disagree"].sum() / c["pairs"].sum() / 2
        cost = g["restart_tokens"].sum() / g["run_tokens"].sum()
        boot = []
        for _ in range(2000):  # resample runs
            pick = rng.choice(both, size=len(both), replace=True)
            boot.append(worth_per_cost(c.reindex(pick).dropna(), pick))
        low, high = np.nanpercentile(boot, [5, 95])
        table.append({"point": point, "restarts": len(g), "same as original": (g["restart"] == g["outcome"]).mean(),
                      "share of run tokens before the point": g["prefix_tokens"].sum() / g["run_tokens"].sum(),
                      "restart cost (of a fresh run)": cost,
                      "restart steps / steps the run had left": g["restart_steps"].mean() / g["run_steps_left"].mean(),
                      "luck left": luck, "luck at the start": luck_start, "worth (of a fresh rerun)": luck / luck_start,
                      "worth per cost": luck / luck_start / cost, "worth per cost, 90% low": low,
                      "worth per cost, 90% high": high, "restart pass rate": g["restart"].mean(),
                      "original pass rate": g["outcome"].mean()})
    table = pd.DataFrame(table).set_index("point")
    print("\nCost and worth of a restart, against a fresh rerun of the task:")
    print(table.round(3).T.to_string())
    table.to_csv(RESULTS / "restarts.csv")
    print(f"wrote {OUT / 'restart_outcomes.csv'} and {RESULTS / 'restarts.csv'}")


def main() -> None:
    global OUT
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["plan", "run", "grade", "report"])
    parser.add_argument("--runs", type=Path, default=DATA / "runs" / "baseline")
    parser.add_argument("--report", type=Path, default=DATA / "eval" / "final.json")
    parser.add_argument("--n-runs", type=int, default=30)
    parser.add_argument("--reps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("-w", "--workers", type=int, default=12)
    parser.add_argument("--out", type=Path, default=OUT, help="where plan, runs, preds and eval go")
    parser.add_argument("--fresh", type=Path, default=ROOT / "data" / "tool_ab" / "qwen-baseline.jsonl",
                        help="report: a separate run of the same agent and config (tool_ab/convert.py output)")
    parser.add_argument("--steps", type=Path, default=DATA / "probe_steps.pkl",
                        help="report: probes.py's table, for the hidden tests' verdict at each restart point")
    args = parser.parse_args()
    OUT = args.out
    if args.command == "plan":
        plan(args.runs, args.report, args.n_runs, args.reps, args.seed)
    elif args.command == "run":
        run_all(args.runs, args.workers)
    elif args.command == "grade":
        grade(args.python, args.workers)
    else:
        report(args.runs, args.fresh, args.steps, args.seed)


if __name__ == "__main__":
    main()
