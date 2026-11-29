"""Check the plug-in with a real model and the learned predictor, on toy tasks.

    PYTHONPATH=predictor python openhands_plugin/examples/local_model_check.py \
        --model ollama_chat/llama3.2 --base-url http://localhost:11434 --work /tmp/shortstop-check

Not a benchmark: four one-file bug fixes, a small local model, and the real terminal and file
editor tools running on this machine (run it somewhere the agent may write, or under a sandbox).
It answers three questions the scripted tests cannot:

1. Does the hook work with a real model client? Every run is checked: one model call per
   step and none for a stopped step, token counts taken from the model's own usage, and a
   record that satisfies the estimator's rules.
2. Does the learned predictor (predictor/plugin_adapter.py) answer through the plug-in? Every
   prediction and continue probability in the record must equal the adapter's decision log.
3. Does the estimate behave? Each task is run to the end once (never stop) and graded, then
   run under several seeds with the learned stopping rule; the mean estimate over seeds is
   printed next to the full-run outcome.

Needs openhands-sdk and openhands-tools (the pinned versions), lightgbm, pandas, scipy, pyarrow,
and the models from `python predictor/export.py runtime`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")  # litellm: no price-list download
os.environ.setdefault("OPENHANDS_SUPPRESS_BANNER", "1")
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "openhands_plugin"))  # not needed once installed
sys.path.insert(0, str(REPO / "predictor"))

from openhands.sdk import LLM, Agent, Conversation, Tool
from openhands.tools.file_editor import FileEditorTool
from openhands.tools.terminal import TerminalTool
from shortstop_openhands import exit_status, run_steps, save_run, shortstop_record, with_shortstop
from shortstop_openhands.agent import _ledger

from shortstop import rr_estimate

# name: (file, buggy source, test source)
TASKS = {
    "toy__add-1": ("calc.py", "def add(a, b):\n    return a - b\n",
                   "from calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n"),
    "toy__last-2": ("seq.py", "def last(items):\n    return items[0]\n",
                    "from seq import last\n\ndef test_last():\n    assert last([1, 2, 3]) == 3\n"),
    "toy__even-3": ("num.py", "def is_even(n):\n    return n % 2 == 1\n",
                    "from num import is_even\n\ndef test_even():\n    assert is_even(4) and not is_even(3)\n"),
    "toy__upper-4": ("text.py", "def shout(s):\n    return s.lower() + '!'\n",
                     "from text import shout\n\ndef test_shout():\n    assert shout('hi') == 'HI!'\n"),
}
PROMPT = ("The file {file} in the current directory has a bug: the test in test_task.py fails. "
          "Look at both files, fix {file} with the file editor, run `python -m pytest -q` to check, "
          "then call the finish tool. Do not edit the test.")


def make_workspace(root: Path, task: str) -> Path:
    file, source, test = TASKS[task]
    root.mkdir(parents=True, exist_ok=True)
    (root / file).write_text(source)
    (root / "test_task.py").write_text(test)
    return root


def grade(workspace: Path) -> int:
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
                          cwd=workspace, capture_output=True, timeout=120, check=False)
    return int(done.returncode == 0)


def run_one(args, task: str, seed: int, label: str, wrapper: dict) -> dict:
    """One run of one task; returns its record, checks and (if it was not stopped) its grade."""
    workspace = make_workspace(args.work / label / f"seed{seed}" / task, task)
    llm = LLM(model=args.model, base_url=args.base_url, api_key=args.api_key, usage_id="agent",
              temperature=0.0, num_retries=2, timeout=600)
    agent = Agent(llm=llm, tools=[Tool(name=TerminalTool.name), Tool(name=FileEditorTool.name)])
    agent = with_shortstop(agent, instance_id=task, seed=seed, agent_name=f"openhands-{label}", **wrapper)
    conversation = Conversation(agent=agent, workspace=str(workspace), visualizer=None,
                                max_iteration_per_run=args.max_iterations)
    conversation.send_message(PROMPT.format(file=TASKS[task][0]))
    start, error = time.time(), None
    try:
        conversation.run()
    except Exception as e:  # noqa: BLE001 -- the run's ending is recorded, whatever it was
        error = repr(e)[:200]
    save_run(conversation, args.work / label / f"seed{seed}" / "runs")
    record, steps = shortstop_record(conversation), run_steps(conversation)
    calls = len(_ledger(conversation).token_usages)
    status = exit_status(conversation)
    problems = check_run(record, steps, calls, status)
    outcome = None if record["stopped_early"] else grade(workspace)
    conversation.close()
    return {"task": task, "seed": seed, "label": label, "status": status, "error": error,
            "record": record, "model_calls": calls, "outcome": outcome, "problems": problems,
            "tokens": sum(s["tokens_in"] + s["tokens_out"] for s in steps),
            "seconds": round(time.time() - start, 1)}


def check_run(record: dict, steps: list[dict], calls: int, status: str) -> list[str]:
    problems = []
    f, p, s = record["predictions"], record["continue_probs"], record["s"]
    if len(f) != len(p):
        problems.append(f"{len(f)} predictions but {len(p)} continue probabilities")
    if s != len(p) - int(record["stopped_early"]):
        problems.append(f"s = {s} breaks s = len(continue_probs) - stopped_early")
    if not all(0 <= x <= 1 for x in f) or not all(0 < x <= 1 for x in p):
        problems.append("a prediction or continue probability is out of range")
    if record["stopped_early"] != (status == "EarlyStopped"):
        problems.append(f"stopped_early = {record['stopped_early']} but the run ended as {status}")
    if record["stopped_early"] and calls != len(steps):
        problems.append(f"stopped after {len(steps)} steps but {calls} model calls were made")
    if calls < len(steps):
        problems.append(f"{len(steps)} steps from only {calls} model calls")
    if any(step["tokens_in"] <= 0 or step["tokens_out"] <= 0 for step in steps):
        problems.append("a step has no token count from the model's usage")
    return problems


def check_against_log(result: dict, log: Path) -> list[str]:
    """The record's predictions and probabilities must be the adapter's logged decisions."""
    events = [json.loads(line) for line in log.read_text().splitlines()]
    mine, attempt = [], None
    for e in events:  # the task's decisions after its last run_start so far
        if e.get("task_id") != result["task"]:
            continue
        if e["event"] == "run_start":
            mine, attempt = [], e["attempt"]
        elif e["event"] == "decision" and e["attempt"] == attempt:
            mine.append(e)
    record = result["record"]
    logged_f, logged_p = [e["f"] for e in mine], [e["p"] for e in mine]
    same = (len(mine) == len(record["predictions"])
            and all(abs(a - b) < 1e-9 for a, b in zip(logged_f, record["predictions"]))
            and all(abs(a - b) < 1e-9 for a, b in zip(logged_p, record["continue_probs"])))
    return [] if same else [f"record differs from the adapter's log ({len(mine)} logged decisions)"]


def estimate(result: dict) -> float:
    record = result["record"]
    s, f, p = record["s"], record["predictions"], record["continue_probs"]
    values = f[: s + 1] if record["stopped_early"] else [*f[:s], result["outcome"]]
    return rr_estimate(values, p, s)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="ollama_chat/llama3.2")
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument("--api-key", default="none")
    parser.add_argument("--work", type=Path, required=True, help="folder the agent may write in")
    parser.add_argument("--runtime", default="data/predictor/runtime/all")
    parser.add_argument("--seeds", type=int, default=8, help="early-stopped runs per task")
    parser.add_argument("--max-iterations", type=int, default=10)
    parser.add_argument("--tasks", type=int, default=len(TASKS), help="use only the first N toy tasks")
    parser.add_argument("--constant", type=float, default=0.8,
                        help="a third pass continues with this probability before every step, "
                             "so that some runs stop mid-run; 0 skips it")
    args = parser.parse_args()
    args.work = args.work.resolve()
    tasks = list(TASKS)[: args.tasks]
    results = []

    def show(r: dict) -> None:
        results.append(r)
        print(f"{r['label']:9} seed {r['seed']} {r['task']:13} {r['status']:22} steps {r['record']['steps_run']:2} "
              f"calls {r['model_calls']:2} tokens {r['tokens']:6} outcome {r['outcome']} {r['seconds']:6}s "
              f"{'OK' if not r['problems'] else r['problems']}", flush=True)

    for task in tasks:  # 1. full runs
        show(run_one(args, task, 0, "full", {}))

    log = args.work / "decisions.jsonl"  # 2. the learned predictor and stopping rule
    learned = {"predictor": "plugin_adapter.predictor",
               "predictor_kwargs": {"runtime": args.runtime, "tasks": tasks, "arm": "toy", "log": str(log)},
               "stop_policy": "plugin_adapter.policy", "stop_policy_kwargs": {}}
    for seed in range(args.seeds):
        for task in tasks:
            r = run_one(args, task, seed, "learned", learned)
            r["problems"] += check_against_log(r, log)
            show(r)

    if args.constant:  # 3. mid-run stops
        constant = {"stop_policy": "shortstop_openhands.policies.constant",
                    "stop_policy_kwargs": {"p": args.constant}}
        for seed in range(args.seeds):
            for task in tasks:
                show(run_one(args, task, seed, "constant", constant))

    (args.work / "results.json").write_text(json.dumps(results, indent=1))
    full = {r["task"]: r for r in results if r["label"] == "full"}
    print("\ntask           full-run outcome / tokens | per stopping rule: mean estimate, runs started, "
          "runs finished, mean tokens")
    for task in tasks:
        line = f"{task:14} {full[task]['outcome']} / {full[task]['tokens']:6}"
        for label in ("learned", "constant"):
            rs = [r for r in results if r["label"] == label and r["task"] == task]
            if rs:
                line += (f" | {label}: {sum(map(estimate, rs)) / len(rs):6.3f}, "
                         f"{sum(len(r['record']['continue_probs']) > int(r['record']['stopped_early']) for r in rs)}, "
                         f"{sum(not r['record']['stopped_early'] for r in rs)}, "
                         f"{sum(r['tokens'] for r in rs) / len(rs):7.0f}")
        print(line)
    bad = [r for r in results if r["problems"]]
    print(f"\n{len(results)} runs, {len(bad)} with problems")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
