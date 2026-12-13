"""Run one SWE-bench task with OpenHands and the shortstop plug-in, inside the task's sandbox.

Started by run_modal.py; not meant to be run by hand. The agent loop runs in this process (the
plug-in needs that), with the SDK's terminal and file editor tools working on /testbed.

    --mode full    never stop; the learned predictor is still asked before every step, so the
                   record holds its prediction at each step of a full run
    --mode stop    the learned stopping rule (predictor/plugin_adapter.py), standard design; with
                   --plan, the balanced design: the run's uniform and P_1 come from the batch's plan

Writes <out>/<task>.shortstop.json (save_run), <out>/<task>.patch (the repository diff, empty
for a stopped run) and <out>/<task>.decisions.jsonl (the adapter's log).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
os.environ.setdefault("OPENHANDS_SUPPRESS_BANNER", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "openhands_plugin"), str(ROOT / "predictor")]

from openhands.sdk import LLM, Agent, Conversation, Tool
from openhands.tools.file_editor import FileEditorTool
from openhands.tools.terminal import TerminalTool
from shortstop_openhands import exit_status, save_run, shortstop_record, with_shortstop
from shortstop_openhands.agent import run_steps

# A reply without a tool call ends an SDK conversation. OpenHands' own SWE-bench evaluation answers
# one with a message asking the agent to go on, and 91% of Nebius's OpenHands runs (the training
# data of predictor/runtime/openhands) end with the finish tool; without the nudge a live run can
# stop at a text reply, with an empty patch. Up to MAX_NUDGES, within the step budget.
NUDGE = ("Please continue working on the task on whatever approach you think is suitable. When the fix is "
         "in place, call the finish tool. IMPORTANT: you should never ask for human help.")
MAX_NUDGES = 3
FINISH_COMMAND = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"  # how the plug-in renders the finish tool


def capture_patch(repo: str) -> str:
    """The repository's changes as a patch. Bytes that are not UTF-8 (a file the agent wrote in
    another encoding, or a binary one) are replaced rather than ending the driver with a
    UnicodeDecodeError, which lost sphinx-doc__sphinx-7454's run (a 500 KB diff)."""
    out = subprocess.run(["bash", "-c", DIFF.format(repo=repo)], capture_output=True, check=False).stdout
    return out.decode("utf-8", errors="replace")


def run_with_nudges(conversation, max_iterations: int, max_nudges: int = MAX_NUDGES) -> int:
    """conversation.run(), then a nudge and another run each time the agent ended on a reply
    without a tool call (not stopped early, not at the finish tool, steps left). Returns the
    number of nudges sent. The step budget covers the whole run, nudges included."""
    conversation.run()
    nudges = 0
    while nudges < max_nudges and exit_status(conversation) == "Finished":
        steps = run_steps(conversation)
        if not steps or FINISH_COMMAND in steps[-1]["action"] or len(steps) >= max_iterations:
            break
        conversation.max_iteration_per_run = max_iterations - len(steps)
        conversation.send_message(NUDGE)
        nudges += 1
        conversation.run()
    return nudges

PROMPT = """You are working in the git repository at {repo}. Fix the issue described below by
editing the repository's source files. Do not edit or add tests. Use the terminal to look
around and to run code, and the file editor to make changes. When the fix is in place, call
the finish tool.

<issue>
{problem}
</issue>"""
DIFF = ("cd {repo} && git add -A . >/dev/null 2>&1 && git diff --cached --no-color HEAD")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", required=True)
    parser.add_argument("--problem-file", type=Path, required=True)
    parser.add_argument("--mode", choices=["full", "stop"], required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tasks-file", required=True)
    parser.add_argument("--slice", default="")
    parser.add_argument("--calibrate-from", default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repo", default="/testbed")
    parser.add_argument("--model", default="hosted_vllm/qwen3-coder")
    parser.add_argument("--max-iterations", type=int, default=100)
    parser.add_argument("--agent-name", default="openhands-qwen")
    parser.add_argument("--runtime", default="data/predictor/runtime/all",
                        help="the predictor's models: data/predictor/runtime/openhands for the OpenHands-trained ones")
    parser.add_argument("--predictor-tokens", choices=["logged", "estimated"], default="logged",
                        help="token counts the predictor sees; 'estimated' (characters / 4) for the OpenHands-trained models")
    parser.add_argument("--plan", default=None,
                        help="the batch's balanced plan (plugin_adapter.make_plan): stop mode with the balanced design")
    return parser.parse_args(argv)


def stopping_settings(args: argparse.Namespace) -> tuple[dict, float | None]:
    """The adapter's settings for this run, and the planned uniform under the balanced design."""
    settings = {"runtime": args.runtime, "tasks_file": args.tasks_file, "slice": args.slice,
                "arm": args.mode, "log": str(args.out / f"{args.task}.decisions.jsonl")}
    if args.calibrate_from:
        settings["calibrate_from"] = args.calibrate_from
    if not args.plan:
        return settings, None
    if args.mode != "stop":
        raise SystemExit("--plan is for --mode stop")
    plan = json.loads(Path(args.plan).read_text())
    if args.task not in plan["tasks"]:
        raise SystemExit(f"{args.task} is not in the plan {args.plan}")
    return settings | {"design": "balanced", "plan": args.plan}, float(plan["tasks"][args.task]["u"])


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    settings, uniform = stopping_settings(args)
    stopping = {"predictor": "plugin_adapter.predictor", "predictor_kwargs": settings}
    if args.mode == "stop":
        stopping |= {"stop_policy": "plugin_adapter.policy", "stop_policy_kwargs": settings}

    # Retries that outlast a model-server restart (a few minutes): with 4 short retries, a vLLM
    # engine crash ended every run in flight with LLMServiceUnavailableError.
    llm = LLM(model=args.model, base_url=os.environ["HOSTED_VLLM_API_BASE"],
              api_key=os.environ["HOSTED_VLLM_API_KEY"], usage_id="agent", temperature=0.7,
              num_retries=10, retry_min_wait=10, retry_max_wait=60, timeout=900)
    for name in ("HOSTED_VLLM_API_BASE", "HOSTED_VLLM_API_KEY"):
        del os.environ[name]  # the agent's shell must not see the model server's key
    agent = Agent(llm=llm, tools=[Tool(name=TerminalTool.name), Tool(name=FileEditorTool.name)])
    agent = with_shortstop(agent, instance_id=args.task, seed=args.seed, agent_name=args.agent_name,
                           predictor_tokens=args.predictor_tokens, uniform=uniform, **stopping)
    conversation = Conversation(agent=agent, workspace=args.repo, visualizer=None,
                                max_iteration_per_run=args.max_iterations)
    conversation.send_message(PROMPT.format(repo=args.repo, problem=args.problem_file.read_text()))
    error, nudges = None, 0
    try:
        nudges = run_with_nudges(conversation, args.max_iterations)
    except Exception:  # noqa: BLE001 -- how the run ended is saved either way
        error = traceback.format_exc()[-2000:]
    save_run(conversation, args.out)
    record = shortstop_record(conversation)
    patch = "" if record["stopped_early"] else capture_patch(args.repo)
    (args.out / f"{args.task}.patch").write_text(patch)
    print("SHORTSTOP_RESULT " + json.dumps({
        "task": args.task, "exit_status": exit_status(conversation), "steps": record["steps_run"],
        "stopped_early": record["stopped_early"], "patch_chars": len(patch), "nudges": nudges,
        "error": error}), flush=True)
    os._exit(0)  # the SDK's terminal threads can keep the interpreter alive


if __name__ == "__main__":
    main()
