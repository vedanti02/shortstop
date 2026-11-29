"""A complete run with a scripted model: no API key, no network, no sandbox.

    python openhands_plugin/examples/scripted_run.py

Each of three made-up tasks is run with a policy that continues with probability 0.9 before
every step. Replace TestLLM with openhands.sdk.LLM and add your tools and workspace for real use.
"""

import json
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")  # litellm: no price-list download
os.environ.setdefault("OPENHANDS_SUPPRESS_BANNER", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # not needed once installed

from openhands.sdk import Agent, Conversation
from openhands.sdk.llm import Message, MessageToolCall, TextContent
from openhands.sdk.testing import TestLLM
from shortstop_openhands import exit_status, save_run, with_shortstop
from shortstop_openhands.convert import convert_runs

from shortstop import rr_estimate


def reply(i: int, name: str, args: dict) -> Message:
    call = MessageToolCall(id=f"call-{i}", name=name, arguments=json.dumps(args), origin="completion")
    return Message(role="assistant", content=[TextContent(text=f"step {i}")], tool_calls=[call])


def scripted_model() -> TestLLM:
    work = [reply(i, "think", {"thought": "..."}) for i in range(1, 5)]
    return TestLLM.from_messages([*work, reply(5, "finish", {"message": "done"})])


def main() -> None:
    out = Path(tempfile.mkdtemp(prefix="shortstop-openhands-"))
    for task_id in ("task-a", "task-b", "task-c"):
        agent = Agent(llm=scripted_model(), tools=[], include_default_tools=["FinishTool", "ThinkTool"])
        agent = with_shortstop(agent, instance_id=task_id, seed=0,  # the one-line change
                               stop_policy="shortstop_openhands.policies.constant",
                               stop_policy_kwargs={"p": 0.9})
        conversation = Conversation(agent=agent, workspace=str(out), visualizer=None)
        conversation.send_message("Fix the bug.")
        conversation.run()
        print(f"{task_id}: {exit_status(conversation)}, saved {save_run(conversation, out / 'runs').name}")

    # Pretend the grader resolved task-a and task-c; stopped runs are never graded.
    _, stops, errors = convert_runs(out / "runs", resolved={"task-a", "task-c"}, agent="openhands-demo")
    for task_id, record in stops.items():
        s, f = record["s"], record["predictions"]
        outcome = int(task_id in {"task-a", "task-c"})
        values = f[: s + 1] if record["stopped_early"] else [*f[:s], outcome]
        print(f"{task_id}: ran {record['steps_run']} of 5 steps, estimate "
              f"{rr_estimate(values, record['continue_probs'], s):.3f}")
    print(f"left out: {errors}")


if __name__ == "__main__":
    main()
