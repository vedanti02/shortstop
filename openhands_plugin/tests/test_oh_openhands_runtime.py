"""The OpenHands-trained models (predictor/openhands_predictor.py) through the OpenHands hook, with
predictor_tokens="estimated": the predictor sees token counts of characters / 4, as in their
training data, and every prediction and reach probability equals runtime.py's on those steps.

Needs the models from `python predictor/export.py runtime ... --name openhands` (see "An
OpenHands-trained predictor" in predictor/README.md), the gold patch tables and lightgbm; skipped
without them. A scripted model makes real terminal and file-editor calls.
"""

import json
import random
import sys
from pathlib import Path

import pytest

pytest.importorskip("openhands.sdk", reason="openhands-sdk is not installed")
pytest.importorskip("openhands.tools", reason="openhands-tools is not installed")
pytest.importorskip("lightgbm", reason="lightgbm is not installed")

REPO = Path(__file__).resolve().parents[2]
RUNTIME = REPO / "data" / "predictor" / "runtime" / "openhands"
if not (RUNTIME / "meta.json").exists():
    pytest.skip("no OpenHands-trained models: see predictor/openhands_predictor.py", allow_module_level=True)
sys.path.insert(0, str(REPO / "predictor"))

from openhands.sdk import Agent, Conversation, Tool
from openhands.tools.file_editor import FileEditorTool
from openhands.tools.terminal import TerminalTool
from runtime import Runtime
from shortstop_openhands import agent as plugin
from test_oh_agent import CountingLLM, call

from shortstop import rr_estimate

TASKS = ["django__django-11099", "astropy__astropy-12907", "0b01001001__spectree-64", "not-a-known-task"]
TASK = TASKS[2]  # a SWE-rebench task, like the OpenHands training data


def seed_with_draw(low: float, high: float) -> int:
    return next(s for s in range(10_000) if low <= random.Random(f"{s}:{TASK}").random() < high)


def replies(tmp_path) -> list:
    path = str(tmp_path / "validators.py")
    return [
        call("terminal", {"command": "ls && grep -rn validate . | head"}, text="Find the validator."),
        call("file_editor", {"command": "create", "path": path, "file_text": "regex = r'^[\\w.@+-]+$'\n"}),
        call("file_editor", {"command": "str_replace", "path": path, "old_str": "$'", "new_str": "\\Z'"}),
        call("terminal", {"command": "python -m pytest -q tests 2>&1 | tail -3"}, text="Run the tests."),
        call("terminal", {"command": f"cat {path}"}),
        call("finish", {"message": "done"}),
    ]


def test_a_full_run_gets_the_openhands_runtimes_answers_on_estimated_tokens(tmp_path):
    seed = seed_with_draw(0.0, 0.04)  # below the 0.05 floor on reach probabilities: never stopped
    log = tmp_path / "decisions.jsonl"
    settings = {"runtime": str(RUNTIME), "tasks": TASKS, "arm": "openhands-trained-test", "log": str(log)}
    llm = CountingLLM.from_messages(replies(tmp_path))
    base = Agent(llm=llm, tools=[Tool(name=TerminalTool.name), Tool(name=FileEditorTool.name)])
    agent = plugin.with_shortstop(base, instance_id=TASK, seed=seed, predictor="plugin_adapter.predictor",
                                  predictor_kwargs=settings, stop_policy="plugin_adapter.policy",
                                  stop_policy_kwargs=settings, predictor_tokens="estimated")
    conversation = Conversation(agent=agent, workspace=str(tmp_path), visualizer=None)
    conversation.send_message("Fix the validator.")
    conversation.run()
    record = plugin.shortstop_record(conversation)
    assert plugin.exit_status(conversation) == "Finished" and record["steps_run"] == 6 == llm.call_count

    # The saved steps keep the SDK's counts; the predictor saw characters / 4.
    saved = plugin.run_steps(conversation)
    assert [s["tokens_in"] for s in saved] == [1000 * n for n in range(1, 7)]
    estimated = conversation.agent._shortstop.tracker.steps(())
    assert [s["tokens_in"] for s in estimated] != [s["tokens_in"] for s in saved]

    # Every prediction and reach probability equals runtime.py's on the estimated steps.
    plan = Runtime.load(RUNTIME).plan(TASKS, seed=0)
    u = random.Random(f"{seed}:{TASK}").random()
    plan.u[TASK] = u
    live = plan.start(TASK)
    live.u = u
    for step in estimated:
        assert live.should_continue()  # the draw is below every reach probability
        live.observe({"task_id": TASK, "agent": "openhands", "step": len(live.f), "outcome": -1, **step})
    f = record["predictions"]
    assert len(f) == 6 and all(0 < x < 1 for x in f)
    assert live.f[:6] == pytest.approx(f, abs=1e-9)
    reach, product = [], 1.0
    for p in record["continue_probs"]:
        product *= p
        reach.append(product)
    assert reach == pytest.approx(live.reach[:6], abs=1e-9)

    # The adapter's log has the same decisions and the estimated token counts.
    decisions = [e for e in map(json.loads, log.read_text().splitlines()) if e["event"] == "decision"]
    assert [e["f"] for e in decisions] == pytest.approx(f, abs=1e-12)
    cumulative = [sum(s["tokens_in"] + s["tokens_out"] for s in estimated[:k]) for k in range(6)]
    assert [e["tokens_so_far"] for e in decisions] == cumulative
    live.finish(1)
    assert rr_estimate([*f, 1], record["continue_probs"], record["s"]) == pytest.approx(live.estimate(), abs=1e-9)
