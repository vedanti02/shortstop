"""The learned predictor (predictor/plugin_adapter.py) through the OpenHands hook.

Needs the models from `python predictor/export.py runtime`, the gold patch table and lightgbm;
skipped without them. A scripted model makes real terminal and file-editor calls, so the steps
the predictor sees are rendered from real OpenHands events.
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
RUNTIME = REPO / "data" / "predictor" / "runtime" / "all"
if not (RUNTIME / "meta.json").exists():
    pytest.skip("no runtime models: run predictor/export.py runtime", allow_module_level=True)
sys.path.insert(0, str(REPO / "predictor"))

from openhands.sdk import Agent, Conversation, Tool
from openhands.tools.file_editor import FileEditorTool
from openhands.tools.terminal import TerminalTool
from runtime import Runtime
from shortstop_openhands import agent as plugin
from test_oh_agent import CountingLLM, call

from shortstop import rr_estimate

TASKS = ["django__django-11099", "astropy__astropy-12907", "sympy__sympy-20590", "not-a-verified-task"]
TASK = TASKS[0]


def seed_with_draw(low: float, high: float) -> int:
    """A seed whose draw for TASK lies in [low, high), as the plug-in draws it."""
    return next(s for s in range(10_000) if low <= random.Random(f"{s}:{TASK}").random() < high)


def replies(tmp_path) -> list:
    path = str(tmp_path / "validators.py")
    return [
        call("terminal", {"command": "ls && grep -rn UsernameValidator . | head"}, text="Find the validator."),
        call("file_editor", {"command": "create", "path": path, "file_text": "regex = r'^[\\w.@+-]+$'\n"}),
        call("file_editor", {"command": "str_replace", "path": path, "old_str": "$'", "new_str": "\\Z'"}),
        call("terminal", {"command": "python -m pytest -q tests/auth_tests 2>&1 | tail -3"}, text="Run the tests."),
        call("terminal", {"command": f"cat {path}"}),
        call("finish", {"message": "done"}),
    ]


def run(tmp_path, seed: int, log: Path):
    settings = {"runtime": str(RUNTIME), "tasks": TASKS, "arm": "openhands-test", "log": str(log)}
    llm = CountingLLM.from_messages(replies(tmp_path))
    base = Agent(llm=llm, tools=[Tool(name=TerminalTool.name), Tool(name=FileEditorTool.name)])
    agent = plugin.with_shortstop(base, instance_id=TASK, seed=seed, predictor="plugin_adapter.predictor",
                                  predictor_kwargs=settings, stop_policy="plugin_adapter.policy",
                                  stop_policy_kwargs=settings)  # several sessions here, so say which
    conversation = Conversation(agent=agent, workspace=str(tmp_path), visualizer=None)
    conversation.send_message("Fix the username validator.")
    conversation.run()
    return conversation, llm


def runtime_answers(steps: list[dict], u: float):
    """(plan, run, stopped): what runtime.py's standard design does with the same steps and draw."""
    plan = Runtime.load(RUNTIME).plan(TASKS, seed=0)
    plan.u[TASK] = u
    live = plan.start(TASK)
    live.u = u
    for step in steps:
        if not live.should_continue():
            break
        live.observe({"task_id": TASK, "agent": "openhands", "step": len(live.f), "outcome": -1, **step})
    stopped = live.done or not live.should_continue()
    return plan, live, stopped


def test_a_full_run_gets_the_runtimes_predictions_and_probabilities(tmp_path):
    seed = seed_with_draw(0.0, 0.04)  # below the floor on reach probabilities: never stopped
    log = tmp_path / "decisions.jsonl"
    conversation, llm = run(tmp_path, seed, log)
    record, steps = plugin.shortstop_record(conversation), plugin.run_steps(conversation)
    assert plugin.exit_status(conversation) == "Finished" and not record["stopped_early"]
    assert record["steps_run"] == 6 == record["s"] == llm.call_count

    # The learned model moved with the run: the predictions are not one repeated number.
    f = record["predictions"]
    assert len(f) == 6 and len({round(x, 6) for x in f}) > 1 and all(0 < x < 1 for x in f)

    # Every prediction and reach probability equals runtime.py's for the same steps and draw.
    u = random.Random(f"{seed}:{TASK}").random()
    _, live, _ = runtime_answers(steps, u)
    assert len(live.f) == 7  # the runtime also predicts after the last step; finish() replaces that one
    assert live.f[:6] == pytest.approx(f, abs=1e-9)
    reach, product = [], 1.0
    for p in record["continue_probs"]:
        product *= p
        reach.append(product)
    assert reach == pytest.approx(live.reach[:6], abs=1e-9)  # runtime_answers also asked about a step 7

    # The adapter logged the same decisions, and the estimate is the runtime's.
    decisions = [json.loads(line) for line in log.read_text().splitlines()]
    decisions = [e for e in decisions if e["event"] == "decision"]
    assert [e["f"] for e in decisions] == pytest.approx(f, abs=1e-12)
    assert [e["tokens_so_far"] for e in decisions] == [0, 1010, 3020, 6030, 10040, 15050]  # real usage reached it
    live.finish(1)
    assert rr_estimate([*f, 1], record["continue_probs"], record["s"]) == pytest.approx(live.estimate(), abs=1e-9)


def test_a_stopped_run_stops_where_the_runtime_would(tmp_path):
    full, _ = run(tmp_path / "full", seed_with_draw(0.0, 0.04), tmp_path / "full.jsonl")
    reach, product = [1.0], 1.0
    for p in plugin.shortstop_record(full)["continue_probs"]:
        product *= p
        reach.append(product)
    # The last step whose reach probability is lower than the one before (step 1 at the latest,
    # since P_1 < 1), and a draw that reaches step k - 1 but not step k.
    k = max(i for i in range(1, len(reach)) if reach[i] < reach[i - 1])
    seed = seed_with_draw(reach[k], reach[k - 1])
    conversation, llm = run(tmp_path / "stopped", seed, tmp_path / "stopped.jsonl")
    record = plugin.shortstop_record(conversation)
    assert plugin.exit_status(conversation) == "EarlyStopped" and record["stopped_early"]
    assert record["steps_run"] == k - 1 == record["s"] == llm.call_count  # no model call for the stopped step
    assert len(record["predictions"]) == k == len(record["continue_probs"])
    _, live, stopped = runtime_answers(plugin.run_steps(full), random.Random(f"{seed}:{TASK}").random())
    assert stopped and len(live.reach) == k - 1  # the runtime stops the same run at the same step
