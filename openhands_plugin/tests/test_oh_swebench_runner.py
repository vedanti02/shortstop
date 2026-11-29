"""openhands_plugin/swebench/run_task.py's nudge: a reply without a tool call ends an SDK
conversation, so the runner answers it with a request to go on, as OpenHands' own SWE-bench
evaluation does, up to a limit and within the whole run's step budget."""

import importlib.util
from pathlib import Path

from openhands.sdk import Message, TextContent
from shortstop_openhands import agent as plugin
from test_oh_agent import call, script, start, think

REPO = Path(__file__).resolve().parents[2]


def load_run_task():
    spec = importlib.util.spec_from_file_location("run_task", REPO / "openhands_plugin" / "swebench" / "run_task.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def text(words: str) -> Message:
    """A reply without a tool call."""
    return Message(role="assistant", content=[TextContent(text=words)])


def test_a_text_reply_is_nudged_and_the_run_goes_on_to_the_finish_tool(tmp_path):
    run_task = load_run_task()
    replies = [think(1), text("I think the bug is in the validator."), think(2), call("finish", {"message": "done"})]
    conversation, llm = start(tmp_path, replies)
    assert run_task.run_with_nudges(conversation, max_iterations=20) == 1
    steps = plugin.run_steps(conversation)
    assert llm.call_count == 4 and len(steps) == 4
    assert run_task.FINISH_COMMAND in steps[-1]["action"]
    assert run_task.NUDGE in steps[1]["observation"]  # said back after the text reply, as any user message


def test_nudges_stop_at_the_limit(tmp_path):
    run_task = load_run_task()
    conversation, llm = start(tmp_path, [text(f"still thinking {i}") for i in range(10)])
    assert run_task.run_with_nudges(conversation, max_iterations=20, max_nudges=3) == 3
    assert llm.call_count == 4  # the first reply and one after each nudge


def test_the_step_budget_covers_the_whole_run(tmp_path):
    run_task = load_run_task()
    conversation, _ = start(tmp_path, [think(1), think(2), text("done?"), *[text("more") for _ in range(5)]],
                            max_iterations=4)
    run_task.run_with_nudges(conversation, max_iterations=4)
    assert len(plugin.run_steps(conversation)) == 4


def test_a_patch_with_bytes_that_are_not_utf8_is_captured(tmp_path):
    import subprocess

    run_task = load_run_task()
    repo = tmp_path / "repo"
    repo.mkdir()
    git = lambda *a: subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True)
    git("init", "-q")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "test")
    (repo / "a.py").write_text("x = 1\n")
    git("add", "a.py")
    git("commit", "-q", "-m", "start")
    (repo / "a.py").write_text("x = 2\n")
    (repo / "latin1.txt").write_bytes("caf\xe9 \x8f\n".encode("latin-1"))  # not UTF-8
    patch = run_task.capture_patch(str(repo))
    assert "-x = 1" in patch and "+x = 2" in patch and "latin1.txt" in patch


def test_a_run_that_ends_with_the_finish_tool_is_not_nudged(tmp_path):
    run_task = load_run_task()
    conversation, llm = start(tmp_path, script(2))
    assert run_task.run_with_nudges(conversation, max_iterations=20) == 0 and llm.call_count == 3
