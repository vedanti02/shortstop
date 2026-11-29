"""Model calls and tool results to shared-format steps (no OpenHands needed)."""

import sys
from pathlib import Path

import pytest
from shortstop_openhands.steps import StepTracker, clip, shell_command, to_records, to_step_objects

TERMINAL_RESULT = ("{out}\n[The command completed with exit code {code}.]\n[Current working directory: /testbed]\n"
                   "[Python interpreter: /usr/bin/python]\n[Command finished with exit code {code}]")


def test_tool_calls_become_the_shell_command_with_the_same_effect():
    assert shell_command("terminal", {"command": "ls -la"}) == "ls -la"
    assert shell_command("execute_bash", {"command": "ls"}) == "ls"  # the name in the training data
    assert shell_command("file_editor", {"command": "view", "path": "/testbed/a.py"}) == "cat /testbed/a.py"
    assert shell_command("file_editor", {"command": "create", "path": "a.py", "file_text": "x = 1"}) == (
        "cat > a.py <<'EOF'\nx = 1\nEOF")
    assert shell_command("file_editor", {"command": "str_replace", "path": "a.py"}) == "str_replace a.py"
    assert shell_command("file_editor", {"command": "insert", "path": "a.py"}) == "str_replace a.py"
    assert shell_command("finish", {"message": "done"}) == "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
    assert shell_command("think", {"thought": "hm"}) == ""


def test_one_step_is_one_model_call_plus_what_came_back():
    tracker = StepTracker()
    tracker.message("system prompt")
    tracker.message("the task")  # before the first call: belongs to no step
    tracker.model_call("r1", "Let me look.", [("terminal", {"command": "ls"})])
    tracker.tool_result(TERMINAL_RESULT.format(out="a.py", code=0))
    tracker.model_call("r2", "", [("think", {"thought": "hm"})])
    tracker.tool_result("Your thought has been logged.")
    tracker.message("a nudge from the framework")
    tracker.model_call("r3", "All done.")
    steps = tracker.steps()
    assert len(steps) == len(tracker) == 3
    assert steps[0]["action"] == "Let me look.\n```bash\nls\n```"
    assert steps[0]["observation"].startswith("<returncode>0</returncode>\na.py\n")
    assert steps[1]["action"] == ""  # a tool without a shell equivalent adds no command
    assert steps[1]["observation"] == "Your thought has been logged.\na nudge from the framework"
    assert steps[2] == {"tokens_in": steps[2]["tokens_in"], "tokens_out": 2, "action": "All done.",
                        "observation": ""}
    assert set(steps[0]) == {"tokens_in", "tokens_out", "action", "observation"}


def test_several_tool_calls_in_one_reply_are_one_step():
    tracker = StepTracker()
    tracker.model_call("r1", "Two things.", [("terminal", {"command": "ls"})])
    tracker.model_call("r1", "", [("file_editor", {"command": "view", "path": "a.py"})])
    tracker.tool_result(TERMINAL_RESULT.format(out="a.py", code=0))
    tracker.tool_result("Here's the result of running `cat -n` on a.py:\n     1\tx = 1\n")
    (step,) = tracker.steps()
    assert step["action"] == "Two things.\n```bash\nls\ncat a.py\n```"
    assert "x = 1" in step["observation"] and step["observation"].count("<returncode>") == 1


def test_tokens_come_from_the_logged_usage_matched_by_response_id():
    tracker = StepTracker()
    tracker.model_call("r1", "a")
    tracker.model_call("r2", "b")
    steps = tracker.steps([("r1", 1000, 50), ("r2", 1200, 70)])
    assert [(s["tokens_in"], s["tokens_out"]) for s in steps] == [(1000, 50), (1200, 70)]


def test_tokens_of_a_call_that_was_not_a_step_go_to_the_next_step():
    tracker = StepTracker()
    tracker.model_call("r1", "a")
    tracker.message("malformed function call, try again")
    tracker.model_call("r3", "b")
    usages = [("r1", 1000, 50), ("failed", 1100, 20), ("r3", 1200, 70)]
    steps = tracker.steps(usages)
    assert [(s["tokens_in"], s["tokens_out"]) for s in steps] == [(1000, 50), (2300, 90)]
    # A run that ended on a failed call: its tokens go to the last step.
    steps = tracker.steps([*usages, ("failed-2", 1300, 5)])
    assert [(s["tokens_in"], s["tokens_out"]) for s in steps] == [(1000, 50), (3600, 95)]
    assert sum(s["tokens_in"] for s in steps) == sum(u[1] for u in usages) + 1300  # none lost


def test_tokens_are_estimated_as_characters_over_four_without_usage():
    tracker = StepTracker()
    tracker.message("x" * 400)
    tracker.model_call("r1", "y" * 40)
    tracker.tool_result("z" * 80)
    tracker.model_call("r2", "w" * 8)
    steps = tracker.steps()
    assert [(s["tokens_in"], s["tokens_out"]) for s in steps] == [(100, 10), (130, 2)]


def test_long_results_keep_their_first_and_last_3000_characters():
    text = "a" * 5000 + "b" * 5000
    assert clip("short") == "short"
    assert clip(text) == "a" * 3000 + "\n[...]\n" + "b" * 3000
    tracker = StepTracker()
    tracker.model_call("r1", "", [("terminal", {"command": "cat big"})])
    tracker.tool_result(text + "\n[Command finished with exit code 0]")
    assert len(tracker.steps()[0]["observation"]) < 6100


def test_records_and_step_objects_carry_the_identifying_fields():
    tracker = StepTracker()
    tracker.model_call("r1", "a")
    tracker.model_call("r2", "b")
    records = to_records(tracker.steps(), task_id="t", agent="openhands", outcome=1)
    assert [r["step"] for r in records] == [1, 2] and all(r["outcome"] == 1 for r in records)
    objects = to_step_objects(tracker.steps(), task_id="t", agent="openhands")
    assert objects[1].step == 2 and objects[1].outcome == -1 and objects[1].action == "b"


@pytest.fixture
def step_features():
    """predictor/step_features.py, the parsing the learned predictor's features are built on."""
    pytest.importorskip("numpy")
    pytest.importorskip("pandas")
    predictor_dir = Path(__file__).resolve().parents[2] / "predictor"
    if not (predictor_dir / "step_features.py").exists():
        pytest.skip("predictor/step_features.py is not in this checkout")
    sys.path.insert(0, str(predictor_dir))
    try:
        yield pytest.importorskip("step_features")
    finally:
        sys.path.remove(str(predictor_dir))


def test_step_features_reads_live_openhands_steps(step_features):
    gold = {"gold": ["django/db/models/query.py"], "tests": ["tests/queries/test_q.py"], "f2p": ["test_combine"],
            "gold_lines": 4, "gold_files_n": 1, "f2p_n": 1, "repo_code": 0}
    query = "/testbed/django/db/models/query.py"
    tracker = StepTracker()
    tracker.model_call("r1", "Look at the file.", [("file_editor", {"command": "view", "path": query})])
    tracker.tool_result(f"Here's the result of running `cat -n` on {query}:\n     1\timport x\n")
    tracker.model_call("r2", "", [("file_editor", {"command": "create", "path": "/testbed/reproduce_bug.py",
                                                   "file_text": "print(1)"})])
    tracker.tool_result("File created successfully at: /testbed/reproduce_bug.py")
    tracker.model_call("r3", "", [("terminal", {"command": "cd /testbed && python reproduce_bug.py"})])
    tracker.tool_result(TERMINAL_RESULT.format(out="Traceback (most recent call last):\nValueError", code=1))
    tracker.model_call("r4", "Fix it.", [("file_editor", {"command": "str_replace", "path": query,
                                                          "old_str": "a", "new_str": "b"})])
    tracker.tool_result(f"The file {query} has been edited.")
    tracker.model_call("r5", "", [("terminal", {"command": "python -m pytest tests/queries/test_q.py -k test_combine"})])
    tracker.tool_result(TERMINAL_RESULT.format(out="===== 3 passed in 0.5s =====", code=0))
    tracker.model_call("r6", "", [("terminal", {"command": "python -m pytest tests/queries"})])
    tracker.tool_result(TERMINAL_RESULT.format(out="===== 1 failed, 2 passed in 0.5s =====", code=1))
    tracker.model_call("r7", "", [("finish", {"message": "done"})])
    steps = tracker.steps([(f"r{i}", 1000 * i, 10 * i) for i in range(1, 8)])

    # The command is found in the fenced block, and the exit code in the returncode tag.
    assert step_features.command(steps[2]["action"]) == "cd /testbed && python reproduce_bug.py\n"
    assert step_features.RETURNCODE.search(steps[2]["observation"]).group(1) == "1"
    assert step_features.RETURNCODE.search(steps[0]["observation"]) is None  # the editor reports no exit code

    state = step_features.RunFeatures(gold)
    rows = []
    for step in steps:
        state.update(step)
        rows.append(state.row())
    assert rows[0]["gold_viewed_frac"] == 1 and rows[0]["edits"] == 0  # a view is not an edit
    assert rows[1]["edits"] == 1 and rows[1]["repro_created"] == 1
    assert rows[2]["repro_runs"] == 1 and rows[2]["nonzero_exits"] == 1 and rows[2]["last_nonzero_exit"] == 1
    assert rows[2]["errors"] == 1
    assert rows[3]["gold_edited_frac"] == 1 and rows[3]["edits"] == 2 and rows[3]["steps_since_edit"] == 0
    assert rows[4]["test_runs"] == 1 and rows[4]["last_test_status"] == 1 and rows[4]["n_passed_last"] == 3
    assert rows[4]["tests_passed"] == 1 and rows[4]["f2p_file_runs"] == 1 and rows[4]["f2p_name_mentions"] == 1
    assert rows[5]["last_test_status"] == -1 and rows[5]["n_failed_last"] == 1 and rows[5]["nonzero_exits"] == 2
    assert rows[6]["k"] == 7 and rows[6]["context_tokens"] == 7000
    assert rows[6]["tokens_so_far"] == sum(1010 * i for i in range(1, 8))
