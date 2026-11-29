"""with_shortstop(predictor_tokens="estimated"): the predictor sees characters / 4, as in the
OpenHands training data, while the saved steps keep the SDK's logged token counts."""

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest
from shortstop_openhands import agent as plugin
from shortstop_openhands.convert import convert_runs
from test_oh_agent import script, start

REPO = Path(__file__).resolve().parents[2]


def fake_adapter(monkeypatch, seen, name):
    """A predictor that records the token counts it is shown. Each test needs its own module
    name: the plug-in builds each (dotted path, kwargs) factory once per process."""
    def predictor(prefix, task_id=None):
        seen.append([(s.tokens_in, s.tokens_out) for s in prefix])
        return 0.5

    def policy(prefix, predictions, task_id=None):
        return 1.0

    module = types.ModuleType(name)
    module.predictor, module.policy = (lambda: predictor), (lambda: policy)
    monkeypatch.setitem(sys.modules, name, module)
    return {"predictor": f"{name}.predictor", "predictor_kwargs": {}, "stop_policy": f"{name}.policy"}


def test_the_predictor_sees_estimated_tokens_and_the_saved_steps_keep_logged_ones(tmp_path, monkeypatch):
    seen = []
    conversation, _ = start(tmp_path, script(2), predictor_tokens="estimated",
                            **fake_adapter(monkeypatch, seen, "oh_tokens_estimated"))
    conversation.run()
    logged = [(1000 * n, 10) for n in (1, 2, 3)]  # CountingLLM: call n logs 1000 n prompt tokens
    assert [(s["tokens_in"], s["tokens_out"]) for s in plugin.run_steps(conversation)] == logged
    estimated = [(s["tokens_in"], s["tokens_out"]) for s in conversation.agent._shortstop.tracker.steps(())]
    assert [len(prefix) for prefix in seen] == [0, 1, 2]
    assert seen[-1] == estimated[:2] and seen[-1] != logged[:2]
    assert estimated[1][0] > estimated[0][0] > 0  # the context grows: the task text, then each reply and result


def test_logged_tokens_are_the_default(tmp_path, monkeypatch):
    seen = []
    conversation, _ = start(tmp_path, script(2), **fake_adapter(monkeypatch, seen, "oh_tokens_logged"))
    conversation.run()
    assert seen[-1] == [(1000, 10), (2000, 10)]


def test_an_unknown_token_setting_is_refused(tmp_path):
    with pytest.raises(ValueError, match="predictor_tokens"):
        start(tmp_path, predictor_tokens="real")


def test_saved_runs_keep_both_token_counts_and_convert_reads_either(tmp_path, monkeypatch):
    """A replay through the OpenHands-trained models needs the counts their predictor saw live."""
    seen = []
    conversation, _ = start(tmp_path, script(2), predictor_tokens="estimated",
                            **fake_adapter(monkeypatch, seen, "oh_tokens_saved"))
    conversation.run()
    path = plugin.save_run(conversation, tmp_path / "runs")
    saved = json.loads(path.read_text())
    assert [s["tokens_in"] for s in saved["steps"]] == [1000, 2000, 3000]
    estimated = [s["tokens_in"] for s in saved["steps_estimated"]]
    assert estimated == [s["tokens_in"] for s in conversation.agent._shortstop.tracker.steps(())]
    assert seen[-1] == [(s["tokens_in"], s["tokens_out"]) for s in saved["steps_estimated"][:2]]
    for tokens, expected in [("logged", [1000, 2000, 3000]), ("estimated", estimated)]:
        records, _, errors = convert_runs(tmp_path / "runs", {"task-1"}, "openhands", None, tokens)
        assert [r["tokens_in"] for r in records] == expected and not errors
        assert [r["action"] for r in records] == [s["action"] for s in saved["steps"]]  # same steps
    del saved["steps_estimated"]  # a run saved by an earlier version of the plug-in
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="steps_estimated"):
        convert_runs(tmp_path / "runs", {"task-1"}, "openhands", None, "estimated")


def test_the_swebench_runner_defaults_to_the_verified_models():
    spec = importlib.util.spec_from_file_location("run_task", REPO / "openhands_plugin" / "swebench" / "run_task.py")
    run_task = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_task)
    base = ["--task", "t", "--problem-file", "p.txt", "--mode", "full", "--tasks-file", "tasks.txt", "--out", "out"]
    a = run_task.parse_args(base)
    assert (a.runtime, a.predictor_tokens) == ("data/predictor/runtime/all", "logged")
    b = run_task.parse_args([*base, "--runtime", "data/predictor/runtime/openhands", "--predictor-tokens", "estimated"])
    assert (b.runtime, b.predictor_tokens) == ("data/predictor/runtime/openhands", "estimated")
