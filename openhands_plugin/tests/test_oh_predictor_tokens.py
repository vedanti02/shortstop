"""with_shortstop(predictor_tokens="estimated"): the predictor sees characters / 4, as in the
OpenHands training data, while the saved steps keep the SDK's logged token counts."""

import sys
import types

import pytest
from shortstop_openhands import agent as plugin
from test_oh_agent import script, start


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
