"""End-to-end runs through the OpenHands SDK with a scripted model (no network, no API key)."""

import asyncio
import json
import math
import os
import random
import sys
import types

import pytest

pytest.importorskip("openhands.sdk", reason="openhands-sdk is not installed")
os.environ.setdefault("OPENHANDS_SUPPRESS_BANNER", "1")
from importlib.metadata import version

from shortstop_openhands import SUPPORTED_SDK

if version("openhands-sdk") != SUPPORTED_SDK and not os.environ.get("SHORTSTOP_ALLOW_UNTESTED_OPENHANDS"):
    pytest.skip(f"openhands-sdk {version('openhands-sdk')} is installed; the plug-in supports {SUPPORTED_SDK}",
                allow_module_level=True)

from openhands.sdk import Agent, Conversation
from openhands.sdk.conversation.exceptions import ConversationRunError
from openhands.sdk.conversation.state import ConversationExecutionStatus as Status
from openhands.sdk.llm import Message, MessageToolCall, TextContent
from openhands.sdk.llm.exceptions import (
    FunctionCallValidationError,
    LLMContextWindowExceedError,
)
from openhands.sdk.testing import TestLLM
from shortstop_openhands import PredictorError
from shortstop_openhands import agent as plugin
from shortstop_openhands.convert import convert_runs

from shortstop import rr_estimate

CONSTANT = "shortstop_openhands.policies.constant"


class CountingLLM(TestLLM):
    """A scripted model that logs token usage where the real LLM class does: in the session
    the conversation keeps for it. Call n uses 1000 n prompt tokens and 10 completion tokens;
    a scripted failure is logged too, as a provider would bill it."""

    def completion(self, messages, tools=None, call_context=None, **kwargs):
        n = self.call_count + 1
        metrics = self.session_for(call_context).metrics
        try:
            response = super().completion(messages, tools, call_context=call_context, **kwargs)
        except Exception:
            metrics.add_token_usage(1000 * n, 10, 0, 0, 0, f"failed-{n}")
            raise
        metrics.add_token_usage(1000 * n, 10, 0, 0, 0, response.id)
        return response


def call(name, args, text="", call_id=None):
    call_id = call_id or f"call-{random.random()}"
    tool_call = MessageToolCall(id=call_id, name=name, arguments=json.dumps(args), origin="completion")
    return Message(role="assistant", content=[TextContent(text=text)], tool_calls=[tool_call])


def think(i):
    return call("think", {"thought": f"thought {i}"}, text=f"step {i}")


def script(n_work_steps=3):
    return [*(think(i) for i in range(1, n_work_steps + 1)), call("finish", {"message": "done"})]


def start(tmp_path, replies=None, llm=None, max_iterations=20, instance_id="task-1", **shortstop):
    llm = llm or CountingLLM.from_messages(script() if replies is None else replies)
    base = Agent(llm=llm, tools=[], include_default_tools=["FinishTool", "ThinkTool"])
    agent = plugin.with_shortstop(base, instance_id=instance_id, **shortstop)  # the one-line change
    conversation = Conversation(agent=agent, workspace=str(tmp_path), visualizer=None,
                                max_iteration_per_run=max_iterations)
    conversation.send_message("do it")
    return conversation, llm


def controller_of(conversation):
    return conversation.agent._shortstop.controller


def test_never_stop_runs_to_the_finish_and_records_the_policy(tmp_path):
    conversation, llm = start(tmp_path)
    conversation.run()
    assert conversation.state.execution_status == Status.FINISHED
    assert plugin.exit_status(conversation) == "Finished"
    record = plugin.shortstop_record(conversation)
    assert record["steps_run"] == 4 and record["s"] == 4 and llm.call_count == 4
    assert record["stopped_early"] is False
    assert record["continue_probs"] == [1.0] * 4 and record["predictions"] == [0.5] * 4
    assert record["stop_policy"] == "shortstop_openhands.policies.never_stop"
    assert record["agent_name"] == "openhands" and record["seed"] is None


def test_steps_are_model_calls_with_their_results_and_logged_tokens(tmp_path):
    conversation, _ = start(tmp_path)
    conversation.run()
    steps = plugin.run_steps(conversation)
    assert [(s["tokens_in"], s["tokens_out"]) for s in steps] == [(1000 * n, 10) for n in (1, 2, 3, 4)]
    assert steps[0]["action"] == "step 1" and "thought has been logged" in steps[0]["observation"]
    assert steps[3]["action"] == "\n```bash\necho COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n```"
    assert steps[3]["observation"] == "done"


@pytest.mark.parametrize("p", [0.5, 0.8])
def test_constant_policy_stops_where_the_seeded_uniform_says_without_calling_the_model(tmp_path, p):
    n_steps, stops = 4, set()
    for seed in range(25):
        u = random.Random(f"{seed}:task-1").random()  # the mini-swe-agent plug-in's draw
        expected = next((k - 1 for k in range(1, n_steps + 1) if not u < math.prod([p] * k)), n_steps)
        conversation, llm = start(tmp_path / str(seed), seed=seed, stop_policy=CONSTANT,
                                  stop_policy_kwargs={"p": p})
        conversation.run()
        record = plugin.shortstop_record(conversation)
        assert record["steps_run"] == expected == record["s"]
        assert llm.call_count == expected  # no model call for the stopped step
        assert len(record["predictions"]) == len(record["continue_probs"])
        assert record["s"] == len(record["continue_probs"]) - record["stopped_early"]
        if expected < n_steps:
            assert record["stopped_early"] is True
            assert plugin.exit_status(conversation) == "EarlyStopped"
            assert conversation.state.execution_status == Status.PAUSED  # not FINISHED, not ERROR
            assert llm.remaining_responses == n_steps - expected
        else:
            assert plugin.exit_status(conversation) == "Finished"
        stops.add(expected)
    assert len(stops) > 1


def test_stopping_before_step_one_makes_no_model_call(tmp_path):
    conversation, llm = start(tmp_path, seed=0, stop_policy=CONSTANT, stop_policy_kwargs={"p": 1e-9})
    conversation.run()
    record = plugin.shortstop_record(conversation)
    assert llm.call_count == 0 and record["steps_run"] == 0 and record["s"] == 0
    assert record["stopped_early"] is True and len(record["continue_probs"]) == 1


def test_a_stopped_run_stays_stopped_if_run_again(tmp_path):
    conversation, llm = start(tmp_path, seed=0, stop_policy=CONSTANT, stop_policy_kwargs={"p": 0.5})
    controller_of(conversation)._u = 0.2  # steps 1-2 run, step 3 is stopped
    conversation.run()
    before = plugin.shortstop_record(conversation)
    conversation.run()
    conversation.run()
    assert llm.call_count == 2 and plugin.shortstop_record(conversation) == before
    assert before["continue_probs"] == [0.5, 0.5, 0.5] and before["s"] == 2
    assert conversation.state.execution_status == Status.PAUSED


def test_same_seed_and_task_give_the_same_record(tmp_path):
    records = []
    for name in ("a", "b"):
        conversation, _ = start(tmp_path / name, seed=7, stop_policy=CONSTANT, stop_policy_kwargs={"p": 0.5})
        conversation.run()
        records.append(plugin.shortstop_record(conversation))
    assert records[0] == records[1]


def test_the_async_run_loop_goes_through_the_same_hook(tmp_path):
    conversation, llm = start(tmp_path, seed=0, stop_policy=CONSTANT, stop_policy_kwargs={"p": 0.5})
    controller_of(conversation)._u = 0.2
    asyncio.run(conversation.arun())
    record = plugin.shortstop_record(conversation)
    assert llm.call_count == 2 and record["steps_run"] == 2 and record["stopped_early"] is True
    assert plugin.exit_status(conversation) == "EarlyStopped"


def test_one_draw_per_step_when_a_reply_does_not_become_a_step(tmp_path):
    calls = []

    def policy(prefix, predictions):
        calls.append(len(predictions))
        return 1.0

    replies = [FunctionCallValidationError("bad arguments"), think(1), call("finish", {"message": "done"})]
    conversation, llm = start(tmp_path, replies)
    controller_of(conversation)._policy = policy
    conversation.run()
    record = plugin.shortstop_record(conversation)
    assert llm.call_count == 3 and record["steps_run"] == 2
    assert calls == [1, 2]  # step 1 took two model calls but was drawn once
    steps = plugin.run_steps(conversation)
    assert steps[0]["tokens_in"] == 1000 + 2000  # the failed call's tokens go to the step after it
    assert steps[1]["tokens_in"] == 3000


def test_a_run_that_ends_during_a_step_has_one_more_draw_than_steps(tmp_path):
    replies = [think(1), think(2), LLMContextWindowExceedError("too long")]
    conversation, _ = start(tmp_path, replies)
    with pytest.raises(ConversationRunError):
        conversation.run()
    assert plugin.exit_status(conversation) == "LLMContextWindowExceedError"
    record = plugin.shortstop_record(conversation)
    assert record["steps_run"] == 2 and record["stopped_early"] is False
    assert record["s"] == 3 and len(record["continue_probs"]) == 3  # the attempted step reveals Y
    rr_estimate(record["predictions"][: record["s"]] + [0], record["continue_probs"], record["s"])
    assert plugin.run_steps(conversation)[1]["tokens_in"] == 2000 + 3000  # the failed call is not lost


def test_no_draw_for_a_step_the_iteration_limit_rules_out(tmp_path):
    conversation, llm = start(tmp_path, [think(i) for i in range(10)], max_iterations=3, seed=0,
                              stop_policy=CONSTANT, stop_policy_kwargs={"p": 1e-9})
    controller_of(conversation)._u = 0.0  # always continue whenever a draw happens
    conversation.run()
    assert plugin.exit_status(conversation) == "MaxIterationsReached"
    record = plugin.shortstop_record(conversation)
    assert record["stopped_early"] is False and record["steps_run"] == 3 and llm.call_count == 3
    assert len(record["continue_probs"]) == len(record["predictions"]) == 3 and record["s"] == 3


@pytest.mark.parametrize("value", [0.0, 2.0])
def test_an_invalid_continue_probability_ends_the_run_before_any_model_call(tmp_path, value):
    conversation, llm = start(tmp_path)
    controller_of(conversation)._policy = lambda prefix, predictions: value
    with pytest.raises(ConversationRunError) as error:
        conversation.run()
    assert isinstance(error.value.__cause__, PredictorError)
    assert llm.call_count == 0
    assert plugin.exit_status(conversation) == "PredictorError"  # convert.py leaves such runs out
    record = plugin.shortstop_record(conversation)
    assert len(record["predictions"]) == len(record["continue_probs"]) == 0


def test_a_predictor_that_raises_is_called_once_and_surfaces_as_a_predictor_error(tmp_path):
    calls = []

    def broken(prefix):
        calls.append(len(prefix))
        raise KeyError("missing feature")

    conversation, llm = start(tmp_path)
    controller_of(conversation)._predictor = broken
    with pytest.raises(ConversationRunError, match="missing feature") as error:
        conversation.run()
    assert isinstance(error.value.__cause__, PredictorError)
    assert calls == [0] and llm.call_count == 0


def test_predictor_and_policy_loaded_by_dotted_path_get_the_task_id_and_the_live_steps(tmp_path, monkeypatch):
    seen = []

    def predictor(prefix, task_id=None):
        seen.append(("predictor", task_id, [(s.step, s.tokens_in, s.action) for s in prefix]))
        return 0.5

    def policy(prefix, predictions, task_id=None):
        seen.append(("policy", task_id, len(predictions)))
        return 1.0

    module = types.ModuleType("oh_fake_adapter")
    module.predictor, module.policy = (lambda: predictor), (lambda: policy)
    monkeypatch.setitem(sys.modules, "oh_fake_adapter", module)
    conversation, _ = start(tmp_path, script(1), instance_id="django__django-11099",
                            predictor="oh_fake_adapter.predictor", predictor_kwargs={},
                            stop_policy="oh_fake_adapter.policy")
    conversation.run()
    assert seen == [
        ("predictor", "django__django-11099", []), ("policy", "django__django-11099", 1),
        ("predictor", "django__django-11099", [(1, 1000, "step 1")]), ("policy", "django__django-11099", 2),
    ]
    record = plugin.shortstop_record(conversation)
    assert record["predictor"] == "oh_fake_adapter.predictor" and record["predictor_kwargs"] == {}


def test_pending_tool_calls_are_run_without_another_draw(tmp_path):
    pytest.importorskip("openhands.tools", reason="openhands-tools is not installed")
    from openhands.sdk import Tool
    from openhands.sdk.security.confirmation_policy import AlwaysConfirm
    from openhands.tools.terminal import TerminalTool

    prefixes = []
    llm = CountingLLM.from_messages([call("terminal", {"command": "echo hello"}), call("finish", {"message": "ok"})])
    agent = plugin.with_shortstop(Agent(llm=llm, tools=[Tool(name=TerminalTool.name)]), instance_id="task-1")
    conversation = Conversation(agent=agent, workspace=str(tmp_path), visualizer=None)
    controller_of(conversation)._predictor = lambda prefix: prefixes.append([s.observation for s in prefix]) or 0.5
    conversation.set_confirmation_policy(AlwaysConfirm())
    conversation.send_message("do it")
    conversation.run()  # step 1's model call; its tool call waits for confirmation
    assert conversation.state.execution_status == Status.WAITING_FOR_CONFIRMATION
    assert llm.call_count == 1 and len(controller_of(conversation).continue_probs) == 1
    conversation.run()  # runs the waiting tool call (no model call, no draw), then step 2
    record = plugin.shortstop_record(conversation)
    assert llm.call_count == 2 and len(record["continue_probs"]) == 2 and record["steps_run"] == 2
    assert len(prefixes) == 2 and "hello" in prefixes[1][0]  # step 2 was decided after step 1's result


def test_the_token_ledger_read_is_per_conversation_when_the_model_object_is_shared(tmp_path):
    """The SDK keeps one ledger per conversation for objects of its LLM class (not for the
    scripted test class), which is what keeps other tasks' tokens out of a run's steps."""
    from openhands.sdk import LLM
    from pydantic import SecretStr

    llm = LLM(model="openai/gpt-4o-mini", api_key=SecretStr("not-a-key"), usage_id="agent")  # never called
    ledgers = []
    for name in ("a", "b"):
        agent = plugin.with_shortstop(Agent(llm=llm, tools=[]), instance_id=name)
        conversation = Conversation(agent=agent, workspace=str(tmp_path), visualizer=None)
        conversation.send_message("do it")
        ledgers.append(plugin._ledger(conversation))
        ledgers[-1].add_token_usage(1000, 10, 0, 0, 0, f"response-{name}")
    assert ledgers[0] is not ledgers[1]
    assert [u.response_id for u in ledgers[0].token_usages] == ["response-a"]
    assert [u.response_id for u in ledgers[1].token_usages] == ["response-b"]


def test_the_model_is_sent_the_same_prompt_and_tools_as_the_plain_agent(tmp_path):
    seen = {}

    class RecordingLLM(TestLLM):
        def completion(self, messages, tools=None, **kwargs):
            seen[self.usage_id] = ([m.model_dump() for m in messages], [t.name for t in tools or []])
            return super().completion(messages, tools, **kwargs)

    for usage_id, wrap in (("plain", False), ("wrapped", True)):
        llm = RecordingLLM.from_messages([call("finish", {"message": "done"}, call_id="c1")], usage_id=usage_id)
        agent = Agent(llm=llm, tools=[], include_default_tools=["FinishTool", "ThinkTool"])
        agent = plugin.with_shortstop(agent, instance_id="task-1") if wrap else agent
        conversation = Conversation(agent=agent, workspace=str(tmp_path), visualizer=None)
        conversation.send_message("do it")
        conversation.run()
    assert seen["wrapped"] == seen["plain"]
    assert "You are OpenHands agent" in json.dumps(seen["wrapped"][0])


def test_with_shortstop_keeps_the_agents_settings_and_refuses_other_objects(tmp_path):
    llm = CountingLLM.from_messages(script())
    base = Agent(llm=llm, tools=[], include_default_tools=["FinishTool"], system_prompt="Be brief.")
    agent = plugin.with_shortstop(base, instance_id="task-1")
    assert isinstance(agent, Agent) and agent.llm is llm
    assert agent.system_prompt == "Be brief." and agent.include_default_tools == ["FinishTool"]
    with pytest.raises(TypeError):
        plugin.with_shortstop(object(), instance_id="task-1")
    with pytest.raises(TypeError):
        plugin.shortstop_record(Conversation(agent=base, workspace=str(tmp_path), visualizer=None))


def test_a_stopping_agent_without_a_controller_refuses_to_run(tmp_path):
    llm = CountingLLM.from_messages(script())
    agent = plugin.StoppingAgent(llm=llm, tools=[])
    conversation = Conversation(agent=agent, workspace=str(tmp_path), visualizer=None)
    conversation.send_message("do it")
    with pytest.raises(ConversationRunError, match="with_shortstop"):
        conversation.run()
    assert llm.call_count == 0


def test_saved_runs_convert_to_the_shared_files(tmp_path):
    runs = tmp_path / "runs"
    full, _ = start(tmp_path / "full", instance_id="full")
    full.run()
    stopped, _ = start(tmp_path / "stopped", instance_id="stopped", seed=0, stop_policy=CONSTANT,
                       stop_policy_kwargs={"p": 0.5})
    controller_of(stopped)._u = 0.2
    stopped.run()
    crashed, _ = start(tmp_path / "crashed", [think(1), RuntimeError("connection reset")], instance_id="crashed")
    with pytest.raises(ConversationRunError):
        crashed.run()
    paths = [plugin.save_run(c, runs) for c in (full, stopped, crashed)]
    assert [p.name for p in paths] == ["full.shortstop.json", "stopped.shortstop.json", "crashed.shortstop.json"]
    saved = json.loads(paths[1].read_text())
    assert saved["exit_status"] == "EarlyStopped" and saved["shortstop"]["s"] == 2 and len(saved["steps"]) == 2

    records, stops, errors = convert_runs(runs, resolved={"full"}, agent="openhands-test", scored={"full"})
    assert errors == {"crashed": "RuntimeError"}
    assert {(r["task_id"], r["outcome"]) for r in records} == {("full", 1), ("stopped", -1)}
    assert stops["full"]["exit_status"] == "Finished" and stops["stopped"]["stopped_early"] is True
    for task, y in (("full", 1), ("stopped", None)):
        rec = stops[task]
        f = rec["predictions"][: rec["s"] + 1] if rec["stopped_early"] else rec["predictions"][: rec["s"]] + [y]
        rr_estimate(f, rec["continue_probs"], rec["s"])


def test_real_terminal_and_editor_steps_read_like_the_training_data(tmp_path):
    pytest.importorskip("openhands.tools", reason="openhands-tools is not installed")
    from openhands.sdk import Tool
    from openhands.tools.file_editor import FileEditorTool
    from openhands.tools.terminal import TerminalTool

    path = str(tmp_path / "a.py")
    replies = [
        call("terminal", {"command": "echo hi && false"}, text="Try it."),
        call("file_editor", {"command": "create", "path": path, "file_text": "x = 1\n"}),
        call("file_editor", {"command": "str_replace", "path": path, "old_str": "x = 1", "new_str": "x = 2"}),
        call("file_editor", {"command": "view", "path": path}),
        call("no_such_tool", {"a": 1}),
        call("finish", {"message": "done"}),
    ]
    llm = CountingLLM.from_messages(replies)
    base = Agent(llm=llm, tools=[Tool(name=TerminalTool.name), Tool(name=FileEditorTool.name)])
    conversation = Conversation(agent=plugin.with_shortstop(base, instance_id="task-1"),
                                workspace=str(tmp_path), visualizer=None)
    conversation.send_message("do it")
    conversation.run()
    steps = plugin.run_steps(conversation)
    assert len(steps) == 6 == plugin.shortstop_record(conversation)["s"]
    assert steps[0]["action"] == "Try it.\n```bash\necho hi && false\n```"
    assert steps[0]["observation"].startswith("<returncode>1</returncode>\nhi")
    assert steps[1]["action"] == f"\n```bash\ncat > {path} <<'EOF'\nx = 1\n\nEOF\n```"
    assert steps[2]["action"] == f"\n```bash\nstr_replace {path}\n```" and "x = 2" in steps[2]["observation"]
    assert steps[3]["action"] == f"\n```bash\ncat {path}\n```"
    assert steps[4]["action"] == "" and "not found" in steps[4]["observation"]  # a call to an unknown tool
    assert steps[5]["action"].endswith("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n```")
