"""The continue-or-stop hook for the OpenHands agent SDK (openhands-sdk).

    agent = with_shortstop(agent, instance_id=task_id, seed=0, stop_policy=..., predictor=...)
    conversation = Conversation(agent=agent, workspace=...)
    conversation.send_message(task)
    conversation.run()
    save_run(conversation, "runs/")

StoppingAgent overrides Agent.step and Agent.astep, the only places the SDK's run loops
(LocalConversation.run and .arun) let the agent call its model. Before handing over to the
SDK's step it asks the StopController; on "stop" it returns without calling the SDK's step,
so no model call is made, and sets the conversation to PAUSED, which ends the run loop
without running stop hooks. The run is then neither FINISHED nor ERROR, and `exit_status`
reports it as "EarlyStopped".

Only conversations that run in this process (LocalConversation) are supported.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from typing import Any

from . import SUPPORTED_SDK
from .controller import DEFAULT_PREDICTOR, DEFAULT_STOP_POLICY, StopController
from .status import EARLY_STOPPED
from .steps import StepTracker

_installed = version("openhands-sdk")
if _installed != SUPPORTED_SDK and not os.environ.get("SHORTSTOP_ALLOW_UNTESTED_OPENHANDS"):
    raise ImportError(
        f"shortstop_openhands was built and tested against openhands-sdk=={SUPPORTED_SDK}, but "
        f"{_installed} is installed. It overrides Agent.step and reads the conversation's events, "
        "which can change between releases; a model call that bypasses the hook would bias the "
        f"score. Install openhands-sdk=={SUPPORTED_SDK}, or set SHORTSTOP_ALLOW_UNTESTED_OPENHANDS=1 "
        "and run openhands_plugin/tests first."
    )

from openhands.sdk import Agent
from openhands.sdk.conversation.state import (
    ConversationExecutionStatus,
    ConversationState,
)
from openhands.sdk.event import (
    ActionEvent,
    MessageEvent,
    ObservationBaseEvent,
    SystemPromptEvent,
)
from openhands.sdk.event.conversation_error import ConversationErrorEvent
from openhands.sdk.llm import Message, TextContent
from pydantic import PrivateAttr


def _text(message: Message) -> str:
    return "\n".join(c.text for c in message.content if isinstance(c, TextContent) and c.text)


def _ledger(conversation):
    """The token metrics this conversation keeps for its agent's model, where the SDK's model
    calls record. llm.metrics would mix in other conversations that share the model object."""
    return conversation.agent.llm.session_for(conversation.get_llm_call_context()).metrics


@dataclass
class _Run:
    """What the hook keeps for one task's run."""

    controller: StopController
    tracker: StepTracker = field(default_factory=StepTracker)
    events_read: int = 0
    last_error: str | None = None
    predictor_tokens: str = "logged"  # what the predictor's steps carry: "logged" or "estimated"

    def read_events(self, state: ConversationState) -> None:
        """Feed the tracker the events added since the last call."""
        events = state.events
        for event in events[self.events_read:]:
            self._read(event)
        self.events_read = len(events)

    def _read(self, event: Any) -> None:
        if isinstance(event, ActionEvent):  # one per tool call; one reply can make several
            text = "\n".join(t.text for t in event.thought if t.text)
            try:
                args = json.loads(event.tool_call.arguments)
            except ValueError:
                args = None
            self.tracker.model_call(event.llm_response_id, text,
                                    [(event.tool_name, args if isinstance(args, dict) else {})])
        elif isinstance(event, MessageEvent):
            text = _text(event.llm_message)
            if event.source == "agent" and event.llm_response_id:  # a reply without tool calls
                self.tracker.model_call(event.llm_response_id, text)
            else:
                self.tracker.message(text)
        elif isinstance(event, ObservationBaseEvent):  # tool result, tool error, rejection
            self.tracker.tool_result(_text(event.to_llm_message()))
        elif isinstance(event, SystemPromptEvent):
            self.tracker.message(event.system_prompt.text)
        elif isinstance(event, ConversationErrorEvent):
            self.last_error = event.code


class StoppingAgent(Agent):
    """An OpenHands Agent that asks shortstop before every model call. Build with with_shortstop."""

    _shortstop: _Run | None = PrivateAttr(default=None)

    @property
    def prompt_dir(self) -> str:
        # The SDK looks for prompt templates next to the module that defines the agent's class.
        # Point it at Agent's, so the model is sent exactly the prompt the plain Agent sends.
        return os.path.join(os.path.dirname(sys.modules[Agent.__module__].__file__), "prompts")

    def _run_state(self) -> _Run:
        if self._shortstop is None:
            raise RuntimeError("StoppingAgent has no stop controller: build it with with_shortstop()")
        return self._shortstop

    def _steps(self, conversation, for_predictor: bool = False) -> list[dict]:
        run = self._run_state()
        run.read_events(conversation.state)
        if for_predictor and run.predictor_tokens == "estimated":
            # characters / 4, as the OpenHands training data counts tokens (the datasets log
            # none; predictor/convert_openhands.py); the saved steps keep the logged counts
            return run.tracker.steps(())
        usages = [(u.response_id, u.prompt_tokens, u.completion_tokens)
                  for u in _ledger(conversation).token_usages]
        return run.tracker.steps(usages)

    def _may_step(self, conversation) -> bool:
        """Decide before the SDK's step. False: the run was stopped and must make no model call."""
        controller = self._run_state().controller
        state = conversation.state
        with state:
            if not controller.stopped_early:
                # Tool calls of the last step still waiting to run (confirmation mode): the SDK's
                # step runs them and returns without a model call, so there is nothing to decide.
                if ConversationState.get_unmatched_actions(state.active_branch()):
                    return True
                if controller.decide(self._steps(conversation, for_predictor=True)):
                    return True
            state.transition(ConversationExecutionStatus.PAUSED, "stopped early by shortstop")
            return False

    def step(self, conversation, on_event, *args, **kwargs) -> None:
        if self._may_step(conversation):
            super().step(conversation, on_event, *args, **kwargs)

    async def astep(self, conversation, on_event, *args, **kwargs) -> None:
        if self._may_step(conversation):
            await super().astep(conversation, on_event, *args, **kwargs)


def with_shortstop(agent: Agent, *, instance_id: str, seed: int | None = None,
                   predictor: str = DEFAULT_PREDICTOR, predictor_kwargs: dict | None = None,
                   stop_policy: str = DEFAULT_STOP_POLICY, stop_policy_kwargs: dict | None = None,
                   agent_name: str = "openhands", predictor_tokens: str = "logged",
                   uniform: float | None = None) -> StoppingAgent:
    """A copy of `agent` (same model, tools and settings) that may stop early.

    Use one per task run: the copy holds that run's draw and record. The predictor and the
    policy are dotted paths to factories, called once per (path, kwargs) in the process. With
    a seed, the draw depends only on (seed, instance_id). `uniform` replaces the draw with the
    task's uniform from a balanced plan (predictor/plugin_adapter.py, make_plan).

    predictor_tokens: the token counts in the steps the predictor sees. "logged" (the SDK's
    counts) or "estimated" (characters / 4, as the OpenHands training data counts them: use it
    with predictor/runtime's OpenHands-trained models). Saved steps always keep the logged counts.
    """
    if type(agent) not in (Agent, StoppingAgent):
        raise TypeError(f"with_shortstop needs an openhands.sdk Agent, got {type(agent).__name__}")
    if predictor_tokens not in ("logged", "estimated"):
        raise ValueError(f"predictor_tokens must be 'logged' or 'estimated', not {predictor_tokens!r}")
    stopping = StoppingAgent(**{name: getattr(agent, name) for name in Agent.model_fields})
    stopping._shortstop = _Run(StopController(
        instance_id, seed=seed, predictor=predictor, predictor_kwargs=predictor_kwargs,
        stop_policy=stop_policy, stop_policy_kwargs=stop_policy_kwargs, agent_name=agent_name,
        uniform=uniform,
    ), predictor_tokens=predictor_tokens)
    return stopping


def _agent_of(conversation) -> StoppingAgent:
    agent = getattr(conversation, "agent", None)
    if not isinstance(agent, StoppingAgent):
        raise TypeError("this conversation's agent was not built with with_shortstop()")
    return agent


def run_steps(conversation) -> list[dict]:
    """The run's steps so far: tokens_in, tokens_out, action, observation."""
    return _agent_of(conversation)._steps(conversation)


def shortstop_record(conversation) -> dict:
    """What the estimator needs; same keys as the mini-swe-agent plug-in's record."""
    agent = _agent_of(conversation)
    return agent._run_state().controller.record(steps_run=len(agent._steps(conversation)))


def exit_status(conversation) -> str:
    """How the run ended: EarlyStopped, Finished, Stuck, the error's code, or the SDK status."""
    agent = _agent_of(conversation)
    run = agent._run_state()
    run.read_events(conversation.state)
    status = conversation.state.execution_status
    if run.controller.stopped_early:
        return EARLY_STOPPED
    if status == ConversationExecutionStatus.ERROR:
        return run.last_error or "Error"
    return status.value.title().replace("_", "")


def save_run(conversation, out_dir: str | Path) -> Path:
    """Write <out_dir>/<instance_id>.shortstop.json: the steps, the record and the exit status.

    Call it after conversation.run() returns or raises. convert.py reads these files. "steps"
    carry the SDK's logged token counts; "steps_estimated" are the same steps with characters /
    4, what a predictor given predictor_tokens="estimated" sees, so a replay through the
    OpenHands-trained models can use them (convert.py --tokens estimated).
    """
    run = _agent_of(conversation)._run_state()
    controller = run.controller
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{controller.instance_id.replace('/', '_')}.shortstop.json"
    steps = run_steps(conversation)  # reads the latest events first
    path.write_text(json.dumps({
        "instance_id": controller.instance_id,
        "exit_status": exit_status(conversation),
        "sdk_version": _installed,
        "shortstop": shortstop_record(conversation),
        "steps": steps,
        "steps_estimated": run.tracker.steps(()),
    }, indent=1))
    return path
