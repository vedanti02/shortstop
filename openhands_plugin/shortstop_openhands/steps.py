"""OpenHands model calls and tool results to steps in the shared trajectory format.

One step is one model call that returned a reply, plus everything said back before the next
one (tool results, error messages, nudges). A reply with several tool calls is one step. A
call whose reply never reached the history (it failed to parse, or was blocked) is not a
step, but its tokens are added to the step that follows it, or to the last step if the run
ended on it, so no tokens are lost.

The text follows predictor/convert_openhands.py, which made the OpenHands training data, so
that predictor/step_features.py reads live steps the same way: every tool call is rewritten
as the shell command with the same effect and placed in a ```bash block after the model's
own text, and a tool result that reports "exit code N" starts with <returncode>N</returncode>.
Results are cut to their first and last 3,000 characters, as there.

This module does not import OpenHands; agent.py feeds it.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence

from shortstop import Step

UNKNOWN_OUTCOME = -1  # used for live prefixes, and for runs stopped before they were evaluated
EXIT_CODE = re.compile(r"exit code (-?\d+)")
KEEP = 3000
TERMINAL_TOOLS = frozenset({"terminal", "execute_bash", "bash"})
EDITOR_TOOLS = frozenset({"file_editor", "str_replace_editor"})


def shell_command(name: str, args: dict) -> str:
    """The shell command with the same effect as a tool call; empty for tools without one."""
    path = args.get("path", "")
    if name in TERMINAL_TOOLS:
        return str(args.get("command", ""))
    if name in EDITOR_TOOLS:
        sub = args.get("command", "")
        if sub == "view":
            return f"cat {path}"
        if sub == "create":
            return f"cat > {path} <<'EOF'\n{str(args.get('file_text', ''))[:KEEP]}\nEOF"
        return f"str_replace {path}"
    if name == "finish":
        return "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
    return ""


def clip(text: str) -> str:
    return text if len(text) <= 2 * KEEP else text[:KEEP] + "\n[...]\n" + text[-KEEP:]


def render_action(text: str, commands: Sequence[str]) -> str:
    commands = [c for c in commands if c]
    return text + ("\n```bash\n" + "\n".join(commands) + "\n```" if commands else "")


def render_tool_result(text: str) -> str:
    codes = EXIT_CODE.findall(text)
    return (f"<returncode>{codes[-1]}</returncode>\n" if codes else "") + clip(text)


class StepTracker:
    """Builds the steps of one run from its model calls and what came back, in order."""

    def __init__(self) -> None:
        self._steps: list[dict] = []
        self._chars = 0  # characters the model has been shown or has written so far

    def __len__(self) -> int:
        return len(self._steps)

    def model_call(self, response_id: str, text: str = "",
                   tool_calls: Iterable[tuple[str, dict]] = ()) -> None:
        """A reply that reached the history. Calls with the same response_id are one step."""
        tool_calls = list(tool_calls)
        commands = [shell_command(name, args) for name, args in tool_calls]
        raw_chars = len(text) + sum(len(json.dumps(args)) for _, args in tool_calls)
        if self._steps and self._steps[-1]["response_id"] == response_id:
            step = self._steps[-1]
            step["text"] += ("\n" if step["text"] and text else "") + text
            step["commands"] += commands
            step["chars_out"] += raw_chars
        else:
            self._steps.append({"response_id": response_id, "text": text, "commands": commands,
                                "observation": "", "chars_in": self._chars, "chars_out": raw_chars})
        self._chars += raw_chars

    def tool_result(self, text: str) -> None:
        self._say_back(render_tool_result(text), len(text))

    def message(self, text: str) -> None:
        """Any other text the model is shown: the task, a user message, an error, a nudge."""
        self._say_back(text, len(text))

    def _say_back(self, text: str, chars: int) -> None:
        self._chars += chars
        if self._steps:  # text before the first model call belongs to no step
            step = self._steps[-1]
            step["observation"] += ("\n" if step["observation"] else "") + text

    def steps(self, token_usages: Iterable[tuple[str, int, int]] = ()) -> list[dict]:
        """Steps as dicts with tokens_in, tokens_out, action, observation.

        token_usages lists every model call's (response_id, tokens_in, tokens_out) in call
        order. A step without a logged usage is estimated as characters / 4.
        """
        index = {step["response_id"]: i for i, step in enumerate(self._steps)}
        logged: dict[int, list[int]] = {}
        pending = [0, 0]  # tokens of calls that did not become a step, not yet given to one
        for response_id, tokens_in, tokens_out in token_usages:
            pending = [pending[0] + int(tokens_in), pending[1] + int(tokens_out)]
            if response_id in index:
                got = logged.setdefault(index[response_id], [0, 0])
                got[0], got[1] = got[0] + pending[0], got[1] + pending[1]
                pending = [0, 0]
        out = []
        for i, step in enumerate(self._steps):
            tokens = logged.get(i) or [step["chars_in"] // 4, step["chars_out"] // 4]
            out.append({"tokens_in": tokens[0], "tokens_out": tokens[1],
                        "action": render_action(step["text"], step["commands"]),
                        "observation": step["observation"]})
        if out:
            out[-1]["tokens_in"] += pending[0]
            out[-1]["tokens_out"] += pending[1]
        return out


def to_records(steps: Sequence[dict], *, task_id: str, agent: str, outcome: int) -> list[dict]:
    """Add the identifying fields so each step is one line of the shared JSONL format."""
    return [
        {"task_id": task_id, "agent": agent, "step": i, **step, "outcome": outcome}
        for i, step in enumerate(steps, start=1)
    ]


def to_step_objects(steps: Sequence[dict], *, task_id: str, agent: str) -> list[Step]:
    """Live prefix as shortstop.Step objects for a predictor; the outcome is not known yet."""
    records = to_records(steps, task_id=task_id, agent=agent, outcome=UNKNOWN_OUTCOME)
    return [Step(**r) for r in records]
