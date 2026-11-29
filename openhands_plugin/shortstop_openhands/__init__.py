"""shortstop plug-in for the OpenHands agent SDK: a continue-or-stop hook before each model call.

The controller, policies and step format do not import OpenHands. The names that do
(StoppingAgent, with_shortstop, shortstop_record, run_steps, exit_status, save_run) are
loaded from .agent on first use.
"""

SUPPORTED_SDK = "1.64.1"  # the openhands-sdk release agent.py was built and tested against

from .controller import PredictorError, StopController
from .policies import constant, never_stop, tracking
from .steps import StepTracker

_OPENHANDS = ("StoppingAgent", "with_shortstop", "shortstop_record", "run_steps", "exit_status",
              "save_run")

__all__ = [
    "SUPPORTED_SDK",
    "PredictorError",
    "StepTracker",
    "StopController",
    "StoppingAgent",
    "constant",
    "exit_status",
    "never_stop",
    "run_steps",
    "save_run",
    "shortstop_record",
    "tracking",
    "with_shortstop",
]


def __getattr__(name: str):
    if name in _OPENHANDS:
        from . import agent

        return getattr(agent, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
