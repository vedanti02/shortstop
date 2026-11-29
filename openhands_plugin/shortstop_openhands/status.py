"""Which run endings are the agent's own outcome and which are infrastructure failures.

An agent outcome (it finished, hit the iteration or budget limit, got stuck in a loop,
overflowed its context, or was stopped by the plug-in) is a legitimate result. Anything else,
such as an exception from the model server or the sandbox, a predictor error, or a run that
was paused or never ran, says nothing about the agent: those runs are left out and should
be rerun.
"""

from __future__ import annotations

EARLY_STOPPED = "EarlyStopped"

AGENT_OUTCOMES = frozenset({
    "Finished",
    "Stuck",
    "MaxIterationsReached",
    "MaxBudgetReached",
    "LLMContextWindowExceedError",
    EARLY_STOPPED,
})


def is_infra_error(exit_status: str | None) -> bool:
    return exit_status not in AGENT_OUTCOMES
