"""The continue-or-stop decision for one task's run. Knows nothing about any agent harness.

Before each step k the harness calls `decide(steps)` with the steps run so far. The controller
asks the predictor for f_{k-1} and the policy for p_k, and says to run step k while one uniform
draw per task stays below p_1 * ... * p_k. `record()` returns what the estimator needs, with
the same keys as the mini-swe-agent plug-in's `shortstop_record()`.

The decision logic is the same as StoppingAgent in tool_ab/shortstop_plugin/agent.py. It is
written again here because importing that package imports mini-swe-agent.
"""

from __future__ import annotations

import inspect
import random
from collections.abc import Callable, Sequence
from typing import Any

from .policies import load_shared
from .steps import to_step_objects

DEFAULT_PREDICTOR = "shortstop.predictor.constant_predictor"
DEFAULT_STOP_POLICY = "shortstop_openhands.policies.never_stop"


class PredictorError(RuntimeError):
    """The predictor or stop policy failed or returned an invalid value. Not retried: fix it first."""


def _accepts_task_id(fn: Callable) -> bool:
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.name == "task_id" or p.kind is p.VAR_KEYWORD for p in params)


class StopController:
    def __init__(self, instance_id: str, *, seed: int | None = None,
                 predictor: str = DEFAULT_PREDICTOR, predictor_kwargs: dict[str, Any] | None = None,
                 stop_policy: str = DEFAULT_STOP_POLICY,
                 stop_policy_kwargs: dict[str, Any] | None = None, agent_name: str = "openhands",
                 uniform: float | None = None):
        if uniform is not None and not 0 <= uniform < 1:
            raise ValueError(f"{instance_id}: a planned uniform must be in [0, 1), not {uniform}")
        self.instance_id = instance_id
        self.seed = seed
        self.agent_name = agent_name
        """Value of the `agent` field in the steps handed to the predictor."""
        self.predictor_path = predictor
        self.predictor_kwargs = {"p": 0.5} if predictor_kwargs is None else dict(predictor_kwargs)
        self.stop_policy_path = stop_policy
        self.stop_policy_kwargs = dict(stop_policy_kwargs or {})
        # Shared across controllers (and worker threads) with the same settings, so a learned
        # predictor is loaded once. Shared predictors must be safe to call from several threads.
        self._policy = load_shared(self.stop_policy_path, self.stop_policy_kwargs)
        self._predictor = load_shared(self.predictor_path, self.predictor_kwargs)
        # With a seed the draw depends only on (seed, instance_id), exactly as in the
        # mini-swe-agent plug-in, so both harnesses and every A/B arm draw the same number.
        self._rng = random.Random(f"{seed}:{instance_id}") if seed is not None else random.Random()
        # One uniform draw per task: step k runs while u < p_1 * ... * p_k. Each step still runs
        # with probability p_k given the earlier ones. A planned uniform replaces the draw: the
        # balanced design deals them across the batch before any run starts
        # (predictor/plugin_adapter.py, make_plan).
        self.planned_uniform = uniform is not None
        self._u = float(uniform) if uniform is not None else self._rng.random()
        self._reach = 1.0
        self.predictions: list[float] = []
        self.continue_probs: list[float] = []
        self.stopped_early = False

    def _call(self, fn: Callable, *args) -> float:
        """Call the predictor or policy, passing the task ID to those that take `task_id`."""
        kwargs = {"task_id": self.instance_id} if _accepts_task_id(fn) else {}
        return float(fn(*args, **kwargs))

    def _draw(self, k: int, steps: Sequence[dict]) -> bool:
        prefix = to_step_objects(steps, task_id=self.instance_id, agent=self.agent_name)
        try:
            f = self._call(self._predictor, prefix)
        except Exception as e:
            raise PredictorError(f"Predictor failed before step {k}: {e!r}") from e
        if not 0 <= f <= 1:
            raise PredictorError(f"Predictor returned {f} before step {k}; expected [0, 1]")
        try:
            p = self._call(self._policy, prefix, (*self.predictions, f))
        except Exception as e:
            raise PredictorError(f"Stop policy failed before step {k}: {e!r}") from e
        if not 0 < p <= 1:
            raise PredictorError(f"Stop policy returned {p} before step {k}; expected (0, 1]")
        self.predictions.append(f)
        self.continue_probs.append(p)
        self._reach *= p
        return self._u < self._reach

    def decide(self, steps: Sequence[dict], *, limit_reached: bool = False) -> bool:
        """Whether to make the next model call, given the steps run so far.

        Call it before every model call. Step k = len(steps) + 1 is drawn once: asking again
        before the same step (a retried call, a reply that did not become a step) returns the
        same answer without calling the predictor or the policy. Once it has returned False
        it always does.

        `limit_reached` is for a harness whose next call would end the run anyway (a step or
        cost limit): such a run has T = steps so far and needs no draw for a step that cannot
        happen, so none is made and the harness is left to end the run.
        """
        if self.stopped_early:
            return False
        k = len(steps) + 1
        drawn = len(self.continue_probs)
        if drawn == k or limit_reached:
            return True
        if drawn != k - 1:
            raise RuntimeError(
                f"{self.instance_id}: {len(steps)} steps but {drawn} draws. Every step needs "
                "exactly one decision before it; a run resumed with a new controller, or steps "
                "removed from the history, cannot be scored."
            )
        if not self._draw(k, steps):
            self.stopped_early = True
        return not self.stopped_early

    def estimator_steps(self) -> int:
        """s for rr_estimate: steps drawn and run, counting a step the run ended during.

        A run can end inside step k after its draw (the model call fails for good, the reply
        never becomes a step), so it has one more draw than steps. That attempted step is the
        one that reveals the outcome Y.
        """
        return len(self.continue_probs) - int(self.stopped_early)

    def record(self, steps_run: int) -> dict:
        return {
            "s": self.estimator_steps(),
            "steps_run": steps_run,
            "stopped_early": self.stopped_early,
            "predictions": list(self.predictions),
            "continue_probs": list(self.continue_probs),
            "seed": self.seed,
            "agent_name": self.agent_name,
            "stop_policy": self.stop_policy_path,
            "stop_policy_kwargs": dict(self.stop_policy_kwargs),
            "predictor": self.predictor_path,
            "predictor_kwargs": dict(self.predictor_kwargs),
            **({"uniform": self._u} if self.planned_uniform else {}),
        }
