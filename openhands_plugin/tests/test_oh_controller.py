"""The harness-independent controller, driven by a toy run loop (no OpenHands needed)."""

import math
import random
import sys
import types

import pytest
from shortstop_openhands import PredictorError, StopController

from shortstop import rr_estimate

STEP = {"tokens_in": 100, "tokens_out": 10, "action": "```bash\necho hi\n```", "observation": "hi"}
CONSTANT = "shortstop_openhands.policies.constant"
# The keys of the mini-swe-agent plug-in's shortstop_record(), which stops.json readers expect.
RECORD_KEYS = {"s", "steps_run", "stopped_early", "predictions", "continue_probs", "seed", "agent_name",
               "stop_policy", "stop_policy_kwargs", "predictor", "predictor_kwargs"}


def run(controller, n_steps, ends_during_next_step=False):
    """A run of n_steps steps; optionally it then dies inside one more step, after that step's draw.

    Returns the steps run. The outcome Y is revealed only if the controller never said stop.
    """
    steps = []
    for _ in range(n_steps):
        if not controller.decide(steps):
            return steps
        steps.append(STEP)
    if ends_during_next_step:
        controller.decide(steps)
    return steps


def estimate(record, outcome):
    s = record["s"]
    f = record["predictions"][: s + 1] if record["stopped_early"] else record["predictions"][:s] + [outcome]
    return rr_estimate(f, record["continue_probs"], s)


def test_never_stop_gives_a_full_run():
    controller = StopController("task-1")
    steps = run(controller, 4)
    record = controller.record(len(steps))
    assert record["steps_run"] == 4 and record["s"] == 4
    assert record["stopped_early"] is False
    assert record["continue_probs"] == [1.0] * 4
    assert record["predictions"] == [0.5] * 4
    assert estimate(record, 1) == 1 and estimate(record, 0) == 0


def test_record_has_the_reference_keys():
    controller = StopController("task-1", seed=3, stop_policy=CONSTANT, stop_policy_kwargs={"p": 0.7},
                                predictor_kwargs={"p": 0.3}, agent_name="openhands-search")
    record = controller.record(len(run(controller, 3)))
    assert set(record) == RECORD_KEYS
    assert record["seed"] == 3 and record["agent_name"] == "openhands-search"
    assert record["stop_policy"] == CONSTANT and record["stop_policy_kwargs"] == {"p": 0.7}
    assert record["predictor"] == "shortstop.predictor.constant_predictor"
    assert record["predictor_kwargs"] == {"p": 0.3}


@pytest.mark.parametrize("p", [0.5, 0.8])
def test_constant_policy_stops_exactly_when_the_seeded_uniform_says(p):
    n_steps, stops = 6, set()
    for seed in range(60):
        u = random.Random(f"{seed}:task-1").random()  # the mini-swe-agent plug-in's draw
        expected = next((k - 1 for k in range(1, n_steps + 1) if not u < math.prod([p] * k)), n_steps)
        controller = StopController("task-1", seed=seed, stop_policy=CONSTANT, stop_policy_kwargs={"p": p})
        record = controller.record(len(run(controller, n_steps)))
        assert record["steps_run"] == expected
        assert record["stopped_early"] is (expected < n_steps)
        assert record["s"] == expected == len(record["continue_probs"]) - record["stopped_early"]
        assert len(record["predictions"]) == len(record["continue_probs"])
        stops.add(expected)
    assert len(stops) > 1  # the randomization actually varies the stop step


def test_same_seed_and_task_give_the_same_record_and_other_tasks_differ():
    kwargs = {"seed": 7, "stop_policy": CONSTANT, "stop_policy_kwargs": {"p": 0.5}}
    a, b, c = StopController("t1", **kwargs), StopController("t1", **kwargs), StopController("t2", **kwargs)
    assert a._u == b._u != c._u
    assert a.record(len(run(a, 5))) == b.record(len(run(b, 5)))


def test_unseeded_controllers_use_independent_randomness():
    random.seed(0)
    a = StopController("t1")
    random.seed(0)
    b = StopController("t1")
    assert a._u != b._u  # never the global generator


def test_one_uniform_per_task_compared_with_the_running_product():
    controller = StopController("task-1", seed=3, stop_policy=CONSTANT, stop_policy_kwargs={"p": 0.5})
    controller._u = 0.2  # 0.5 > 0.2, 0.25 > 0.2, 0.125 < 0.2: steps 1-2 run, step 3 is stopped
    controller._rng.random = lambda: pytest.fail("no draw after construction")
    record = controller.record(len(run(controller, 5)))
    assert record["steps_run"] == 2 and record["s"] == 2 and record["stopped_early"]
    assert record["continue_probs"] == [0.5, 0.5, 0.5]  # the draw that said stop is kept


def test_asking_again_for_the_same_step_does_not_draw_again():
    calls = []

    def policy(prefix, predictions):
        calls.append(len(predictions))
        return 1.0

    controller = StopController("task-1")
    controller._policy = policy
    assert controller.decide([]) and controller.decide([]) and controller.decide([])  # e.g. retries
    assert controller.decide([STEP]) and controller.decide([STEP])
    assert calls == [1, 2]
    assert controller.record(1)["continue_probs"] == [1.0, 1.0]


def test_a_stopped_run_stays_stopped_without_another_draw():
    controller = StopController("task-1", seed=0, stop_policy=CONSTANT, stop_policy_kwargs={"p": 1e-9})
    assert controller.decide([]) is False
    assert controller.decide([]) is False and controller.decide([STEP]) is False
    record = controller.record(0)
    assert record["s"] == 0 and record["stopped_early"] and len(record["continue_probs"]) == 1


def test_no_draw_when_a_limit_means_the_next_call_cannot_happen():
    controller = StopController("task-1", seed=0, stop_policy=CONSTANT, stop_policy_kwargs={"p": 1e-9})
    controller._u = 0.0  # always continue whenever a draw happens
    steps = run(controller, 3)
    assert controller.decide(steps, limit_reached=True) is True  # the harness ends the run itself
    record = controller.record(len(steps))
    assert record["stopped_early"] is False and record["s"] == 3
    assert len(record["continue_probs"]) == len(record["predictions"]) == 3


def test_a_run_that_ends_during_a_step_counts_that_step_in_s():
    controller = StopController("task-1")
    steps = run(controller, 2, ends_during_next_step=True)
    record = controller.record(len(steps))
    assert record["steps_run"] == 2
    assert record["s"] == 3 and len(record["continue_probs"]) == 3  # the attempted step reveals Y
    assert estimate(record, 0) == 0


def test_steps_without_a_decision_are_refused():
    controller = StopController("task-1")
    with pytest.raises(RuntimeError, match="2 steps but 0 draws"):
        controller.decide([STEP, STEP])


@pytest.mark.parametrize("value", [0.0, -0.1, 1.5, float("nan")])
def test_an_out_of_range_continue_probability_raises_and_leaves_the_record_consistent(value):
    controller = StopController("task-1")
    controller._policy = lambda prefix, predictions: value
    with pytest.raises(PredictorError, match="Stop policy returned"):
        controller.decide([])
    record = controller.record(0)
    assert len(record["predictions"]) == len(record["continue_probs"]) == 0


@pytest.mark.parametrize("value", [-0.1, 1.5, float("nan")])
def test_an_out_of_range_prediction_raises(value):
    controller = StopController("task-1")
    controller._predictor = lambda prefix: value
    with pytest.raises(PredictorError, match="Predictor returned"):
        controller.decide([])


def test_a_predictor_or_policy_that_raises_becomes_a_predictor_error_and_is_not_retried():
    calls = []

    def broken(prefix, *args):
        calls.append(1)
        raise KeyError("missing feature")

    controller = StopController("task-1")
    controller._predictor = broken
    with pytest.raises(PredictorError, match="missing feature"):
        controller.decide([])
    controller._predictor, controller._policy = (lambda prefix: 0.5), broken
    with pytest.raises(PredictorError, match="Stop policy failed"):
        controller.decide([])
    assert len(calls) == 2  # each called once
    assert controller.record(0)["continue_probs"] == []


def test_the_predictor_and_policy_get_the_task_id_when_they_take_it():
    seen = []

    def predictor(prefix, task_id):
        seen.append(("predictor", len(prefix), task_id))
        return 0.5

    def policy(prefix, predictions, **kwargs):
        seen.append(("policy", len(prefix), kwargs.get("task_id")))
        return 1.0

    controller = StopController("task-1")
    controller._predictor, controller._policy = predictor, policy
    run(controller, 2)
    assert seen[:2] == [("predictor", 0, "task-1"), ("policy", 0, "task-1")]  # known before step 1
    assert seen[2:] == [("predictor", 1, "task-1"), ("policy", 1, "task-1")]


def test_the_prefix_is_shared_format_steps():
    seen = []
    controller = StopController("task-1", agent_name="openhands-x")
    controller._predictor = lambda prefix: seen.append(list(prefix)) or 0.5
    run(controller, 2)
    step = seen[1][0]
    assert (step.task_id, step.agent, step.step, step.outcome) == ("task-1", "openhands-x", 1, -1)
    assert (step.tokens_in, step.tokens_out, step.observation) == (100, 10, "hi")


def test_predictor_and_policy_are_built_once_per_settings():
    a, b = StopController("t1"), StopController("t2")
    assert a._predictor is b._predictor and a._policy is b._policy
    assert StopController("t1", predictor_kwargs={"p": 0.3})._predictor is not a._predictor


class StrictSession:
    """Stand-in for predictor/plugin_adapter.LiveSession: same call signatures and the same
    refusals (no task ID, a policy call without the predictor call for that step, predictions
    that are not this session's), without the models."""

    def __init__(self):
        self.runs = {}

    def predict(self, prefix, task_id=None):
        if not task_id:
            raise ValueError("the adapter needs the task ID")
        n = len(prefix)
        if n == 0:
            self.runs[task_id] = {"f": [], "reach": []}
        run_ = self.runs[task_id]
        if n != len(run_["f"]):
            raise RuntimeError(f"{task_id}: predictor asked out of order")
        run_["f"].append(0.2 + 0.1 * min(n, 6))
        return run_["f"][-1]

    def continue_probability(self, prefix, predictions, task_id=None):
        if not task_id:
            raise ValueError("the adapter needs the task ID")
        run_ = self.runs.get(task_id)
        k = len(prefix) + 1
        if run_ is None or len(run_["f"]) != k or list(predictions) != run_["f"]:
            raise RuntimeError(f"{task_id}: policy called before the predictor, or other predictions")
        if len(run_["reach"]) != k - 1:
            raise RuntimeError(f"{task_id}: step {k} asked twice or out of order")
        run_["reach"].append(0.9 ** k)
        return 0.9


@pytest.fixture
def adapter_module(monkeypatch):
    session = StrictSession()
    module = types.ModuleType("fake_plugin_adapter")
    module.predictor = lambda **settings: session.predict
    module.policy = lambda **settings: session.continue_probability
    monkeypatch.setitem(sys.modules, "fake_plugin_adapter", module)
    return session


def test_adapter_style_callables_loaded_by_dotted_path_get_the_task_id(adapter_module):
    controller = StopController("django__django-11099", seed=1, predictor="fake_plugin_adapter.predictor",
                                predictor_kwargs={"arm": "a"}, stop_policy="fake_plugin_adapter.policy")
    controller._u = 0.0
    steps = run(controller, 2)
    assert controller.decide(steps) and controller.decide(steps)  # the strict session is asked once
    record = controller.record(len(steps))
    assert record["predictions"] == pytest.approx([0.2, 0.3, 0.4])
    assert record["continue_probs"] == [0.9] * 3
    assert list(adapter_module.runs) == ["django__django-11099"]


def monte_carlo(n_steps, outcome, ends_during_next_step, n=6000):
    """Estimates over many seeds, with a predictor that is deliberately wrong."""
    estimates = []
    for seed in range(n):
        controller = StopController("task-1", seed=seed, stop_policy=CONSTANT, stop_policy_kwargs={"p": 0.8})
        controller._predictor = lambda prefix: 0.9 - 0.15 * len(prefix)
        steps = run(controller, n_steps, ends_during_next_step)
        estimates.append(estimate(controller.record(len(steps)), outcome))
    mean = sum(estimates) / n
    se = math.sqrt(sum((e - mean) ** 2 for e in estimates) / (n - 1) / n)
    return mean, se, estimates


@pytest.mark.parametrize("outcome", [0, 1])
@pytest.mark.parametrize("ends_during_next_step", [False, True])
def test_the_estimate_is_unbiased(outcome, ends_during_next_step):
    mean, se, estimates = monte_carlo(4, outcome, ends_during_next_step)
    assert len(set(estimates)) > 2 and se > 0  # runs really were stopped at different steps
    assert abs(mean - outcome) < 4 * se


def test_dropping_the_step_a_run_ended_during_would_bias_the_estimate():
    """Why s counts the attempted step: scoring such runs with s = steps_run is detectably off."""
    estimates = []
    for seed in range(6000):
        controller = StopController("task-1", seed=seed, stop_policy=CONSTANT, stop_policy_kwargs={"p": 0.8})
        controller._predictor = lambda prefix: 0.9 - 0.15 * len(prefix)
        steps = run(controller, 4, ends_during_next_step=True)
        record = controller.record(len(steps))
        if record["stopped_early"]:
            estimates.append(estimate(record, 1))
        else:  # the wrong rule: put Y at position steps_run instead of s
            f = record["predictions"][: record["steps_run"]] + [1]
            estimates.append(rr_estimate(f, record["continue_probs"], record["steps_run"]))
    mean = sum(estimates) / len(estimates)
    se = math.sqrt(sum((e - mean) ** 2 for e in estimates) / (len(estimates) - 1) / len(estimates))
    assert abs(mean - 1) > 4 * se
