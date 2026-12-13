"""The balanced design in the live plug-in: the plan (plugin_adapter.make_plan), the adapter
answering from it, the OpenHands controller taking its uniform, and the scoring of a finished
batch (predictor/live_balanced.py) against runtime.py's own BalancedPlan."""

import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).parent.parent
for path in (REPO / "predictor", REPO / "src", REPO / "openhands_plugin"):
    sys.path.insert(0, str(path))
import live_balanced
import plugin_adapter
from plugin_adapter import FrozenPlan, LiveSession, make_plan
from runtime import Runtime, as_dict
from shortstop_openhands.controller import StopController
from test_runtime import fake_run, save_runtime, tiny_runtime

SEED, FLOOR, KAPPA, C = 3, 0.05, 1.2, 0.61


@pytest.fixture(autouse=True)
def fresh_sessions():
    yield
    for session in plugin_adapter._SESSIONS.values():
        session.close()
    plugin_adapter._SESSIONS.clear()


def batch(n_tasks=12):
    return {f"t{i}": fake_run(f"t{i}", 3 + i % 4, i % 2) for i in range(n_tasks)}


def setup(tmp_path, runs):
    folder = save_runtime(tiny_runtime(), tmp_path / "runtime", [])
    plan = make_plan(folder, list(runs), seed=SEED, floor=FLOOR, kappa=KAPPA, model_floor=C)
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(json.dumps(plan))
    return folder, plan, plan_file


def settings_for(folder, plan_file, runs, log):
    return {"runtime": str(folder), "tasks": list(runs), "design": "balanced", "plan": str(plan_file),
            "log": str(log)}


def test_the_plan_is_the_runtimes_balanced_plan_and_deterministic(tmp_path):
    runs = batch()
    folder, plan, _ = setup(tmp_path, runs)
    again = make_plan(folder, list(runs), seed=SEED, floor=FLOOR, kappa=KAPPA, model_floor=C)
    assert json.dumps(again) == json.dumps(plan)
    frozen = FrozenPlan(json.loads(json.dumps(plan)))
    reference = Runtime.load(folder).plan(list(runs), seed=SEED, design="balanced", floor=FLOOR, kappa=KAPPA)
    for t in runs:
        assert frozen.u[t] == reference.u[t] and frozen.p1[t] == reference.p1[t]
        assert frozen.stratum[t] == reference.stratum[t]
        assert frozen.starts(t) == (reference.u[t] < reference.p1[t])
    # every run of a stratum has the same chance to start
    for h in set(frozen.stratum.values()):
        assert len({frozen.p1[t] for t in runs if frozen.stratum[t] == h}) == 1


def test_the_adapter_answers_exactly_as_the_runtimes_balanced_plan(tmp_path):
    runs = batch()
    folder, _, plan_file = setup(tmp_path, runs)
    session = LiveSession.from_config(settings_for(folder, plan_file, runs, tmp_path / "log.jsonl"))
    reference = Runtime.load(folder).plan(list(runs), seed=SEED, design="balanced", floor=FLOOR, kappa=KAPPA)
    for task, steps in runs.items():
        run = reference.start(task)
        run.u = -1.0  # never stops, so every step is compared
        preds, reach = [], 1.0
        for k in range(len(steps)):
            preds.append(session.predict(steps[:k], task_id=task))
            reach *= session.continue_probability(steps[:k], preds, task_id=task)
            assert run.should_continue()
            assert preds[-1] == run.f[-1] and abs(reach - run.reach[-1]) < 1e-12
            run.observe(steps[k])
    assert session.summary["design"] == "balanced" and session.summary["kappa"] == KAPPA


def test_a_plan_is_refused_with_other_models_settings_or_tasks(tmp_path):
    runs = batch()
    folder, _, plan_file = setup(tmp_path, runs)
    settings = settings_for(folder, plan_file, runs, tmp_path / "log.jsonl")
    with pytest.raises(TypeError):
        LiveSession.from_config({k: v for k, v in settings.items() if k != "plan"})
    with pytest.raises(TypeError):
        LiveSession.from_config({k: v for k, v in settings.items() if k != "design"})
    with pytest.raises(ValueError):
        LiveSession.from_config(settings | {"tasks": list(runs)[:-1]})
    other = save_runtime(tiny_runtime(kappa=0.3), tmp_path / "other", [])
    with pytest.raises(ValueError):
        LiveSession.from_config(settings | {"runtime": str(other)})


def test_the_controller_takes_the_planned_uniform():
    def predictor(**_):
        return lambda prefix, task_id=None: 0.5

    def policy(**_):
        return lambda prefix, predictions, task_id=None: 0.5

    module = type(sys)("planned_uniform_helpers")
    module.predictor, module.policy = predictor, policy
    sys.modules["planned_uniform_helpers"] = module
    kwargs = {"predictor": "planned_uniform_helpers.predictor", "stop_policy": "planned_uniform_helpers.policy"}
    low = StopController("t", seed=0, uniform=0.3, **kwargs)
    assert low.decide([]) and not low.decide([{"tokens_in": 1, "tokens_out": 1, "action": "", "observation": ""}])
    assert low.record(1)["uniform"] == 0.3 and low.record(1)["continue_probs"] == [0.5, 0.5]
    assert not StopController("t", seed=0, uniform=0.6, **kwargs).decide([])
    assert "uniform" not in StopController("t", seed=0, **kwargs).record(0)
    with pytest.raises(ValueError):
        StopController("t", seed=0, uniform=1.0, **kwargs)


def sandbox_run(task, steps, settings, uniform):
    """What a sandbox does for one task: the controller's loop over the steps the agent takes."""
    session = plugin_adapter.session_for(settings)
    preds, probs, reach, taken = [], [], 1.0, 0
    for k in range(len(steps)):
        preds.append(session.predict(steps[:k], task_id=task))
        probs.append(session.continue_probability(steps[:k], preds, task_id=task))
        reach *= probs[-1]
        if not uniform < reach:
            break
        taken += 1
    stopped = taken < len(steps)
    shortstop = {"s": len(probs) - int(stopped), "steps_run": taken, "stopped_early": stopped,
                 "predictions": preds, "continue_probs": probs, "uniform": uniform}
    return {"instance_id": task, "exit_status": "EarlyStopped" if stopped else "Finished",
            "steps": [as_dict(s) for s in steps[:taken]], "shortstop": shortstop}


def write_batch(tmp_path, runs):
    folder, plan, plan_file = setup(tmp_path, runs)
    out = tmp_path / "batch"
    (out / "runs").mkdir(parents=True)
    (out / "eval").mkdir()
    (out / "plan.json").write_text(plan_file.read_text())
    resolved, unresolved = [], []
    for task, steps in runs.items():
        log = out / "runs" / f"{task}.decisions.jsonl"
        record = sandbox_run(task, steps, settings_for(folder, out / "plan.json", runs, log), plan["tasks"][task]["u"])
        (out / "runs" / f"{task}.shortstop.json").write_text(json.dumps(record))
        if not record["shortstop"]["stopped_early"]:
            (resolved if steps[0].outcome else unresolved).append(task)
    (out / "eval" / "report.json").write_text(json.dumps({"resolved_ids": resolved, "unresolved_ids": unresolved}))
    return folder, out


def test_scoring_a_batch_gives_the_runtimes_result(tmp_path):
    runs = batch(16)
    folder, out = write_batch(tmp_path, runs)
    rows, problems = live_balanced.score_batch(out, {}, {})
    assert problems == {}
    reference = Runtime.load(folder).plan(list(runs), seed=SEED, design="balanced", floor=FLOOR, kappa=KAPPA,
                                          model_floor=C)
    for task, steps in runs.items():
        run = reference.start(task)
        for step in steps:
            if not run.should_continue():
                break
            run.observe(step)
        else:
            run.finish(steps[0].outcome)
    expected = reference.result()
    recipe = next(r for r in rows if r["scoring"] == "final recipe")
    assert abs(recipe["estimate"] - expected["score"]) < 1e-12
    assert abs(recipe["half_width"] - expected["half_width"]) < 1e-12
    assert recipe["runs_started"] == expected["runs_started"] > 0
    assert {r["scoring"] for r in rows} == {"final recipe", "proven interval", "cross-fitted shift"}


def test_from_200_tasks_the_recipe_adds_the_cross_fitted_shift(tmp_path, monkeypatch):
    monkeypatch.setattr(live_balanced, "CROSSFIT_FROM", 100)  # 120 tasks, three strata: as quick as it gets
    runs = batch(120)
    folder, out = write_batch(tmp_path, runs)
    rows, problems = live_balanced.score_batch(out, {}, {}, truth_rate=0.5)
    assert problems == {}
    reference = Runtime.load(folder).plan(list(runs), seed=SEED, design="balanced", floor=FLOOR, kappa=KAPPA,
                                          crossfit=True, model_floor=C)
    for task, steps in runs.items():
        run = reference.start(task)
        for step in steps:
            if not run.should_continue():
                break
            run.observe(step)
        else:
            run.finish(steps[0].outcome)
    expected = reference.result()
    by = {r["scoring"]: r for r in rows}
    assert set(by) == {"final recipe", "proven interval", "without the cross-fitted shift"}
    recipe = by["final recipe"]
    assert abs(recipe["estimate"] - expected["score"]) < 1e-12
    assert abs(recipe["half_width"] - expected["half_width"]) < 1e-12
    assert json.loads(recipe["crossfit_shift"]) == expected["crossfit_shift"]
    assert json.loads(by["without the cross-fitted shift"]["crossfit_shift"]) is None
    assert recipe["truth"] == 0.5 and recipe["covers_truth"] == (recipe["low"] <= 0.5 <= recipe["high"])


def test_build_images_builds_every_image_and_starts_no_sandbox(monkeypatch):
    spec = importlib.util.spec_from_file_location("run_modal", REPO / "openhands_plugin" / "swebench" / "run_modal.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)  # imports modal only inside its functions
    built = []

    class FakeImage:
        def __init__(self, task, plan):
            self.task, self.plan = task, plan

        def build(self, app):
            built.append((self.task, self.plan, app))

    def fake_image(instance, calibration, runtime, tasks_file, plan):
        if instance["instance_id"] == "broken":
            raise RuntimeError("Connection lost")
        return FakeImage(instance["instance_id"], plan)

    def lookup(name, create_if_missing):
        return f"app {name}"

    monkeypatch.setitem(sys.modules, "modal", types.SimpleNamespace(App=types.SimpleNamespace(lookup=lookup)))
    monkeypatch.setattr(runner, "task_image", fake_image)
    args = types.SimpleNamespace(calibrate_from=None, runtime="r", tasks_file="t", plan_path="plan.json", workers=2)
    failed = runner.build_images([{"instance_id": t} for t in ("a", "broken", "b")], args)
    assert failed == ["broken"]
    assert sorted(built) == [("a", "plan.json", "app shortstop-openhands"), ("b", "plan.json", "app shortstop-openhands")]


def test_scoring_flags_a_run_that_departs_from_the_plan(tmp_path):
    runs = batch(16)
    _, out = write_batch(tmp_path, runs)
    task = next(iter(runs))
    path = out / "runs" / f"{task}.shortstop.json"
    record = json.loads(path.read_text())
    record["shortstop"]["uniform"] = 0.999
    path.write_text(json.dumps(record))
    _, problems = live_balanced.score_batch(out, {}, {})
    assert task in problems and any("uniform" in p for p in problems[task])


def test_scoring_stops_on_an_ungraded_finished_run(tmp_path):
    runs = batch(16)
    _, out = write_batch(tmp_path, runs)
    report = json.loads((out / "eval" / "report.json").read_text())
    finished = report["resolved_ids"] + report["unresolved_ids"]
    if not finished:
        pytest.skip("no run finished in this batch")
    report = {key: [t for t in ids if t != finished[0]] for key, ids in report.items()}
    (out / "eval" / "report.json").write_text(json.dumps(report))
    with pytest.raises(SystemExit):
        live_balanced.score_batch(out, {}, {})


def test_estimates_are_unbiased_over_plans(tmp_path):
    """Over many seeds the live batch's score averages to the batch's true mean."""
    runs = batch(16)
    folder = save_runtime(tiny_runtime(kappa=1.5), tmp_path / "runtime", [])
    truth = np.mean([steps[0].outcome for steps in runs.values()])
    scores = []
    for seed in range(150):
        plan = FrozenPlan(make_plan(folder, list(runs), seed=seed, floor=FLOOR, kappa=1.5))
        reference = Runtime.load(folder).plan(list(runs), seed=seed, design="balanced", floor=FLOOR, kappa=1.5)
        assert plan.u == reference.u
        for task, steps in runs.items():
            run = reference.start(task)
            for step in steps:
                if not run.should_continue():
                    break
                run.observe(step)
            else:
                run.finish(steps[0].outcome)
        scores.append(reference.result()["score"])
    scores = np.array(scores)
    assert abs(scores.mean() - truth) < 4 * scores.std() / np.sqrt(len(scores)) + 1e-9
