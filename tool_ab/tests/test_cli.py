"""Command-line entry points: run_arm (runner mocked), convert, analyze, tasks."""

import json
import re
import sys

import analyze
import convert
import pytest
import run_arm
import tasks
from shortstop_plugin.agent import StoppingAgent


def test_slice_and_read_tasks(tmp_path):
    path = tmp_path / "tasks.txt"
    path.write_text("# header\nt1\n\nt2\nt3\n")
    assert run_arm.read_tasks(path) == ["t1", "t2", "t3"]
    assert run_arm.slice_tasks(["a", "b", "c"], "0:2") == ["a", "b"]
    assert run_arm.slice_tasks(["a", "b", "c"], "1:") == ["b", "c"]
    assert run_arm.slice_tasks(["a", "b"], "") == ["a", "b"]
    with pytest.raises(ValueError):
        run_arm.config_specs("nonexistent")


def test_run_arm_main_swaps_in_the_plugin_and_passes_the_task_filter(tmp_path, monkeypatch):
    from minisweagent import environments
    from minisweagent.run.benchmarks import swebench
    from shortstop_plugin.environment import BashModalEnvironment

    monkeypatch.setitem(environments._ENVIRONMENT_MAPPING, "swerex_modal",
                        environments._ENVIRONMENT_MAPPING["swerex_modal"])

    calls = {}
    monkeypatch.setattr(swebench, "main", lambda **kw: calls.update(kw))
    monkeypatch.setattr(swebench, "ProgressTrackingAgent", swebench.ProgressTrackingAgent)
    monkeypatch.setattr(swebench, "get_sb_environment", swebench.get_sb_environment)
    task_file = tmp_path / "tasks.txt"
    task_file.write_text("a__a-1\nb__b-2\nc__c-3\n")
    run_arm.main(["--arm", "search", "--tasks", str(task_file), "--slice", "0:2",
                  "-o", str(tmp_path / "out"), "-c", "agent.step_limit=5"])

    assert issubclass(swebench.ProgressTrackingAgent, StoppingAgent)
    assert environments.get_environment_class("swerex_modal") is BashModalEnvironment
    assert re.match(calls["filter_spec"], "b__b-2") and not re.match(calls["filter_spec"], "c__c-3")
    assert calls["config_spec"][-3].endswith("search.yaml")
    assert calls["config_spec"][-2] == "agent.agent_name=qwen-search"
    assert calls["config_spec"][-1] == "agent.step_limit=5"
    assert calls["subset"] == "verified" and calls["split"] == "test"


def test_run_arm_main_rejects_an_empty_selection(tmp_path):
    task_file = tmp_path / "tasks.txt"
    task_file.write_text("a__a-1\n")
    with pytest.raises(SystemExit):
        run_arm.main(["--arm", "baseline", "--tasks", str(task_file), "--slice", "5:9"])


def test_progress_agent_reports_each_step(tmp_path):
    from minisweagent.environments.local import LocalEnvironment
    from minisweagent.models.test_models import DeterministicModel, make_output

    statuses = []

    class Progress:
        def update_instance_status(self, instance_id, status):
            statuses.append((instance_id, status))

    class StoppableEnvironment(LocalEnvironment):
        stopped = 0

        def stop(self):
            self.stopped += 1

    model = DeterministicModel(outputs=[make_output("s", [{"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"}])])
    env = StoppableEnvironment(cwd=str(tmp_path))
    agent = run_arm.make_progress_agent()(
        model, env, progress_manager=Progress(), instance_id="t1",
        system_template="s", instance_template="{{task}}",
    )
    agent.run("x")
    assert statuses == [("t1", "Step   1")]
    assert env.stopped == 1  # the batch runner never stops environments itself


def test_progress_agent_stops_the_environment_even_when_the_run_fails(tmp_path):
    from minisweagent.environments.local import LocalEnvironment
    from minisweagent.models.test_models import DeterministicModel

    class Progress:
        def update_instance_status(self, instance_id, status):
            raise ConnectionError("model server dropped")

    class StoppableEnvironment(LocalEnvironment):
        stopped = 0

        def stop(self):
            self.stopped += 1

    env = StoppableEnvironment(cwd=str(tmp_path))
    agent = run_arm.make_progress_agent()(
        DeterministicModel(outputs=[]), env, progress_manager=Progress(), instance_id="t1",
        system_template="s", instance_template="{{task}}",
    )
    with pytest.raises(ConnectionError):
        agent.run("x")
    assert env.stopped == 1


def write_arm_runs(runs_dir, outcomes_by_task):
    for task_id in outcomes_by_task:
        path = runs_dir / task_id / f"{task_id}.traj.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"instance_id": task_id, "info": {"exit_status": "Submitted"}, "messages": [
            {"role": "assistant", "content": "x", "extra": {"actions": [{"command": "ls"}]}},
        ]}))


def test_convert_and_analyze_mains(tmp_path, monkeypatch, capsys):
    data = tmp_path / "data"
    resolved = {"baseline": ["t1"], "search": ["t1", "t2"]}
    for arm, ids in resolved.items():
        write_arm_runs(tmp_path / "runs" / arm, ["t1", "t2", "t3"])
        report = tmp_path / f"{arm}.json"
        report.write_text(json.dumps({"resolved_ids": ids}))
        monkeypatch.setattr(sys, "argv", ["convert.py", "--arm", arm, "--report", str(report),
                                          "--runs", str(tmp_path / "runs" / arm), "--out", str(data)])
        convert.main()
    assert "qwen-search: 3 runs, 2 resolved" in capsys.readouterr().out

    out = tmp_path / "results"
    monkeypatch.setattr(sys, "argv", ["analyze.py", "--data", str(data), "--out", str(out),
                                      "--arms", "qwen-search", "qwen-missing", "--n-boot", "100"])
    analyze.main()
    printed = capsys.readouterr().out
    assert "skip qwen-missing" in printed
    assert "| qwen-search | 3 | 33.3% | 66.7%" in printed
    assert (out / "full_run_verdicts.csv").read_text().startswith("arm,n_tasks")


def test_analyze_main_with_nothing_to_compare(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    (data / "qwen-baseline.jsonl").write_text("")
    monkeypatch.setattr(sys, "argv", ["analyze.py", "--data", str(data), "--arms", "qwen-x"])
    with pytest.raises(SystemExit):
        analyze.main()


def test_compare_requires_shared_tasks():
    with pytest.raises(ValueError):
        analyze.compare({"a": {"outcome": 1, "tokens": 1}}, {"b": {"outcome": 1, "tokens": 1}})


def test_task_order_is_fixed_by_the_seed():
    ids = [f"t{i}" for i in range(50)]
    assert tasks.ordered_tasks(ids, 0) == tasks.ordered_tasks(list(reversed(ids)), 0)
    assert tasks.ordered_tasks(ids, 0) != tasks.ordered_tasks(ids, 1)
    assert sorted(tasks.ordered_tasks(ids, 0)) == sorted(ids)


def test_retry_errors_removes_errored_tasks_from_preds(tmp_path):
    out = tmp_path / "out"
    preds = {}
    for task, status in [("good", "Submitted"), ("bad", "APIConnectionError")]:
        path = out / task / f"{task}.traj.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"instance_id": task, "info": {"exit_status": status}, "messages": []}))
        preds[task] = {"instance_id": task, "model_patch": ""}
    (out / "preds.json").write_text(json.dumps(preds))
    assert run_arm.forget_errored_runs(out) == ["bad"]
    assert set(json.loads((out / "preds.json").read_text())) == {"good"}


def test_retry_errors_also_catches_runs_whose_sandbox_never_started(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    # The runner records an empty patch but saves no trajectory when the environment fails.
    (out / "preds.json").write_text(json.dumps({"lost": {"instance_id": "lost", "model_patch": ""}}))
    assert run_arm.forget_errored_runs(out) == ["lost"]
    assert json.loads((out / "preds.json").read_text()) == {}


class StoppableLocal:
    """A LocalEnvironment that counts stop() calls (built lazily so the import stays local)."""

    @staticmethod
    def make(tmp_path):
        from minisweagent.environments.local import LocalEnvironment

        class Env(LocalEnvironment):
            stopped = 0

            def stop(self):
                self.stopped += 1

        return Env(cwd=str(tmp_path))


class QuietProgress:
    def update_instance_status(self, instance_id, status):
        pass


def test_a_predictor_error_aborts_the_remaining_tasks(tmp_path):
    import threading

    from minisweagent.models.test_models import DeterministicModel
    from shortstop_plugin.agent import PredictorError

    abort = threading.Event()
    agent_class = run_arm.make_progress_agent(abort)
    common = {"progress_manager": QuietProgress(), "system_template": "s", "instance_template": "{{task}}"}
    first_env = StoppableLocal.make(tmp_path)
    first = agent_class(DeterministicModel(outputs=[]), first_env, instance_id="t1", **common)
    first._policy = lambda prefix, predictions: 5.0
    with pytest.raises(PredictorError):
        first.run("x")
    assert abort.is_set() and first_env.stopped == 1

    second_env = StoppableLocal.make(tmp_path)
    second = agent_class(DeterministicModel(outputs=[]), second_env, instance_id="t2", **common)
    with pytest.raises(run_arm.RunAborted):
        second.run("x")
    assert second_env.stopped == 1
    start = run_arm.guard_environment_start(lambda *a: pytest.fail("no new sandbox"), abort)
    with pytest.raises(run_arm.RunAborted):
        start({}, {})


def test_the_sandbox_is_stopped_when_the_agent_cannot_be_built(tmp_path):
    from minisweagent.models.test_models import DeterministicModel

    env = StoppableLocal.make(tmp_path)
    with pytest.raises(ModuleNotFoundError):
        run_arm.make_progress_agent()(
            DeterministicModel(outputs=[]), env, progress_manager=QuietProgress(), instance_id="t1",
            system_template="s", instance_template="{{task}}", predictor="no_such_module.predictor",
        )
    assert env.stopped == 1


def test_a_predictor_that_fails_to_load_stops_the_run_before_any_sandbox(tmp_path, monkeypatch):
    from minisweagent.run.benchmarks import swebench

    monkeypatch.setattr(swebench, "main", lambda **kw: pytest.fail("no task should start"))
    monkeypatch.setattr(swebench, "ProgressTrackingAgent", swebench.ProgressTrackingAgent)
    monkeypatch.setattr(swebench, "get_sb_environment", swebench.get_sb_environment)
    task_file = tmp_path / "tasks.txt"
    task_file.write_text("a__a-1\n")
    with pytest.raises(ModuleNotFoundError):
        run_arm.main(["--arm", "baseline", "--tasks", str(task_file), "-o", str(tmp_path / "out"),
                      "-c", "agent.predictor=no_such_module.predictor"])


def test_run_arm_main_exits_with_an_error_after_a_predictor_failure(tmp_path, monkeypatch):
    from minisweagent.models.test_models import DeterministicModel
    from minisweagent.run.benchmarks import swebench
    from shortstop_plugin.agent import PredictorError

    def fake_main(**kw):
        agent_class = swebench.ProgressTrackingAgent
        env = StoppableLocal.make(tmp_path)

        agent = agent_class(DeterministicModel(outputs=[]), env, progress_manager=QuietProgress(),
                            instance_id="t1", system_template="s", instance_template="{{task}}")
        agent._predictor = lambda prefix: -1.0
        with pytest.raises(PredictorError):
            agent.run("x")

    monkeypatch.setattr(swebench, "main", fake_main)
    monkeypatch.setattr(swebench, "ProgressTrackingAgent", swebench.ProgressTrackingAgent)
    monkeypatch.setattr(swebench, "get_sb_environment", swebench.get_sb_environment)
    task_file = tmp_path / "tasks.txt"
    task_file.write_text("a__a-1\n")
    with pytest.raises(SystemExit, match="predictor or stop policy failed"):
        run_arm.main(["--arm", "baseline", "--tasks", str(task_file), "-o", str(tmp_path / "out")])


def test_retry_errors_reruns_runs_that_lost_their_sandbox_connection(tmp_path):
    out = tmp_path / "out"
    path = out / "t" / "t.traj.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"instance_id": "t", "info": {"exit_status": "Submitted"}, "messages": [
        {"role": "tool", "content": "Cannot connect to host", "extra": {"exception_type": "ClientConnectorError"}},
    ]}))
    (out / "preds.json").write_text(json.dumps({"t": {"instance_id": "t", "model_patch": "x"}}))
    assert run_arm.forget_errored_runs(out) == ["t"]


def test_stop_points_the_arm_at_the_learned_predictor(tmp_path, monkeypatch):
    from minisweagent.run.benchmarks import swebench
    from shortstop_plugin.agent import StoppingAgentConfig

    calls, loaded = {}, {}
    monkeypatch.setattr(swebench, "main", lambda **kw: calls.update(kw))
    monkeypatch.setattr(swebench, "ProgressTrackingAgent", swebench.ProgressTrackingAgent)
    monkeypatch.setattr(swebench, "get_sb_environment", swebench.get_sb_environment)
    monkeypatch.setattr(run_arm, "preload_stop_components", loaded.update)  # no models in the tests
    monkeypatch.setattr(sys, "path", list(sys.path))
    task_file = tmp_path / "tasks.txt"
    task_file.write_text("a__a-1\nb__b-2\n")
    earlier = tmp_path / "baseline.json"
    earlier.write_text('{"a__a-1": 1}')
    out = tmp_path / "run" / "runs" / "search"
    run_arm.main(["--arm", "search", "--tasks", str(task_file), "--slice", "0:2", "-o", str(out),
                  "--stop", "--runtime", str(tmp_path / "models"), "--calibrate-from", str(earlier),
                  "-c", "agent.step_limit=5"])

    agent = StoppingAgentConfig(**{k: v for k, v in loaded["agent"].items()
                                   if k in StoppingAgentConfig.model_fields})
    assert agent.predictor == "plugin_adapter.predictor" and agent.stop_policy == "plugin_adapter.policy"
    assert agent.stop_policy_kwargs == {}  # the policy uses the predictor's session
    assert agent.predictor_kwargs == {
        "runtime": str(tmp_path / "models"), "tasks_file": str(task_file.resolve()), "slice": "0:2",
        "arm": "search", "log": str(tmp_path.resolve() / "run" / "live" / "search.decisions.jsonl"),
        "calibrate_from": str(earlier.resolve()),
    }
    assert agent.seed == 0 and agent.step_limit == 5 and agent.setup_scripts == ["search"]
    # The settings are saved with the runs, and -c overrides still come last.
    assert calls["config_spec"][-2] == str(out / "stopping.yaml") and (out / "stopping.yaml").exists()
    assert calls["config_spec"][-1] == "agent.step_limit=5"
    assert any(p.endswith("predictor") for p in sys.path)


def test_stopping_arms_differ_only_in_their_label_and_log(tmp_path):
    configs = {arm: run_arm.stop_config(arm, tmp_path / "tasks.txt", "0:100", tmp_path / "runs" / arm,
                                        tmp_path / "models", tmp_path / "baseline.json")["agent"]
               for arm in ("baseline", "descriptions")}
    a, b = configs["baseline"]["predictor_kwargs"], configs["descriptions"]["predictor_kwargs"]
    assert {k for k in a if a[k] != b[k]} == {"arm", "log"}  # same tasks, models and calibration


def test_calibration_needs_stop(tmp_path):
    with pytest.raises(SystemExit):
        run_arm.main(["--arm", "baseline", "--calibrate-from", str(tmp_path / "x.json")])
