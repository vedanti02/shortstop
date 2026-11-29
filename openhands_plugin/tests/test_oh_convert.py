"""Saved runs to the shared files (no OpenHands needed)."""

import json

from shortstop_openhands.convert import convert_run, convert_runs, load_report, main, write_runs

from shortstop import load_trajectories, rr_estimate

STEP = {"tokens_in": 100, "tokens_out": 10, "action": "```bash\nls\n```", "observation": "a.py"}


def saved(task, exit_status="Finished", n_steps=2, stopped=False, draws=None):
    draws = n_steps + int(stopped) if draws is None else draws
    record = {"s": draws - int(stopped), "steps_run": n_steps, "stopped_early": stopped,
              "predictions": [0.5] * draws, "continue_probs": [0.9] * draws, "seed": 0}
    return {"instance_id": task, "exit_status": exit_status, "shortstop": record, "steps": [STEP] * n_steps}


def write_saved(folder, *runs):
    folder.mkdir(parents=True, exist_ok=True)
    for run in runs:
        (folder / f"{run['instance_id']}.shortstop.json").write_text(json.dumps(run))


def test_a_finished_run_gets_its_graded_outcome():
    records, stop, error = convert_run(saved("t1"), {"t1"}, "openhands")
    assert error is None and [r["outcome"] for r in records] == [1, 1]
    assert [r["step"] for r in records] == [1, 2] and records[0]["agent"] == "openhands"
    assert stop["exit_status"] == "Finished" and stop["s"] == 2
    assert [r["outcome"] for r in convert_run(saved("t2"), {"t1"}, "openhands")[0]] == [0, 0]


def test_a_run_stopped_early_has_outcome_minus_one_even_when_unscored():
    run = saved("t1", exit_status="EarlyStopped", n_steps=2, stopped=True)
    records, stop, error = convert_run(run, set(), "openhands", scored=set())
    assert error is None and [r["outcome"] for r in records] == [-1, -1]
    assert stop["stopped_early"] and stop["exit_status"] == "EarlyStopped"
    rr_estimate(stop["predictions"][: stop["s"] + 1], stop["continue_probs"], stop["s"])


def test_a_run_stopped_before_its_first_step_keeps_one_empty_row():
    run = saved("t1", exit_status="EarlyStopped", n_steps=0, stopped=True)
    records, stop, _ = convert_run(run, set(), "openhands")
    assert len(records) == 1 and records[0]["step"] == 1 and records[0]["outcome"] == -1
    assert records[0]["tokens_in"] == 0 and stop["s"] == 0


def test_errors_and_unscored_runs_are_left_out_with_the_reason(tmp_path):
    write_saved(tmp_path / "runs", saved("ok"), saved("limit", exit_status="MaxIterationsReached"),
                saved("crashed", exit_status="APIConnectionError"), saved("paused", exit_status="Paused"),
                saved("ungraded"), saved("stopped", exit_status="EarlyStopped", stopped=True))
    records, stops, errors = convert_runs(tmp_path / "runs", {"ok"}, "openhands",
                                          scored={"ok", "limit", "crashed"})
    assert sorted(stops) == ["limit", "ok", "stopped"]
    assert errors == {"crashed": "APIConnectionError", "paused": "Paused", "ungraded": "NotScored"}
    assert {r["task_id"]: r["outcome"] for r in records} == {"ok": 1, "limit": 0, "stopped": -1}


def test_report_formats(tmp_path):
    harness = tmp_path / "harness.json"
    harness.write_text(json.dumps({"resolved_ids": ["a"], "unresolved_ids": ["b"], "empty_patch_ids": ["c"]}))
    assert load_report(harness) == ({"a"}, {"a", "b", "c"})
    only_resolved = tmp_path / "resolved.json"
    only_resolved.write_text(json.dumps({"resolved_ids": ["a"]}))
    assert load_report(only_resolved) == ({"a"}, None)
    per_task = tmp_path / "per_task.json"
    per_task.write_text(json.dumps({"a": {"resolved": True}, "b": {"resolved": False}, "c": {"error": "x"}}))
    assert load_report(per_task) == ({"a"}, {"a", "b"})


def test_the_written_files_load_as_shared_trajectories(tmp_path, capsys):
    write_saved(tmp_path / "runs", saved("t1"), saved("t2", exit_status="EarlyStopped", n_steps=1, stopped=True),
                saved("t3", exit_status="RuntimeError"))
    report = tmp_path / "report.json"
    report.write_text(json.dumps({"resolved_ids": ["t1"], "unresolved_ids": []}))
    main(["--runs", str(tmp_path / "runs"), "--report", str(report), "--agent", "openhands-a",
          "--out", str(tmp_path / "out")])
    assert "2 runs, 1 resolved, 3 steps" in capsys.readouterr().out
    runs = load_trajectories(tmp_path / "out" / "openhands-a.jsonl")
    assert {task: [s.outcome for s in steps] for (task, _), steps in runs.items()} == {"t1": [1, 1], "t2": [-1]}
    stops = json.loads((tmp_path / "out" / "openhands-a.stops.json").read_text())
    assert sorted(stops) == ["t1", "t2"] and stops["t2"]["stopped_early"] is True
    assert json.loads((tmp_path / "out" / "openhands-a.errors.json").read_text()) == {"t3": "RuntimeError"}


def test_agent_names_with_a_slash_make_valid_file_names(tmp_path):
    path = write_runs([], {}, tmp_path, "org/model")
    assert path.name == "org_model.jsonl"
