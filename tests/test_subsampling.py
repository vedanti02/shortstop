"""The task-subsampling baseline in coverage/experiments.py."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "coverage"))
import experiments


def test_task_subsampling_is_valid_and_costs_what_full_runs_cost():
    rng = np.random.default_rng(0)
    n, steps = 400, 6
    y = (rng.random(n) < 0.4).astype(float)
    F = np.concatenate([np.full((n, steps), 0.5), y[:, None]], axis=1)  # the predictions do not matter
    cost = rng.integers(100, 1000, (n, steps)).astype(float)
    methods = {name: m for name, m in experiments.METHODS.items() if name.startswith("task subsampling")}
    rows = experiments.evaluate_agent(F, cost, 4000, np.random.default_rng(1), methods=methods)
    assert [r["method"] for r in rows] == [f"task subsampling q={q}" for q in (0.1, 0.2, 0.5)]
    for row, q in zip(rows, (0.1, 0.2, 0.5)):
        assert row["kind"] == "subsample" and abs(row["cost_fraction"] - q) < 1e-12
        assert abs(row["relative_compute"] - 1) < 1e-12  # the same width costs exactly full runs
        assert 0.92 < row["coverage"] < 0.97 and abs(row["bias"]) < 0.005
    # a fifth of the tasks gives an interval sqrt(5) times as wide as half of them would at 2.5x
    assert abs(rows[1]["ci_half_width"] / rows[2]["ci_half_width"] - np.sqrt(0.5 / 0.2)) < 0.03


def test_the_baseline_leaves_the_other_methods_random_numbers_alone():
    names = list(experiments.METHODS)
    first = next(i for i, name in enumerate(names) if name.startswith("task subsampling"))
    assert all(name.startswith("task subsampling") for name in names[first:])  # kept last
    # and it draws no random numbers, so the agents after it see the same stream either way
    rng = np.random.default_rng(0)
    F = np.concatenate([rng.random((50, 4)), (rng.random((50, 1)) < 0.5)], axis=1)
    cost = rng.integers(1, 10, (50, 4)).astype(float)
    base = {name: experiments.METHODS[name] for name in ["full runs", "tracking kappa=0.5"]}
    subsampling = {name: m for name, m in experiments.METHODS.items() if name.startswith("task subsampling")}
    without, with_it = np.random.default_rng(1), np.random.default_rng(1)
    experiments.evaluate_agent(F, cost, 100, without, methods=base)
    experiments.evaluate_agent(F, cost, 100, with_it, methods={**base, **subsampling})
    assert without.random() == with_it.random()


def test_only_refuses_a_results_file_that_does_not_exist(tmp_path, monkeypatch):
    out = Path(experiments.__file__).parent / "results" / "results_loao_no_such_tag.csv"
    monkeypatch.setattr(sys, "argv", ["experiments.py", "--data", str(tmp_path), "--tag", "_no_such_tag",
                                      "--only", "task subsampling"])
    with pytest.raises(SystemExit, match="does not exist yet"):
        experiments.main()
    assert not out.exists()  # and no empty file is left behind
