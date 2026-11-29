"""The OpenHands-trained predictor's data handling: the test set must be Vedanti's, no test task may
reach training, and folds must keep tasks and repositories together (predictor/openhands_predictor.py)."""

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "coverage"))
sys.path.insert(0, str(ROOT / "predictor"))

import openhands_predictor as oh

REPOS = ["alpha__one", "beta__two", "gamma__three", "delta__four", "eps__five", "zeta__six"]


def step_line(task_id: str, step: int, outcome: int) -> str:
    return json.dumps({"task_id": task_id, "agent": "nebius_openhands_qwen3-coder-480b", "step": step,
                       "tokens_in": 100 * step, "tokens_out": 10, "action": "ls", "observation": "",
                       "outcome": outcome}) + "\n"


def converted_file(path: Path, rng) -> list[list[str]]:
    """Runs in an interleaved order, as the converter writes them: each task's run numbers count
    up in file order. Returns the lines of each run, in file order."""
    tasks = [f"{r}-{n}" for r in REPOS for n in range(1, 5)]
    order = rng.permutation(np.repeat(tasks, 3))
    seen: dict[str, int] = {}
    runs = []
    for task in order:
        n = seen.get(task, 0)
        seen[task] = n + 1
        outcome = int(rng.random() < 0.5)
        runs.append([step_line(f"{task}@{n}", s, outcome) for s in range(1, int(rng.integers(1, 4)) + 1)])
    with gzip.open(path, "wt") as f:
        f.writelines(line for run in runs for line in run)
    return runs


def test_the_test_set_is_vedantis(tmp_path):
    """The copied file is the first runs line for line, and the chosen tasks are those her
    one_run_per_task() picks from it."""
    from openhands_check import one_run_per_task

    from shortstop import load_trajectories

    runs = converted_file(tmp_path / "all.jsonl.gz", np.random.default_rng(0))
    eval_file = tmp_path / "not_yet_made" / "eval.jsonl.gz"  # its folder is created
    first = oh.write_eval_runs(tmp_path / "all.jsonl.gz", eval_file, 30)
    with gzip.open(eval_file, "rt") as f:
        assert f.readlines() == [line for run in runs[:30] for line in run]
    chosen = oh.test_tasks(first, batch=4, batches=2)
    picked = one_run_per_task(load_trajectories(eval_file), 4, 2)
    assert chosen == sorted({task for task, _ in picked})
    outcome_of = {json.loads(r[0])["task_id"]: json.loads(r[0])["outcome"] for r in runs[:30]}
    for task in chosen:  # each task's lowest run number and its outcome: what her batch rates average
        run, outcome = first[task]
        assert run == min(int(t.split("@")[1]) for t in outcome_of if t.split("@")[0] == task)
        assert outcome == outcome_of[f"{task}@{run}"]
    with pytest.raises(SystemExit):
        oh.write_eval_runs(tmp_path / "all.jsonl.gz", tmp_path / "short.jsonl.gz", 10_000)


def feature_rows(rng, runs_per_task: int = 3) -> pd.DataFrame:
    rows = []
    for repo in REPOS:
        for n in range(1, 5):
            for run in range(runs_per_task):
                outcome = int(rng.random() < 0.5)
                for k in range(int(rng.integers(1, 4))):
                    rows.append({"task_id": f"{repo}-{n}@{run}", "agent": "nebius_openhands_qwen3-coder-480b",
                                 "k": k, "next_cost": 10.0, "outcome": outcome, "edits": float(k)})
    return pd.DataFrame(rows)


def test_no_test_task_reaches_training_and_folds_hold_whole_repositories():
    feats = feature_rows(np.random.default_rng(1))
    test = {"alpha__one-1", "alpha__one-2", "beta__two-3"}
    rows, _ = oh.training_rows(feats, test, k=3)
    task = rows["task_id"].map(oh.base_task)
    assert not set(task) & test
    assert len(rows) == (~feats["task_id"].map(oh.base_task).isin(test)).sum()  # nothing else dropped
    assert (rows.groupby(task)["agent"].nunique() == 1).all()  # a task's runs share a fold
    assert (rows.groupby(task.map(oh.repo_of))["agent"].nunique() == 1).all()  # so do a repository's tasks
    assert set(rows["agent"]) <= {oh.FOLD_AGENT.format(i) for i in (1, 2, 3)}
    assert (rows["source"] == "nebius_openhands_qwen3-coder-480b").all()
    oh.check_split(rows, test)
    leaked = pd.concat([rows, feats[feats["task_id"] == "alpha__one-1@0"].assign(source="nebius", agent="x")])
    with pytest.raises(AssertionError, match="test tasks"):
        oh.check_split(leaked, test)
    split = rows.copy()
    split.loc[split["task_id"] == split["task_id"].iloc[0], "agent"] = "openhands-fold-9"
    with pytest.raises(AssertionError, match="two folds"):
        oh.check_split(split, test)


def test_folds_are_deterministic_and_balanced():
    tasks = pd.DataFrame({"task": [f"{r}-{n}" for r in REPOS for n in range(3)], "runs": 10})
    tasks["repo"] = tasks["task"].map(oh.repo_of)
    a, b = oh.assign_folds(tasks, 3), oh.assign_folds(tasks.sample(frac=1, random_state=0), 3)
    assert a.equals(b.sort_index())
    assert tasks.groupby(a)["runs"].sum().tolist() == [60, 60, 60]


def test_repository_names():
    assert oh.repo_of("0b01001001__spectree-64") == "0b01001001__spectree"
    assert oh.repo_of("HIPS__autograd_ac044f0d_func_pm_ctrl_invert_if__y2bsup8i") == "HIPS__autograd"
    assert oh.repo_of("owner__my-repo-12") == "owner__my-repo"


def test_coderforge_ablation_rows(tmp_path):
    feats = pd.DataFrame({
        "task_id": ["alpha__one-1@0", "alpha__one-2@0", "new__repo-7@1", "HIPS__autograd_ac044f0d_func_pm_x@0",
                    "qingyangwu_aiohttp_final_006fbe@0"],
        "agent": ["coderforge_SWE_Rebench", "coderforge_SWE_Rebench", "coderforge_SWE_Rebench",
                  "coderforge_SWE_Smith", "coderforge_R2E_Gym"],
        "k": 0, "next_cost": 1.0, "outcome": 1})
    table = pd.DataFrame({"task": ["alpha__one-3"], "repo": ["alpha__one"], "fold": [2]})
    feats.to_pickle(tmp_path / "cf.pkl")
    cf = oh.coderforge_rows(tmp_path / "cf.pkl", {"alpha__one-1"}, table, k=3)
    assert list(cf["task_id"]) == ["cf:alpha__one-2@0", "cf:new__repo-7@1", "cf:HIPS__autograd_ac044f0d_func_pm_x@0"]
    assert cf["agent"].iloc[0] == "openhands-fold-2"  # the fold of its repository's Nebius tasks
    assert set(cf["source"]) == {"coderforge_SWE_Rebench", "coderforge_SWE_Smith"}  # no R2E-Gym


def test_first_runs_and_batches():
    pred = pd.DataFrame({"agent": "f1", "task_id": ["a-1@2", "a-1@0", "a-1@0", "b-1@1", "c-1@0"], "k": [0, 0, 1, 0, 0],
                         "f": 0.5, "outcome": 1})
    assert sorted(oh.first_runs(pred)["task_id"].unique()) == ["a-1@0", "b-1@1", "c-1@0"]
    b = oh.batches_of(pred, batch=2)
    assert sorted(b["agent"].unique()) == ["f1-batch-0"] and sorted(b["task_id"].unique()) == ["a-1@0", "b-1@1"]


def test_variance_profile():
    """Run 1: f = 0.5, 0.5 then Y = 1: increments 0 and 0.5. Run 2: f = 0.2, 0.6, 0.6 then Y = 1:
    increments 0.4, 0 and 0.4. Squared: 0, 0.25 | 0.16, 0, 0.16; total 0.57."""
    pred = pd.DataFrame({"agent": "a", "task_id": ["r1", "r1", "r2", "r2", "r2"], "k": [0, 1, 0, 1, 2],
                         "f": [0.5, 0.5, 0.2, 0.6, 0.6], "outcome": 1})
    p = oh.variance_profile(pred)
    assert p["runs"] == 2
    assert p["share_last_1"] == pytest.approx((0.25 + 0.16) / 0.57)
    assert p["share_last_2"] == pytest.approx((0.25 + 0.16) / 0.57)
    # by t / T: r2's first increment (0.16) at 1/3, r1's first (0) at 1/2, r2's second (0) at 2/3
    assert p["share_before_0.5"] == pytest.approx(0.16 / 0.57)
    assert p["share_before_0.75"] == pytest.approx(0.16 / 0.57)
    assert p["share_before_0.9"] == pytest.approx(0.16 / 0.57)


def test_feature_group_without_the_task_rate():
    from train_lgbm import GROUPS

    assert "task_rate" not in GROUPS["gold_notask"]
    assert GROUPS["gold_notask"] == [c for c in GROUPS["gold"] if c != "task_rate"]


def test_cost_model_trains_with_a_few_agents():
    from cost_aware import fit_reg

    rng = np.random.default_rng(0)
    d = pd.DataFrame({"agent": np.repeat([f"openhands-fold-{i}" for i in range(1, 5)], 300),
                      "x": rng.normal(size=1200)})
    d["y"] = 2 * d["x"] + rng.normal(scale=0.1, size=len(d))
    model = fit_reg(d, ["x"], "y")
    assert np.corrcoef(model.predict(d[["x"]]), d["y"])[0, 1] > 0.8
    with pytest.raises(ValueError, match="at least two"):
        fit_reg(d[d["agent"] == "openhands-fold-1"], ["x"], "y")


def test_runtime_tables_without_task_features():
    from export import task_tables

    d = pd.DataFrame({"k": [0, 1, 0], "outcome": [1.0, 1.0, 0.0]})
    t = task_tables(pd.DataFrame(), [], None, d)
    assert t == {"task_rate": {}, "default_task_rate": 0.5, "task_cost": {}, "default_task_cost": 0.0,
                 "task_features": False}


def test_export_and_load_an_openhands_runtime(tmp_path, monkeypatch):
    """export.py with the OpenHands options writes a runtime that loads and predicts, without the
    task features, with the given kappa and gold tables."""
    from export import export_runtime
    from runtime import Runtime
    from train_lgbm import GROUPS

    rng = np.random.default_rng(0)
    rows = []
    for fold in range(1, 5):
        for t in range(40):
            for run in range(2):
                y = float(rng.random() < 0.5)
                for k in range(int(rng.integers(2, 5))):
                    row = {c: float(rng.normal()) for c in GROUPS["gold_notask"]}
                    row.update(k=float(k), agent=f"openhands-fold-{fold}", task_id=f"own__repo{fold}-{t}@{run}",
                               next_cost=100.0, outcome=y, source="nebius")
                    rows.append(row)
    pd.DataFrame(rows).to_pickle(tmp_path / "features.pkl")
    pd.DataFrame({"instance_id": ["own__repo1-0"], "repo": ["own/repo1"], "patch": ["diff --git a/x.py b/x.py\n+a\n"],
                  "test_patch": [""], "FAIL_TO_PASS": ['["test_one_thing"]']}).to_parquet(tmp_path / "gold.parquet")
    pd.DataFrame({"agent": [f"openhands-fold-{i}" for i in range(1, 5)], "rule": "+ predicted cost",
                  "kappa": 0.2}).to_csv(tmp_path / "kappas.csv", index=False)
    monkeypatch.chdir(tmp_path)  # export.py writes under data/predictor/runtime/ in the working directory
    export_runtime(None, features=tmp_path / "features.pkl", name="oh_test", gold_meta=[str(tmp_path / "gold.parquet")],
                   kappas=tmp_path / "kappas.csv", task_features=False, all_tasks=True)
    rt = Runtime.load(tmp_path / "data" / "predictor" / "runtime" / "oh_test")
    assert rt.meta["task_features"] is False and rt.meta["task_rate"] == {}
    assert "task_rate" not in rt.meta["success_features"] and "task_cost" not in rt.meta["cost_features"]
    assert rt.meta["kappa"] == 0.2 and rt.meta["training_agents"] == [f"openhands-fold-{i}" for i in range(1, 5)]
    assert rt.gold["own__repo1-0"]["gold_lines"] == 1
    f, r = rt.predict("own__repo1-0", rt.tracker("own__repo1-0"))
    assert 0 < f < 1 and r >= 1


def test_openhands_check_defaults_are_vedantis():
    from openhands_check import RESULTS, parse_args

    a = parse_args([])
    assert (a.runtime, a.name, a.kappas) == (Path("data/predictor/runtime/all"), "openhands", RESULTS / "cost_aware.csv")
    b = parse_args(["--runtime", "data/predictor/runtime/openhands", "--name", "openhands_trained"])
    assert (b.runtime, b.name) == (Path("data/predictor/runtime/openhands"), "openhands_trained")
