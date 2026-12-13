"""The runtime's small-batch recipe: a reach floor per batch, and the balanced design's
cross-fitted logit shift and scaled model floor (predictor/crossfit_shift.py), checked against
predictor/worst_case.py, which they are ported from."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import t as student_t

sys.path.insert(0, str(Path(__file__).parent.parent / "coverage"))
sys.path.insert(0, str(Path(__file__).parent.parent / "predictor"))
import crossfit_shift as cs
import export
import plugin_adapter
import worst_case as wc
from balanced import later_step_table
from runtime import Runtime
from test_runtime import fake_run, save_runtime, tiny_runtime


class StepCount:
    """A tracker that only counts the steps it has seen."""

    def __init__(self):
        self.k = 0

    def update(self, step) -> None:
        self.k += 1


class ScriptedRuntime(Runtime):
    """runtime.Runtime answering from fixed arrays: F[i, k] and r[i, k] for task i after k steps."""

    def __init__(self, F, r, meta, names):
        super().__init__([], None, meta, gold={})
        self.F, self.r, self.rows = F, r, {t: i for i, t in enumerate(names)}

    def tracker(self, task_id):
        return StepCount()

    def predict(self, task_id, state):
        i = self.rows[task_id]
        return float(self.F[i, state.k]), float(self.r[i, state.k])


def scripted_agent(rng, n=60, T=6, rate=0.25):
    """An agent weaker than the predictor thinks (it predicts about 0.6, as for every agent):
    predictions drift towards each run's outcome; runs of 2 to T steps; F[i, L_i:] holds the outcome."""
    lengths = rng.integers(2, T + 1, n)
    y = (rng.random(n) < rate).astype(float)
    F = np.empty((n, T + 1))
    for i in range(n):
        walk = np.cumsum(rng.normal(0, 0.1, lengths[i]))
        F[i, : lengths[i]] = np.clip(0.6 + walk + 0.15 * (y[i] - 0.5), 0.02, 0.98)
        F[i, lengths[i]:] = y[i]
    r = np.maximum(1.0, (lengths[:, None] - np.arange(T + 1)[None, :]) * rng.uniform(500, 2000, (n, 1)))
    return F, r, lengths, y


META = {"kappa": 0.5, "floor": 0.05, "block": 20,
        "kappa_by_floor": {"0.05": 0.5, "0.1": 0.7, "0.2": 1.0}}


def scripted_batch(rng, n=60, meta=META, **agent):
    F, r, lengths, y = scripted_agent(rng, n=n, **agent)
    names = [f"t{i}" for i in range(n)]
    return ScriptedRuntime(F, r, dict(meta), names), names, F, lengths, y


def replay(plan, names, F, lengths, y, cost=None):
    """Every run as a harness drives it: ask before each step; a run that is never stopped
    finishes after its last step with its outcome."""
    for i, t in enumerate(names):
        run = plan.start(t)
        for k in range(lengths[i]):
            if not run.should_continue():
                break
            run.observe({"tokens_in": int(cost[i, k]) if cost is not None else 100, "tokens_out": 0})
        else:
            run.finish(y[i])
    return plan


def worst_case_result(plan, names, F, lengths, y, model_scale):
    """The same batch scored with worst_case.py's code: its cross-fit, estimate, later-step noise
    and stratum variance, on the reach probabilities and stop steps the runtime used."""
    n, T = len(names), F.shape[1] - 1
    runs = [plan.runs[t] for t in names]
    real = np.arange(T)[None, :] < lengths[:, None]
    tasks = np.arange(n)[None, :]
    started = np.array([[len(r.reach) > 0 for r in runs]])
    ri, ji = np.nonzero(started)
    used = np.array([np.pad(runs[j].reach, (0, T - len(runs[j].reach)), mode="edge") for j in ji])
    steps = np.array([T if runs[j].finished else len(runs[j].reach) for j in ji])
    done = np.zeros((1, n))
    done[0, ji] = np.where(steps >= T, 1 / used[:, -1], 0.0)
    stratum = np.array([[plan.stratum[t] for t in names]])
    p_used = np.array([[plan.p1[t] for t in names]])
    g0, Gs, shift = wc.crossfit(F, real, y, tasks, ri, ji, done, stratum, wc.Variant(posthoc="shift"))
    e = g0.copy()
    e[ri, ji] = wc.estimates_at(Gs, used, steps)
    omega = np.zeros((1, n))
    omega[ri, ji] = later_step_table(Gs, used)[np.arange(len(ji)), steps]
    total, df = wc.strata_variance(e, g0, started, stratum, omega, p_used, model_scale)
    theta = np.clip(e.mean(), 0, 1)
    half = float(student_t.ppf(0.975, df[0]) * np.sqrt(theta * (1 - theta) / n + total[0] / n**2))
    return float(e.mean()), half, shift[0]


# --- the ported helpers -------------------------------------------------------------------------


def test_helpers_match_worst_case():
    rng = np.random.default_rng(0)
    R, m = 5, 40
    f0, y = rng.uniform(0.01, 0.99, (R, m)), (rng.random((R, m)) < 0.3).astype(float)
    w = np.where(rng.random((R, m)) < 0.4, rng.uniform(1, 20, (R, m)), 0.0)
    a, _ = wc.fit_calibration(f0, y, w, wc.Variant(calib="shift"))
    assert np.array_equal(cs.fit_shift(f0, y, w), a)
    assert np.allclose(cs.fit_shift(f0, y, np.zeros_like(w)), 0.0)  # nothing finished: the prior
    f = rng.uniform(0, 1, (R, m))
    assert np.array_equal(cs.move(f, a[:, None]), wc.move(f, "shift", a[:, None], np.ones((R, 1))))
    stratum = np.repeat(np.arange(4), 10)[None, :].repeat(R, 0)
    started = np.zeros((R, m), dtype=bool)
    started[:, ::3] = True
    est, omega, p1 = rng.normal(0.5, 2, (R, m)), rng.uniform(0, 3, (R, m)), rng.uniform(0.05, 0.4, (R, m))
    for scale in [0.0, 0.61]:
        total, df = wc.strata_variance(est, f0, started, stratum, omega, p1, scale)
        theta = np.clip(est.mean(axis=1), 0, 1)
        var, df2 = cs.floored_variance(est, f0, started, stratum, omega, p1, scale)
        assert np.array_equal(var, theta * (1 - theta) / m + total / m**2) and np.array_equal(df, df2)


@pytest.mark.parametrize("model_scale", [0.0, 0.61])
def test_runtime_result_equals_worst_case(model_scale):
    """On a fixed batch, BalancedPlan.result() with the cross-fitted shift (and the scaled model
    floor) gives worst_case.py's score, interval and shifts."""
    rng = np.random.default_rng(1)
    rt, names, F, lengths, y = scripted_batch(rng, n=60)  # three strata of 20
    plan = replay(rt.plan(names, seed=3, design="balanced", crossfit=True, model_floor=model_scale),
                  names, F, lengths, y)
    res = plan.result()
    score, half, shift = worst_case_result(plan, names, F, lengths, y, model_scale)
    assert abs(res["score"] - score) < 1e-12 and abs(res["half_width"] - half) < 1e-12
    strata = np.array([plan.stratum[t] for t in names])
    assert np.allclose(res["crossfit_shift"], [shift[strata == h][0] for h in range(3)], atol=0)
    assert min(res["crossfit_shift"]) < -0.3  # the agent is weaker than predicted: shifted down
    plain = np.mean([plan.runs[t].estimate() for t in names])
    assert abs(res["uncalibrated_score"] - plain) < 1e-12
    assert res["crossfit"] and res["model_floor"] == model_scale


def test_model_floor_only_widens():
    rng = np.random.default_rng(2)
    rt, names, F, lengths, y = scripted_batch(rng, n=60)
    results = {}
    for crossfit in [False, True]:
        for c in [0.0, 0.61, 5.0]:
            plan = replay(rt.plan(names, seed=4, design="balanced", crossfit=crossfit, model_floor=c),
                          names, F, lengths, y)
            results[crossfit, c] = plan.result()
    for crossfit in [False, True]:
        scores = {results[crossfit, c]["score"] for c in [0.0, 0.61, 5.0]}
        assert max(scores) - min(scores) < 1e-12  # the floor never moves the score
        halves = [results[crossfit, c]["half_width"] for c in [0.0, 0.61, 5.0]]
        assert halves[0] <= halves[1] + 1e-15 <= halves[2] + 2e-15
        assert halves[2] > halves[0]  # a large floor binds
    assert results[False, 0.0]["score"] != results[True, 0.0]["score"]  # the shift does
    plan = replay(rt.plan(names, seed=4, design="balanced", model_floor=True), names, F, lengths, y)
    assert plan.result()["model_floor"] == cs.MODEL_SCALE


def test_cross_fitted_score_stays_unbiased():
    """The score's mean over many batches is the agent's rate on the tasks, as the estimate as it
    is (each stratum's shift comes from other strata's lotteries; coverage/THEORY.md, Lemma 1)."""
    rng = np.random.default_rng(3)
    rt, names, F, lengths, y = scripted_batch(rng, n=60, rate=0.2)
    rt.meta["kappa"] = 1.0  # more runs start: a sharper test for the same number of batches
    scores, plain, shifts = [], [], []
    for seed in range(400):
        res = replay(rt.plan(names, seed=seed, design="balanced", crossfit=True), names, F, lengths, y).result()
        scores.append(res["score"])
        plain.append(res["uncalibrated_score"])
        shifts.append(np.mean(res["crossfit_shift"]))
    for s in (scores, plain):
        assert abs(np.mean(s) - y.mean()) < 4 * np.std(s) / np.sqrt(len(s))
    assert np.mean(shifts) < -0.3  # the calibration did move the predictions


def test_crossfit_with_one_stratum_changes_nothing():
    rng = np.random.default_rng(4)
    rt, names, F, lengths, y = scripted_batch(rng, n=30)  # 30 tasks < 2 blocks of 20: one stratum
    res = replay(rt.plan(names, seed=0, design="balanced", crossfit=True), names, F, lengths, y).result()
    assert res["crossfit_shift"] == [0.0] and abs(res["score"] - res["uncalibrated_score"]) < 1e-12


# --- the floor, per batch ------------------------------------------------------------------------


def test_floor_per_batch_uses_its_tuned_kappa():
    rng = np.random.default_rng(5)
    rt, names, F, lengths, y = scripted_batch(rng, n=40)
    default = rt.plan(names, seed=0)
    assert (default.floor, default.kappa) == (0.05, 0.5)  # as before: meta.json's
    for t in names:  # the plan's policy is the runtime's, at meta.json's floor and kappa
        f, r = default.step0[t]
        assert default.p1[t] == rt.target(f, r / default.scale)
    for design in ["standard", "balanced"]:
        plan = replay(rt.plan(names, seed=0, design=design, floor=0.1), names, F, lengths, y)
        assert plan.kappa == 0.7
        assert all(p >= 0.1 for r in plan.runs.values() for p in r.reach)
        res = plan.result()
        assert (res["floor"], res["kappa"]) == (0.1, 0.7)
    with pytest.raises(ValueError, match="no kappa tuned for floor 0.3"):
        rt.plan(names, floor=0.3)
    assert rt.plan(names, floor=0.3, kappa=0.9).kappa == 0.9
    with pytest.raises(ValueError):
        rt.plan(names, floor=0.0, kappa=0.9)


def test_floor_rule_by_batch_size():
    rng = np.random.default_rng(6)
    rt, names, *_ = scripted_batch(rng, n=200)
    rt.meta["floor_rule"] = [[150, 0.1], [50, 0.2]]  # any order
    assert [rt.floor_for(n) for n in [10, 50, 51, 150, 151]] == [0.2, 0.2, 0.1, 0.1, 0.05]
    assert rt.plan(names[:50], floor="auto").floor == 0.2
    assert rt.plan(names[:100], floor="auto").floor == 0.1
    assert rt.plan(names, floor="auto").floor == 0.05
    assert rt.plan(names[:50]).floor == 0.05  # the rule applies only when asked for


def test_recipe_needs_the_balanced_design():
    rng = np.random.default_rng(7)
    rt, names, *_ = scripted_batch(rng, n=40)
    for design in ["standard", "balanced-unproven"]:
        with pytest.raises(ValueError, match="balanced"):
            rt.plan(names, design=design, crossfit=True)
        with pytest.raises(ValueError, match="balanced"):
            rt.plan(names, design=design, model_floor=0.61)


# --- export.py and the plug-in path ----------------------------------------------------------------


def test_export_derives_a_runtime_at_another_floor(tmp_path):
    source = save_runtime(tiny_runtime(), tmp_path / "all", [])
    settings = export.floor_settings(0.1, "50:0.2,150:0.1")
    out = export.derive_runtime(source, tmp_path / export.floor_folder_name("all", settings), settings)
    assert out.name == "all_floor0.1"
    meta = json.loads((out / "meta.json").read_text())
    assert (meta["floor"], round(meta["kappa"], 4)) == (0.1, 0.6004)
    assert {k: round(v, 4) for k, v in meta["kappa_by_floor"].items()} == {"0.05": 0.3872, "0.1": 0.6004,
                                                                           "0.2": 1.0777}
    assert meta["floor_rule"] == [[50, 0.2], [150, 0.1]]
    assert meta["block"] == 4 and meta["derived_from"] == str(source)  # the rest is the source's
    rt = Runtime.load(out)
    assert rt.plan(["t0", "t1"]).floor == 0.1 and rt.plan(["t0"], floor=0.05).kappa == pytest.approx(0.3872, abs=1e-4)
    with pytest.raises(SystemExit, match="exists"):
        export.derive_runtime(source, out, settings)  # never written over
    with pytest.raises(SystemExit, match="no kappa for floor 0.3"):
        export.floor_settings(0.3)
    agent = "20250803_mini-v1.0.0_qwen2-5-coder-32b-instruct"  # its kappa, tuned without it, differs
    assert export.floor_settings(0.2, exclude=agent)["kappa"] == pytest.approx(0.9311, abs=1e-4)


def test_plugin_session_at_another_floor():
    """The plug-in's session (standard design) takes the floor and kappa from meta.json, as a
    runtime derived with `export.py runtime --floor` has them, for every step alike."""
    rt = tiny_runtime(kappa=0.3)
    rt.meta["floor"] = 0.2
    session = plugin_adapter.LiveSession(rt, ["t0", "t1"])
    assert (session.plan.floor, session.plan.kappa) == (0.2, 0.3)
    for task in ["t0", "t1"]:
        steps, predictions, reach = fake_run(task, 3, 1), [], 1.0
        for k in range(3):
            predictions.append(session.predict(steps[:k], task_id=task))
            reach *= session.continue_probability(steps[:k], predictions, task_id=task)
            assert reach >= 0.2 - 1e-12
        assert session._runs[task].reach[0] == session.plan.p1[task]
