import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit, logit

sys.path.insert(0, str(Path(__file__).parent.parent / "coverage"))
sys.path.insert(0, str(Path(__file__).parent.parent / "predictor"))
import stopping
import worst_case as wc
from balanced import equal_chance_uniforms, proven_variance


def random_agent(rng, n=40, T=5):
    """A synthetic agent: predictions drift towards each run's 0/1 outcome, runs of 2 to T steps,
    and an over-optimistic predictor (the agent is weaker than the predictions say)."""
    lengths = rng.integers(2, T + 1, n)
    y = (rng.random(n) < 0.25).astype(float)
    F = np.empty((n, T + 1))
    cost = np.zeros((n, T))
    for i in range(n):
        walk = np.cumsum(rng.normal(0, 0.12, lengths[i]))
        f = np.clip(0.6 + walk + 0.1 * (y[i] - 0.5), 0.02, 0.98)
        F[i, : lengths[i]] = f
        F[i, lengths[i]:] = y[i]
        cost[i, : lengths[i]] = rng.uniform(1, 5, lengths[i])
    r_rel = np.ones_like(cost)
    return F, cost, r_rel, lengths


def stop_probabilities(reach):
    """P(stop after step s) for s = 0..T, from the reach probabilities P_1..P_T."""
    n = len(reach)
    p = np.concatenate([np.ones((n, 1)), reach, np.zeros((n, 1))], axis=1)
    return p[:, :-1] - p[:, 1:]


def test_run_variance_table_is_unbiased_for_the_exact_variance():
    rng = np.random.default_rng(0)
    F, cost, _, _ = random_agent(rng, n=30, T=6)
    reach = np.minimum.accumulate(rng.uniform(0.05, 1.0, cost.shape), axis=1)
    table = wc.run_variance_table(F, reach)
    expected = (stop_probabilities(reach) * table).sum(axis=1)
    exact, _ = stopping.exact_moments(F, cost, reach)
    assert np.allclose(expected, exact, atol=1e-10)


def test_one_phase_matches_the_proven_variance():
    rng = np.random.default_rng(1)
    R, n, T = 30, 120, 5
    F, cost, r_rel, _ = random_agent(rng, n=n, T=T)
    idx = rng.integers(0, n, (R, n))
    G = F[idx]
    reach = wc.policy_reach(G, cost[idx], r_rel[idx], 0.4, 0.05)
    est, steps, omega, stratum, used = wc.balanced_phase(G, reach, G[..., 0], 50, rng, 0.05)
    total, df = wc.strata_variance(est, G[..., 0], steps >= 1, stratum, omega, used[..., 0])
    theta = np.clip(est.mean(axis=1), 0, 1)
    ref, ref_df = proven_variance(est, G[..., 0], steps >= 1, stratum, omega, n)
    assert np.allclose(theta * (1 - theta) / n + total / n**2, ref)
    assert np.allclose(df, ref_df)


def test_the_model_floor_only_widens():
    rng = np.random.default_rng(2)
    R, n = 20, 100
    F, cost, r_rel, _ = random_agent(rng, n=n)
    idx = rng.integers(0, n, (R, n))
    G = F[idx]
    reach = wc.policy_reach(G, cost[idx], r_rel[idx], 0.3, 0.05)
    est, steps, omega, stratum, used = wc.balanced_phase(G, reach, G[..., 0], 50, rng, 0.05)
    plain, _ = wc.strata_variance(est, G[..., 0], steps >= 1, stratum, omega, used[..., 0])
    floored, _ = wc.strata_variance(est, G[..., 0], steps >= 1, stratum, omega, used[..., 0], 0.6)
    assert np.all(floored >= plain)


def test_calibration_leaves_the_outcome_alone_and_identity_is_identity():
    rng = np.random.default_rng(3)
    F, _, _, lengths = random_agent(rng, n=25)
    T = F.shape[1] - 1
    real = np.arange(T)[None, :] < lengths[:, None]
    zeros, ones = np.zeros(len(F)), np.ones(len(F))
    same = F.copy()
    same[:, :T] = np.where(real, np.clip(F[:, :T], wc.LO, wc.HI), F[:, :T])
    assert np.allclose(wc.calibrated(F, real, "shift", zeros, ones), same)
    assert np.allclose(wc.calibrated(F, real, "scale", ones, ones), same)
    moved = wc.calibrated(F, real, "shift", np.full(len(F), -2.0), ones)
    padded = ~np.concatenate([real, np.zeros((len(F), 1), bool)], axis=1)
    assert np.array_equal(moved[padded], F[padded])  # outcomes untouched
    assert np.all(moved[:, :T][real] < F[:, :T][real])


def test_fit_calibration_recovers_a_known_shift_with_weights():
    rng = np.random.default_rng(4)
    R, m, true_shift = 3, 4000, -1.5
    f0 = rng.uniform(0.2, 0.9, (R, m))
    y = (rng.random((R, m)) < expit(logit(f0) + true_shift)).astype(float)
    finish = np.clip(0.1 + 0.8 * f0 * (1 - f0) * 4, 0.05, 1.0)  # uncertain runs finish more often
    done = rng.random((R, m)) < finish
    w = np.where(done, 1 / finish, 0.0)
    a, b = wc.fit_calibration(f0, y, w, wc.Variant(calib="shift"))
    assert np.allclose(a, true_shift, atol=0.15) and np.all(b == 1)
    lam, _ = wc.fit_calibration(f0, y, w, wc.Variant(calib="scale"))
    assert np.all((lam > 0) & (lam < 1))
    _, b2 = wc.fit_calibration(f0, y, w, wc.Variant(calib="line"))
    assert np.all((b2 >= 0) & (b2 <= 1))


def test_no_finished_runs_keeps_the_prior():
    f0 = np.full((2, 10), 0.5)
    a, b = wc.fit_calibration(f0, np.zeros_like(f0), np.zeros_like(f0), wc.Variant(calib="line"))
    assert np.allclose(a, 0) and np.allclose(b, 1)


@pytest.mark.parametrize("name", ["phased", "phased, safe", "sequential"])
def test_learning_between_phases_keeps_the_estimate_unbiased(monkeypatch, name):
    """The calibration is refitted from earlier phases' finished runs; every run's estimate must
    stay unbiased for its own outcome, so the error against the replicate's own tasks averages to
    0."""
    variants = {
        "phased": wc.Variant(phases=(10, 10), calib="shift", sd_shift=4.0),
        "phased, safe": wc.Variant(phases=(10, 10), calib="line", first="safe", q=0.3),
        "sequential": wc.Variant(design="independent", phases=(5,) * 7, calib="shift",
                                 intervals=("naive",)),
    }
    monkeypatch.setitem(wc.VARIANTS, name, variants[name])
    rng = np.random.default_rng(5)
    arrays = random_agent(rng, n=40, T=5)
    rows = wc.simulate(({"agent": "synthetic"}, arrays, name, 0.4, 6000, [5, 1]))
    r = rows[0]
    assert abs(r["calib_after_first_phase"]) > 0.05  # something was learned
    assert abs(r["design_bias"]) < 4 * r["design_bias_se"]
    assert abs(r["bias"]) < 4 * r["bias_se"]


@pytest.mark.parametrize("name", ["balanced, shift", "balanced, line", "one-shot, shift",
                                  "independent, shift"])
def test_a_cross_fitted_estimate_stays_unbiased(monkeypatch, name):
    """The estimate's predictor is calibrated after the batch on the other strata (or the other
    positions, under independent draws); each run's own lottery stays out of its calibration."""
    variants = {
        "balanced, shift": wc.Variant(posthoc="shift", sd_shift=4.0),
        "balanced, line": wc.Variant(posthoc="line"),
        "one-shot, shift": wc.Variant(decide="one-shot", posthoc="shift", sd_shift=4.0),
        "independent, shift": wc.Variant(design="independent", posthoc="shift",
                                         intervals=("naive",)),
    }
    monkeypatch.setitem(wc.VARIANTS, name, variants[name])
    rng = np.random.default_rng(7)
    arrays = random_agent(rng, n=150, T=5)  # three strata of 50
    r = wc.simulate(({"agent": "synthetic"}, arrays, name, 0.4, 4000, [7, 1]))[0]
    assert abs(r["posthoc_shift"]) > 0.05  # something was learned
    assert abs(r["design_bias"]) < 4 * r["design_bias_se"]
    assert abs(r["bias"]) < 4 * r["bias_se"]


def test_a_cross_fitted_estimate_needs_one_batch_of_the_trained_predictor(monkeypatch):
    monkeypatch.setitem(wc.VARIANTS, "bad", wc.Variant(phases=(10,), posthoc="shift"))
    arrays = random_agent(np.random.default_rng(8), n=40, T=4)
    with pytest.raises(ValueError):
        wc.simulate(({"agent": "synthetic"}, arrays, "bad", 0.4, 10, [0]))


def test_phase_sizes():
    v = wc.Variant(phases=(50, 50, 100))
    assert wc.phase_sizes(v, 500) == [50, 50, 100, 300]
    assert wc.phase_sizes(v, 220) == [50, 50, 100, 20]
    assert wc.phase_sizes(v, 150) == [50, 50, 50]
    assert wc.phase_sizes(wc.Variant(), 37) == [37]


def test_equal_chance_strata_inside_a_phase_start_the_planned_number():
    rng = np.random.default_rng(6)
    p1 = rng.uniform(0.05, 0.5, (8, 60))
    u, stratum, p_common = equal_chance_uniforms(p1, rng.random((8, 60)), 50, rng)
    started = u < p_common
    for r in range(8):
        for h in np.unique(stratum[r]):
            sel = stratum[r] == h
            assert started[r, sel].sum() == round(p_common[r, sel][0] * sel.sum())


@pytest.mark.parametrize("name", ["in-run", "in-run, stratified", "stratified active PPI"])
def test_the_designs_as_trained_match_baselines_draw_for_draw(name):
    """Same seed, same resampled tasks, same stopping draws: worst_case.simulate gives
    baselines.run's numbers for the designs both have, so the calibrated variants are compared on
    equal terms."""
    import baselines

    rng = np.random.default_rng(9)
    F, cost, r_rel, lengths = random_agent(rng, n=120, T=5)
    theirs = baselines.run(("synthetic", F, cost, r_rel, name, 0.4, 120, [3, 1]))[0]
    meta = {"agent": "synthetic", "model_scale": 0.6}
    ours = wc.simulate((meta, (F, cost, r_rel, lengths), name, 0.4, 120, [3, 1]))[0]
    for key in ["relative_compute", "relative_compute_actual", "coverage", "bias", "cost_fraction"]:
        assert ours[key] == pytest.approx(theirs[key], rel=1e-12, abs=1e-15), key
