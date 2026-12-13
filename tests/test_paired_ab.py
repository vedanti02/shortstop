import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit

sys.path.insert(0, str(Path(__file__).parent.parent / "coverage"))
sys.path.insert(0, str(Path(__file__).parent.parent / "predictor"))
import stopping
from balanced import FLOOR
from paired_ab import (
    Arm,
    World,
    balanced_independent,
    balanced_shared,
    bootstrap,
    crossfit_shifts,
    merged_runs,
    pair_world,
    per_task_intervals,
    standard,
    stop_draws,
    stratified_ppi,
    subset,
    symmetrized,
    tilted,
)
from paired_ab_warm import WarmWorld, disagreement_arm, history_tables, joint_arms
from paired_ab_warm import simulate as warm_simulate


def synthetic_world(seed: int = 0, N: int = 60, T: int = 8, kappa: float = 0.4) -> World:
    """Two arms on N tasks with one shared step-0 prediction, as in a live A/B test: each arm's
    later predictions, run lengths and costs are its own. The variant solves 35% of the tasks the
    baseline fails and fails 10% of those it solves."""
    rng = np.random.default_rng(seed)
    f0 = rng.uniform(0.1, 0.9, N)
    y_a = (rng.random(N) < f0).astype(float)
    y_b = np.where(y_a == 0, rng.random(N) < 0.35, rng.random(N) >= 0.10).astype(float)
    arms = []
    for y in (y_a, y_b):
        lengths = rng.integers(1, T + 1, N)
        F, cost = np.empty((N, T + 1)), np.zeros((N, T))
        for i, L in enumerate(lengths):
            F[i, 0] = f0[i]
            F[i, 1:L] = rng.uniform(0.02, 0.98, L - 1)
            F[i, L:] = y[i]
            cost[i, :L] = rng.integers(100, 1000, L)
        arms.append(Arm.build(F, cost, np.ones((N, T)), kappa))
    return World("test", "a vs b", "natural", *arms, np.full(N, 1 / N))


def fixed_batches(world: World, R: int) -> np.ndarray:
    return np.tile(np.arange(len(world.w)), (R, 1))


def test_symmetrized_world_has_no_difference_and_tilting_reaches_the_target():
    world = synthetic_world()
    assert abs(world.delta) > 0.01
    sym = symmetrized(world)
    assert len(sym.w) == 2 * len(world.w) and np.isclose(sym.w.sum(), 1)
    assert abs(sym.delta) < 1e-12
    assert np.isclose(sym.var_d, world.w @ world.d**2)  # E[D^2] is kept
    for target in [0.02, 0.05, 0.10]:
        t = tilted(sym, target)
        assert np.isclose(t.delta, target) and np.isclose(t.w.sum(), 1)
        same_rows = t.d == 0  # tasks where the arms agree keep their relative weights
        ratio = t.w[same_rows] / sym.w[same_rows]
        assert np.allclose(ratio, ratio[0])


def test_shared_draws_start_the_same_tasks_and_cancel_the_step0_prediction():
    world = synthetic_world(1)
    assert np.allclose(world.a.reach[:, 0], world.b.reach[:, 0])
    idx = fixed_batches(world, 200)
    for draws in [standard(world, idx, True, seed=3), balanced_shared(world, idx, 3, block=20)]:
        started_a = draws.paid_a > 0
        assert np.array_equal(started_a, draws.paid_b > 0)  # the same tasks start in both arms
        assert np.all(draws.values[~started_a] == 0)        # f0 cancels where neither started
        assert np.array_equal(draws.started, started_a)


@pytest.mark.parametrize("name", ["standard, shared", "standard, independent",
                                  "balanced, shared", "balanced, independent"])
def test_every_design_is_unbiased_for_the_batch_difference(name):
    world = synthetic_world(2)
    idx = fixed_batches(world, 6000)
    if name.startswith("standard"):
        draws = standard(world, idx, name.endswith("shared"), seed=5)
    elif name.endswith("shared"):
        draws = balanced_shared(world, idx, 5, block=20)
    else:
        draws = balanced_independent(world, idx, 5, block=20)
    means = draws.values.mean(axis=1)
    assert abs(means.mean() - world.delta) < 4 * means.std() / np.sqrt(len(means))
    assert np.all((draws.tokens > 0) & (draws.tokens <= 1))


def exact_mean(fn, thresholds, top: float = 1.0) -> float:
    """E[fn(u)] for u uniform on [0, top), fn piecewise constant between the thresholds."""
    pts = np.unique(np.concatenate([[0.0, top], thresholds[thresholds < top]]))
    mids, widths = (pts[:-1] + pts[1:]) / 2, np.diff(pts)
    return float(sum(w * fn(m) for m, w in zip(mids, widths)) / top)


def check_merged_run(A: Arm, B: Arm, i: int) -> None:
    fa, fb, ta, tb = A.F[i:i + 1], B.F[i:i + 1], A.reach[i:i + 1], B.reach[i:i + 1]

    def merged(u, k):
        return merged_runs(fa, fb, ta, tb, np.array([u]))[k][0]

    def difference(u):
        sa = stopping.sample_stop_steps(ta, np.array([u]))[0]
        sb = stopping.sample_stop_steps(tb, np.array([u]))[0]
        return B.table[i, sb] - A.table[i, sa]

    cuts = np.concatenate([ta[0], tb[0]])
    for u in np.random.default_rng(i).random(20):
        assert np.isclose(merged(u, 0), difference(u))
    d = B.y[i] - A.y[i]
    assert np.isclose(exact_mean(lambda u: merged(u, 0), cuts), d)       # unbiased
    assert np.isclose(exact_mean(lambda u: merged(u, 2), cuts), d**2)    # D^2 estimate
    p1 = ta[0, 0]
    assert np.isclose(p1, tb[0, 0])
    mean = exact_mean(lambda u: merged(u, 0), cuts, p1)
    var = exact_mean(lambda u: (merged(u, 0) - mean) ** 2, cuts, p1)
    assert np.isclose(exact_mean(lambda u: merged(u, 1), cuts, p1), var)  # Lemma B2


def test_the_merged_run_is_the_difference_and_its_noise_estimates_are_exact():
    world = synthetic_world(3, N=12)
    for i in range(12):
        check_merged_run(world.a, world.b, i)


def test_the_bootstrap_shortcut_matches_a_plain_bootstrap():
    rng = np.random.default_rng(4)
    v = np.zeros((1, 80))
    v[0, :9] = rng.normal(0, 5, 9)
    lo, hi, lo_t, hi_t = bootstrap(v, np.random.default_rng(5), B=40000)
    plain = v[0][rng.integers(0, 80, (40000, 80))]
    means = plain.mean(axis=1)
    assert np.allclose([lo[0], hi[0]], np.quantile(means, [0.025, 0.975]), atol=0.03)
    t = (means - v.mean()) / (plain.std(axis=1, ddof=1) / np.sqrt(80))
    se = v.std(ddof=1) / np.sqrt(80)
    expected = v.mean() - np.quantile(t, [0.975, 0.025]) * se
    assert np.allclose([lo_t[0], hi_t[0]], expected, atol=0.05)
    zero = bootstrap(np.zeros((1, 10)), rng)  # nothing to resample
    assert all(x[0] == 0 for x in zero)


def test_bonett_price_and_the_pseudo_pair():
    v = np.zeros((1, 20))
    v[0, :3], v[0, 3] = 1, -1  # 3 wins, 1 loss in 20 pairs
    out = per_task_intervals(v, 1.0, np.random.default_rng(0), binary=True)
    pb, pc = 4 / 22, 2 / 22
    half = 1.96 * np.sqrt((pb + pc - (pb - pc) ** 2) / 22)
    center, lo, hi = out["Bonett-Price"]
    assert np.isclose(center[0], pb - pc) and np.isclose(hi[0] - lo[0], 2 * half)
    # with every difference 0 only the pseudo-pair keeps a width: two tasks of size c
    zero = per_task_intervals(np.zeros((1, 50)), 9.0, np.random.default_rng(0))
    assert zero["normal"][2][0] == 0
    assert np.isclose(zero["pseudo-pair"][2][0], 1.96 * np.sqrt(2 * 9.0 / (51 * 50)))


def test_subset_and_stratified_ppi():
    world = synthetic_world(6, N=50)
    idx = np.random.default_rng(0).integers(0, 50, (300, 50))
    sub = subset(world, idx, 0.2)
    assert sub.values.shape == (300, 10)
    assert np.all(sub.values == world.d[idx][:, :10])
    whole = stratified_ppi(world, idx, 1.0, np.random.default_rng(1))  # every task finished
    assert np.allclose(whole.estimate, world.d[idx].mean(axis=1))
    second = (world.d[idx] ** 2).mean(axis=1)
    assert np.allclose(whole.variance, (second - whole.estimate**2) / 50)
    assert np.allclose(whole.tokens, 1.0)


def test_pair_world_shares_step0_and_shifts_only_predictions():
    rows = []
    rng = np.random.default_rng(7)
    for arm in ["a", "b"]:
        for t in range(6):
            for k in range(3 + t % 2):
                rows.append({"arm": arm, "task_id": f"t{t}", "k": k, "f": rng.uniform(0.1, 0.9),
                             "r_hat": rng.uniform(1e3, 1e5), "next_cost": 100.0,
                             "outcome": float((t + (arm == "b")) % 3 == 0)})
    rows = pd.DataFrame(rows)
    a, b = rows[rows["arm"] == "a"], rows[rows["arm"] == "b"]
    shifts = pd.Series(np.linspace(-1, 1, 6), index=[f"t{t}" for t in range(6)])
    world = pair_world("test", "a vs b", a, b, shifts, kappa=0.4)
    f0 = a[a["k"] == 0].set_index("task_id")["f"].sort_index()
    expected = expit(logit(f0.to_numpy()) + shifts.sort_index().to_numpy())
    assert np.allclose(world.a.F[:, 0], expected) and np.allclose(world.b.F[:, 0], expected)
    assert set(world.a.y) <= {0.0, 1.0} and set(world.b.y) <= {0.0, 1.0}
    assert np.allclose(world.a.reach[:, 0], world.b.reach[:, 0])


def test_crossfit_shifts_fit_the_other_half():
    rng = np.random.default_rng(8)
    step0 = pd.DataFrame({"task_id": [f"t{i:02d}" for i in range(40)],
                          "f": rng.uniform(0.2, 0.9, 40), "outcome": rng.integers(0, 2, 40)})
    shifts = crossfit_shifts(step0)
    values = np.unique(shifts.round(12))
    assert len(values) == 2
    s = step0.set_index("task_id").sort_index()
    for d in values:
        other = s[shifts.round(12) != d]  # the half this shift was fitted on
        assert np.isclose(expit(logit(other["f"]) + d).mean(), other["outcome"].mean())


# --- predictor/paired_ab_warm.py ----------------------------------------------------------------


def test_joint_stopping_shares_one_reach_and_stays_unbiased():
    world = synthetic_world(9)
    ja, jb = joint_arms(world, kappa=0.4)
    assert np.array_equal(ja.reach, jb.reach)                  # the arms stop at the same step
    assert np.allclose(ja.reach[:, 0], world.a.reach[:, 0])    # P_1 is the standard design's
    assert np.all(np.diff(ja.reach, axis=1) <= 1e-12) and ja.reach.min() >= FLOOR - 1e-12
    idx = fixed_batches(world, 6000)
    u = np.random.default_rng(1).random(idx.shape)
    (ea, _), (eb, _) = stop_draws(ja, idx, u), stop_draws(jb, idx, u)
    means = (eb - ea).mean(axis=1)
    assert abs(means.mean() - world.delta) < 4 * means.std() / np.sqrt(len(means))


def test_warm_designs_are_unbiased_and_the_disagreement_reach_keeps_the_mean_p1():
    world = synthetic_world(10)
    z = world.b  # the variant, as if predicted with the baseline's result as history
    zq = disagreement_arm(z, world.a.y)
    assert np.isclose(zq.reach[:, 0].mean(), z.reach[:, 0].mean())
    assert np.all(np.diff(zq.reach, axis=1) <= 1e-12) and zq.reach.min() >= FLOOR - 1e-12
    warm = WarmWorld(world.a.y, world.a.full, z, zq)
    assert np.array_equal(warm.d, world.d)
    idx = fixed_batches(world, 6000)
    u = np.random.default_rng(2).random(idx.shape)
    for arm in (z, zq):
        est, _ = stop_draws(arm, idx, u)
        means = (est - warm.y_x[idx]).mean(axis=1)  # the baseline's outcome is known exactly
        assert abs(means.mean() - world.delta) < 4 * means.std() / np.sqrt(len(means))


def test_history_tables():
    hist = pd.DataFrame({"task_id": ["a", "a", "b", "c"], "outcome": [1, 1, 0, 1],
                         "next_cost": [10, 30, 100, 1000]})
    y, rel, tokens = history_tables(hist)
    assert list(y) == [1, 0, 1] and list(tokens) == [40, 100, 1000]
    logs = np.log([40, 100, 1000])
    assert np.allclose(rel, logs - logs.mean())


def test_warm_simulation_end_to_end():
    world = synthetic_world(11, N=40)
    warm = WarmWorld(world.a.y, world.a.full, world.b, disagreement_arm(world.b, world.a.y))
    rows = pd.DataFrame(warm_simulate((world, warm, 40, 200, 3, 0.4)))
    assert set(rows["design"]) == {"full runs", "shared, standard", "shared, joint",
                                   "warm, standard", "warm, disagreement",
                                   "full baseline, plain predictor"}
    w = rows[rows["design"].str.startswith(("warm", "full baseline"))]
    assert (w["tokens"] > w["tokens_paid"]).all() and (w["tokens_paid"] > 0).all()
    assert np.allclose(rows.loc[rows["design"] == "full runs", "tokens"], 1.0)
