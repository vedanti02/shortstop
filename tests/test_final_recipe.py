"""predictor/final_recipe.py on synthetic agents: the plain balanced design as small_batch.py runs
it, the recipe's estimate unbiased, the floor only widening, tuning on earlier agents, the step-0
methods and the paired check's shared shift."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "coverage"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "predictor"))
import final_recipe as fr
import small_batch as sb
from balanced import proven_variance


def synthetic_agent(N=400, T=8, seed=0, shift=1.5):
    """Runs of uneven length whose predictions sharpen towards the outcome; the step-0 prediction
    is too optimistic by a logit shift, as for a weak agent. Returns (F, cost, r_rel, lengths)."""
    rng = np.random.default_rng(seed)
    p = rng.beta(1, 1.5, N)
    y = (rng.random(N) < p).astype(float)
    lengths = rng.integers(2, T + 1, N)
    first = expit(logit(np.clip(p, 0.02, 0.98)) + shift)
    F, cost = np.empty((N, T + 1)), np.zeros((N, T))
    for i, L in enumerate(lengths):
        w = np.arange(L) / L
        F[i, :L] = np.clip((1 - w) * first[i] + w * (0.1 + 0.8 * y[i]), 0.01, 0.99)
        F[i, L:] = y[i]
        cost[i, :L] = rng.gamma(2.0, 50.0, L)
    remaining = np.cumsum(cost[:, ::-1], axis=1)[:, ::-1]
    r_rel = np.where(cost > 0, remaining, 1.0) / remaining[:, 0].mean()
    return F, cost, r_rel, lengths


def test_plain_balanced_is_small_batch_draw_for_draw():
    F, cost, r_rel, lengths = synthetic_agent()
    n, p_min, kappa, R = 100, 0.1, 0.6, 120
    d = fr.recipe_draws((F, cost, r_rel, lengths), n, p_min, kappa, R, ([3, n, 0], [3, n, 1, 1]),
                        0.6)
    reach = sb.reach_probs(F, cost, r_rel, kappa, p_min)
    paid_table = np.concatenate([np.zeros((len(F), 1)), np.cumsum(cost, axis=1)], axis=1)
    idx = np.random.default_rng([3, n, 0]).integers(0, len(F), (R, n))
    est, omega, paid, strata, steps = sb.balanced_draws(
        F, reach, idx, paid_table, np.random.default_rng([3, n, 1, 1]), [None], p_min)
    var, df = proven_variance(est[None], F[idx, 0], steps >= 1, strata, omega[None], n)
    theta = np.clip(d["est"]["plain"].mean(axis=1), 0, 1)
    assert np.array_equal(d["idx"], idx) and np.allclose(d["est"]["plain"], est[None])
    assert np.allclose(d["paid"], paid) and np.array_equal(d["df"], df)
    assert np.allclose(theta * (1 - theta) / n + d["var"]["balanced"] / n**2, var)


def test_recipe_is_unbiased_and_the_floor_only_widens():
    F, cost, r_rel, lengths = synthetic_agent(seed=1)
    d = fr.recipe_draws((F, cost, r_rel, lengths), 200, 0.05, 0.4, 3000, ([1, 200, 0], [1, 200, 1]),
                        0.6)
    target = F[:, -1].mean()
    for key in ("plain", "cross-fit"):
        mean = d["est"][key].mean(axis=1)
        assert abs(mean.mean() - target) < 4 * mean.std() / np.sqrt(len(mean)) + 1e-4
    assert d["shift"].mean() < -0.5  # the shift corrects the optimistic predictor
    assert (d["var"]["recipe"] >= d["var"]["cross-fit"] - 1e-12).all()
    assert (d["var"]["balanced + floor"] >= d["var"]["balanced"] - 1e-12).all()
    plain, cf = d["est"]["plain"].mean(axis=1), d["est"]["cross-fit"].mean(axis=1)
    assert cf.var() < plain.var()  # calibrating the estimate helps this agent


def test_one_stratum_leaves_nothing_to_cross_fit():
    F, cost, r_rel, lengths = synthetic_agent(seed=2)
    d = fr.recipe_draws((F, cost, r_rel, lengths), 50, 0.2, 1.0, 200, ([2, 50, 0], [2, 50, 1]), 0.6)
    assert np.allclose(d["est"]["cross-fit"], d["est"]["plain"]) and np.allclose(d["shift"], 0)


def test_recipe_job_rows():
    F, cost, r_rel, lengths = synthetic_agent(seed=3)
    meta = {"testbed": "synthetic", "agent": "x", "index": 0, "model_scale": 0.6}
    rows = fr.recipe_job((meta, (F, cost, r_rel, lengths), 100, 0.1, 0.6, 400, ([0, 100, 0],
                                                                                 [0, 100, 1])))
    assert [r["variant"] for r in rows] == list(fr.VARIANTS)
    for r in rows:
        assert 0.85 < r["coverage"] <= 1 and 0 < r["cost_fraction"] < 1 and r["n"] == 100
        assert r["miss_below"] + r["miss_above"] == pytest.approx(1 - r["coverage"])


def test_kappa_is_tuned_on_earlier_agents_on_the_temporal_split():
    agents = ["20250101_a", "20250201_b", "20250301_c", "20250401_d"]
    rows = [{"agent": a, "n": 100, "p_min": 0.1, "variant": "recipe", "kappa": k,
             "relative_compute": 0.4 if (k == 0.5) == (a < "20250250") else 0.6}
            for a in agents for k in (0.5, 1.0)]
    tuning = pd.DataFrame(rows)
    early = fr.chosen_kappas(tuning, agents, ["20250301_c", "20250401_d"], "temporal")
    assert early[("20250301_c", 100, 0.1, "recipe")] == 0.5   # only a and b, both earlier
    assert early[("20250401_d", 100, 0.1, "recipe")] == 0.5   # a, b favour 0.5; c favours 1.0
    loao = fr.chosen_kappas(tuning, agents, ["20250101_a"], "loao")
    assert loao[("20250101_a", 100, 0.1, "recipe")] == 1.0    # b, c, d: two of three favour 1.0


@pytest.mark.parametrize("method,param", [("stratified active PPI", 0.4), ("PPI++", 0.2),
                                          ("stratified PPI++", 0.2), ("old default", 0.4)])
def test_step0_methods_are_unbiased(method, param):
    F, cost, r_rel, lengths = synthetic_agent(seed=4)
    meta = {"testbed": "synthetic", "agent": "x", "index": 0, "model_scale": 0.6}
    row = fr.step0_job((meta, (F, cost, r_rel, lengths), 200, method, param, 2000,
                        ([0, 200, 0], [0, 200, 9])))[0]
    assert abs(row["bias"]) < 4 * row["bias_se"] + 1e-4
    assert 0.9 < row["coverage"] < 0.99
    if method == "PPI++":
        assert row["cost_fraction"] == pytest.approx(0.2, abs=0.02)


def test_rule_parsing():
    rule = fr.parse_rule("50:0.2,100:0.1,500:0.05")
    assert rule == {50: 0.2, 100: 0.1, 500: 0.05}
    assert [fr.p_min_for(rule, n) for n in (30, 50, 99, 100, 300, 500, 900)] == \
        [0.2, 0.2, 0.2, 0.1, 0.1, 0.05, 0.05]


def test_rule_kappa_uses_the_variant_the_recipe_runs_at_that_size(tmp_path, monkeypatch):
    rows = [{"agent": a, "n": n, "p_min": 0.05, "variant": v, "kappa": k}
            for a in ("x", "y", "z") for n in (100, 200, 500)
            for v, k in (("balanced + floor", 0.87), ("recipe", 0.57))]
    pd.DataFrame(rows).to_csv(tmp_path / "final_recipe_verified.csv", index=False)
    monkeypatch.setattr(fr, "RESULTS", tmp_path)
    assert fr.rule_kappa(100, 0.05) == 0.87  # below CROSSFIT_FROM: `balanced + floor`, no cross-fit
    assert fr.rule_kappa(200, 0.05) == 0.57  # from CROSSFIT_FROM: the cross-fitted `recipe`
    assert fr.rule_kappa(400, 0.05) == 0.57  # the nearest size of the sweep (500)
    assert fr.KAPPA_GRID[0.05].max() == pytest.approx(2.0)  # the grid reaches past the tuned 0.87


def test_a_shared_shift_keeps_unstarted_tasks_at_zero():
    import paired_ab as pab

    F, cost, r_rel, _ = synthetic_agent(N=300, seed=5)
    G, cost_b, _, _ = synthetic_agent(N=300, seed=6)
    G[:, 0] = F[:, 0]  # the arms share the step-0 prediction (and the remaining cost)
    arms = [pab.Arm.build(F, cost, r_rel, 0.4), pab.Arm.build(G, cost_b, r_rel, 0.4)]
    world = pab.World("synthetic", "a vs b", "natural", *arms, np.full(300, 1 / 300))
    idx = np.random.default_rng(0).integers(0, 300, (60, 100))
    out = fr.paired_recipe(world, idx, 0, 0.1, 0.6)
    idle = ~out["started"]
    assert np.allclose(out["plain"][idle], 0) and np.allclose(out["shared shift"][idle], 0)
    assert not np.allclose(out["cross-fit"][idle], 0)  # a shift per arm: g0_B - g0_A
