"""The IRT baselines of predictor/irt_baselines.py (tinyBenchmarks, TITRATE-style) and our
estimator on fixed tasks, on synthetic data."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize_scalar
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "predictor"))
import irt_baselines as ib


def two_pl(agents=60, tasks=200, seed=0):
    rng = np.random.default_rng(seed)
    theta, a, b = rng.normal(0, 1, agents), np.exp(rng.normal(0, 0.3, tasks)), rng.normal(0, 1.5, tasks)
    Y = (rng.random((agents, tasks)) < expit(a * (theta[:, None] - b))).astype(float)
    return Y, theta, a, b


def test_fits_recover_the_items_and_titrate_keeps_a_in_range():
    Y, theta, _, b = two_pl()
    th_hat, a_hat, b_hat = ib.fit_2pl(Y)
    assert np.corrcoef(b, b_hat)[0, 1] > 0.9 and np.corrcoef(theta, th_hat)[0, 1] > 0.95
    _, a_ti, b_ti = ib.fit_2pl(Y, titrate=True)
    assert a_ti.min() >= 0.4 - 1e-9 and a_ti.max() <= 2.5 + 1e-9
    assert np.corrcoef(b, b_ti)[0, 1] > 0.9
    assert np.abs(a_ti - 1).mean() < np.abs(a_hat - 1).mean()  # pulled toward 1


def test_ability_is_the_map_of_the_seen_tasks():
    Y, _, a, b = two_pl(seed=1)
    rng = np.random.default_rng(2)
    seen = rng.random((6, Y.shape[1])) < 0.15
    got = ib.ability(Y[0], seen, a, b, mu=0.3, sd=1.5)
    for r in range(6):
        s = seen[r]

        def neg_log_post(t, s=s):
            p = expit(a[s] * (t - b[s]))
            return -(Y[0, s] * np.log(p) + (1 - Y[0, s]) * np.log(1 - p)).sum() + (t - 0.3) ** 2 / 4.5

        assert got[r] == pytest.approx(minimize_scalar(neg_log_post).x, abs=1e-5)
    # every seen task failed: the weak prior keeps it finite
    assert np.isfinite(ib.ability(np.zeros(Y.shape[1]), seen[:1], a, b, sd=3.0)).all()


def test_fill_in_and_the_gp_irt_weight():
    rng = np.random.default_rng(3)
    y, p = (rng.random(50) < 0.5).astype(float), rng.random(50)
    assert ib.fill_in(y, np.ones(50, bool), p) == pytest.approx(y.mean())
    assert ib.fill_in(y, np.zeros(50, bool), p) == pytest.approx(p.mean())
    noise, bias = rng.normal(0, 1, 200_000), 0.5
    # an unbiased noisy estimate (variance 1) against a biased exact one: lambda = b^2 / (b^2 + 1)
    assert ib.best_lambda(noise, np.full_like(noise, bias)) == pytest.approx(0.2, abs=0.01)
    assert ib.best_lambda(np.zeros(5), np.ones(5)) == 1.0
    assert ib.best_lambda(np.ones(5), np.zeros(5)) == 0.0


def test_random_ranks_give_nested_uniform_subsets():
    ranks = ib.random_ranks(30, 400, np.random.default_rng(4))
    assert (np.sort(ranks, axis=1) == np.arange(30)).all()
    first = (ranks < 3).mean(axis=0)  # each task is in the first 3 with chance 1/10
    assert np.abs(first - 0.1).max() < 0.06


def test_titrate_path_takes_the_most_informative_task_and_ends_exact():
    Y, _, a, b = two_pl(tasks=120, seed=5)
    order, raw, se = ib.titrate_path(Y[0], a, b)
    p0 = expit(a * (0 - b))
    assert order[0] == np.argmax(a**2 * p0 * (1 - p0))
    assert sorted(order) == list(range(120))
    assert raw[-1] == pytest.approx(Y[0].mean()) and se[-1] == 0
    assert se[49] < se[9] < se[0]


def test_conformal_quantile_and_the_stopping_rule():
    assert ib.conformal_quantile(np.arange(1, 20)) == 19  # ceil(0.95 * 20) = 19th of 19
    assert ib.conformal_quantile(np.arange(1, 6)) == 5    # too few: the largest
    se = np.array([[0.05, 0.03, 0.02, 0.01, 0.0], [0.09, 0.08, 0.07, 0.06, 0.0]])
    assert list(ib.stop_index(se, 1.0, eps=0.04, n_min=1)) == [1, 4]
    assert list(ib.stop_index(se, 1.0, eps=0.04, n_min=3)) == [2, 4]
    # errors of exactly one se: c must reach 1 to keep everyone within eps
    rng = np.random.default_rng(6)
    se = np.sort(rng.uniform(0.005, 0.2, (40, 60)), axis=1)[:, ::-1].copy()
    se[:, -1] = 0
    err = se * rng.choice([-1, 1], se.shape)
    c = ib.calibrate_stop(err, se, np.zeros(60), eps=0.04)
    t = ib.stop_index(se, c, eps=0.04)
    assert (np.abs(err[np.arange(40), t]) <= 0.04 + 1e-12).mean() >= 0.95
    assert c == pytest.approx(1.0, rel=0.05)


def synthetic_runs(n=300, T=5, seed=7):
    """Runs whose predictions move from a noisy first guess toward the outcome."""
    rng = np.random.default_rng(seed)
    p = rng.beta(2, 2, n)
    y = (rng.random(n) < p).astype(float)
    f0 = np.clip(p + rng.normal(0, 0.15, n), 0.02, 0.98)
    steps = np.arange(T + 1) / T
    F = np.clip(f0[:, None] + (y - f0)[:, None] * steps**2 + rng.normal(0, 0.05, (n, T + 1)), 0.02, 0.98)
    F[:, -1] = y
    cost = rng.gamma(2.0, 1.0, (n, T))
    return F, cost


def test_ours_on_fixed_tasks_is_unbiased_at_the_matched_share():
    F, cost = synthetic_runs()
    r_rel = np.ones_like(cost)
    kappa = ib.kappa_for_share(F, cost, r_rel, "tracking", 0.3)
    assert ib.expected_share(F, cost, r_rel, "tracking", kappa) == pytest.approx(0.3, abs=2e-3)
    d = ib.ours_draws(F, cost, r_rel, "tracking", kappa, 4000, np.random.default_rng(8))
    assert abs(d["err"].mean()) < 4 * d["err"].std() / np.sqrt(4000)    # unbiased for the 300 tasks
    assert abs(d["paid"].mean() - 0.3) < 4 * d["paid"].std() / np.sqrt(4000)
    assert (np.abs(d["err"]) <= d["half"]).mean() > 0.95                # covers the expected score too
    assert (np.abs(d["err"]) <= d["half_realized"]).mean() > 0.9        # the realized score only
    assert (d["half_realized"] < d["half"]).all()


def test_ours_at_interpolates_in_log_share_and_flags_the_ends():
    shares = np.array([0.05, 0.1, 0.2, 0.4])
    curve = pd.DataFrame({"token_share": shares, "mse": 0.001 / shares, "mae": 0.02 / np.sqrt(shares),
                          "half_width": 0.1 / np.sqrt(shares), "half_width_realized": 0.08 / np.sqrt(shares),
                          "bias": 0.0, "within_4": np.log(shares), "coverage": 0.95,
                          "coverage_realized": 0.94})
    mid = ib.ours_at(curve, 0.15)
    assert mid["mse"] == pytest.approx(0.001 / 0.15) and mid["within_4"] == pytest.approx(np.log(0.15))
    assert not mid["at_lowest"] and not mid["at_highest"]
    low = ib.ours_at(curve, 0.03)
    assert low["at_lowest"] and low["token_share"] == pytest.approx(0.05)
    assert low["mse"] == pytest.approx(0.02)


def test_ours_inputs_picks_the_learned_cost_policy_only_with_a_cost_model(tmp_path):
    rows = [{"agent": a, "task_id": f"t{j}", "k": k, "f": 0.5, "next_cost": 10.0 + k, "outcome": 1.0,
             "r_hat": 100.0 * (j + 1) / (k + 1)}
            for a in ("a1", "a2") for j in range(3) for k in range(j + 2)]
    pd.DataFrame(rows).to_pickle(tmp_path / "with.pkl")
    arrays, policy = ib.ours_inputs(tmp_path / "with.pkl")
    F, cost, r_rel, lengths = arrays["a1"]
    assert policy == "+ predicted cost" and F.shape == (3, 5) and cost.shape == (3, 4)
    assert list(lengths) == [2, 3, 4]
    assert r_rel[:, 0].mean() == pytest.approx(1.0)  # relative to its mean at step 0
    pd.DataFrame(rows).drop(columns="r_hat").to_pickle(tmp_path / "without.pkl")
    arrays, policy = ib.ours_inputs(tmp_path / "without.pkl")
    assert policy == "tracking" and (arrays["a2"][2] == 1).all()


def late_signal_runs(n=300, T=5, seed=10, shift=2.0):
    """An agent that solves about a fifth of its tasks, whose predictor ranks them right but
    overrates it by `shift` on the logit scale; the outcome shows only at the last step."""
    rng = np.random.default_rng(seed)
    z = rng.normal(-1.5, 1.5, n)
    y = (rng.random(n) < expit(z)).astype(float)
    F = np.repeat(expit(z + shift)[:, None], T + 1, axis=1)
    F[:, -1] = y
    return F, rng.gamma(2.0, 1.0, (n, T))


def test_the_cross_fitted_shift_is_unbiased_at_the_same_tokens_and_helps_a_misjudged_agent():
    F, cost = late_signal_runs()
    n, T = cost.shape
    ones = np.ones_like(cost)
    kappa = ib.kappa_for_share(F, cost, ones, "tracking", 0.25)
    d = ib.ours_draws(F, cost, ones, "tracking", kappa, 3000, np.random.default_rng(10),
                      lengths=np.full(n, T), floor_scale=0.6)
    se = d["err_cf"].std() / np.sqrt(3000)
    assert abs(d["err_cf"].mean()) < 4 * se                           # unbiased for these tasks
    assert (d["err_cf"] ** 2).mean() < 0.97 * (d["err"] ** 2).mean()  # the shift helps here
    assert (d["half_cf_floor"] >= d["half_cf"] - 1e-12).all()         # the floor only widens
    assert (d["half_cf_realized"] <= d["half_cf"] + 1e-12).all()
    plain = ib.ours_draws(F, cost, ones, "tracking", kappa, 3000, np.random.default_rng(10))
    assert np.array_equal(plain["err"], d["err"]) and np.array_equal(plain["paid"], d["paid"])


def test_the_floor_scale_comes_from_other_or_earlier_agents(monkeypatch):
    monkeypatch.setattr(ib.wc, "model_scale_ratio", lambda F: float(F[0, 0]))
    arrays = {name: (np.full((2, 3), r),) for name, r in
              [("20250101_a", 0.2), ("20250101_b", 0.4), ("20250201_c", 0.9), ("20250301_d", 0.5)]}
    loao = ib.floor_scales(arrays, "loao")
    assert loao["20250201_c"] == pytest.approx(0.4) and loao["20250101_a"] == pytest.approx(0.5)
    temporal = ib.floor_scales(arrays, "temporal")
    assert temporal["20250101_a"] == 1.0                   # no earlier agent: the unscaled floor
    assert temporal["20250201_c"] == pytest.approx(0.3)    # median of the two earlier ones
    assert temporal["20250301_d"] == pytest.approx(0.4)


def test_the_temporal_split_trains_on_earlier_agents_only():
    agents = [f"2025080{d}_a{k}" for d in range(1, 9) for k in range(2)]
    sets = ib.training_sets(agents, "temporal")
    assert min(sets) == 6  # the first agent with at least 5 earlier ones (dates 1-3: 6 agents)
    assert all(agents[j][:8] < agents[i][:8] for i, train in sets.items() for j in train)
    assert all(len(train) == len(agents) - 1 for train in ib.training_sets(agents, "loao").values())
