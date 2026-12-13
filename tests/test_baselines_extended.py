"""The extended step-0 comparison in predictor/baselines.py and the robustness options of
predictor/cost_aware.py, on synthetic runs."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "coverage"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "predictor"))
import baselines as bl
import literature_baselines as lit
from cost_aware import input_columns, training_agents
from train_lgbm import GOLD, GROUPS


def synthetic_runs(n=500, T=6, seed=0):
    """Runs whose predictions sharpen towards the outcome, with uneven costs: (F, cost, r_rel)."""
    rng = np.random.default_rng(seed)
    p = rng.beta(0.5, 0.5, n)
    y = (rng.random(n) < p).astype(float)
    F = np.empty((n, T + 1))
    for k in range(T):
        w = k / T
        F[:, k] = np.clip((1 - w) * (0.05 + 0.9 * p) + w * (0.1 + 0.8 * y), 0.01, 0.99)
    F[:, -1] = y
    cost = rng.gamma(2.0, 50.0, (n, T))
    remaining = np.cumsum(cost[:, ::-1], axis=1)[:, ::-1]
    return F, cost, remaining / remaining[:, 0].mean()


@pytest.mark.parametrize("method", bl.POWER_TUNED)
def test_power_tuned_methods_are_unbiased_with_honest_intervals(method):
    F, cost, r_rel = synthetic_runs()
    row = bl.run(("a", F, cost, r_rel, method, 0.2, 3000, [0, 1]))[0]
    assert abs(row["bias"]) < 0.004                         # unbiased (sd of the mean about 0.0007)
    assert 0.93 < row["coverage"] < 0.97
    assert row["cost_fraction"] == pytest.approx(0.2, abs=0.01)   # exactly q n runs finished
    assert row["relative_compute"] == pytest.approx(row["relative_compute_actual"], rel=0.12)
    assert row["relative_compute"] < 0.9                     # the predictions help


def test_power_tuned_share_one_is_full_runs():
    F, cost, r_rel = synthetic_runs(n=200)
    for method in bl.POWER_TUNED:
        row = bl.run(("a", F, cost, r_rel, method, 2.0, 2000, [0, 1]))[0]
        assert np.isfinite(row["relative_compute"]) and row["cost_fraction"] == pytest.approx(1, abs=0.03)
        assert row["relative_compute"] == pytest.approx(1, abs=0.03)
        assert row["relative_compute_actual"] == pytest.approx(1, abs=0.1)


def test_compute_from_the_spread_matches_the_reported_width_for_independent_draws():
    F, cost, r_rel = synthetic_runs()
    for method in ["PPI", "active PPI", "in-run"]:
        row = bl.run(("a", F, cost, r_rel, method, 0.4, 3000, [0, 1]))[0]
        assert row["relative_compute_actual"] == pytest.approx(row["relative_compute"], rel=0.1)
        assert 0.93 < row["coverage"] < 0.97 and abs(row["bias"]) < 0.005


def test_power_tuned_methods_are_literature_baselines_estimators():
    F, cost, _ = synthetic_runs(n=300)
    idx = np.random.default_rng(0).integers(0, 300, (50, 300))
    est, var, paid = bl.power_tuned(F, cost, "PPI++", 0.1, idx, np.random.default_rng(1))
    rng = np.random.default_rng(1)
    finished = lit.uniform_labels(idx.shape, 0.1, rng)
    assert np.array_equal((est, var), lit.ppi_plus(F[idx, -1], F[idx, 0], finished))
    assert np.array_equal(paid, np.where(finished, cost.sum(axis=1)[idx], 0.0))
    est, var, paid = bl.power_tuned(F, cost, "stratified PPI++", 0.1, idx, np.random.default_rng(1))
    s_est, s_var, s_finished = lit.stratified_ppi(F[idx, -1], F[idx, 0], 0.1, np.random.default_rng(1))
    assert np.array_equal(est, s_est) and np.array_equal(var, s_var)
    assert (paid > 0).sum(axis=1).tolist() == s_finished.sum(axis=1).tolist() == [30] * 50


def test_temporal_tuning_uses_earlier_agents_only():
    # agents named by date; early agents favour kappa 0.1, late ones kappa 1.0
    agents = ["20250101_a", "20250101_b", "20250201_c", "20250301_d", "20250401_e", "20250501_f"]
    rows = []
    for a in agents:
        for kappa in [0.1, 1.0]:
            early = a < "20250250"
            good = (kappa == 0.1) == early
            rows.append({"agent": a, "method": "m", "kappa": kappa,
                         "relative_compute": 0.4 if good else 0.6})
    tuning = pd.DataFrame(rows)
    loao = bl.held_out_kappas(tuning, agents, ["m"])
    assert set(loao) == set(agents)
    assert loao["20250101_a"]["m"] == 1.0          # the later agents outvote the early ones
    temporal = bl.held_out_kappas(tuning, agents, ["m"], split="temporal", min_agents=2)
    assert set(temporal) == {"20250201_c", "20250301_d", "20250401_e", "20250501_f"}
    assert temporal["20250301_d"]["m"] == 0.1      # tuned on a, b, c only
    assert temporal["20250501_f"]["m"] == 0.1      # d and e favour 1.0, but a, b, c outvote them
    assert training_agents("20250201_c", agents, "temporal") == ["20250101_a", "20250101_b"]
    assert training_agents("20250101_a", agents, "temporal") == []   # same day is not earlier


def test_paired_ratio_interval_and_sign_test():
    agents = [f"x{i}" for i in range(10)]
    rows = [{"agent": a, "method": m, "relative_compute": base * (0.9 if m == "ours" else 1.0)}
            for i, a in enumerate(agents) for m, base in [("ours", 0.5 + 0.01 * i), ("ref", 0.5 + 0.01 * i)]]
    out = bl.paired(pd.DataFrame(rows), "ours", "ref")
    assert out["ratio"] == pytest.approx(0.9) and out["ci_low"] == pytest.approx(0.9)
    assert out["ci_high"] == pytest.approx(0.9) and out["cheaper"] == 10 and out["agents"] == 10
    assert out["sign_p"] == pytest.approx(2 * 0.5**10)


def test_comparisons_pick_the_better_ppi_plus_variant_per_measure():
    rows = []
    for i in range(5):
        a = f"x{i}"
        for m, rep, act in [("in-run, stratified", 0.45, 0.44), ("stratified active PPI", 0.48, 0.47),
                            ("PPI++", 0.47, 0.55), ("stratified PPI++", 0.50, 0.49)]:
            rows.append({"agent": a, "method": m, "relative_compute": rep,
                         "relative_compute_actual": act})
    table = bl.comparisons(pd.DataFrame(rows)).set_index(["compute", "versus"])
    assert ("relative_compute", "PPI++") in table.index                  # better by the reported width
    assert ("relative_compute_actual", "stratified PPI++") in table.index  # better by the spread
    assert table.loc[("relative_compute", "stratified active PPI"), "ratio"] == pytest.approx(0.45 / 0.48)


def test_gold_free_cost_model_has_no_reference_fix_column():
    cost_cols, err_cols = input_columns("process")
    assert not set(cost_cols) & set(GOLD) and not set(err_cols) & set(GOLD)
    assert {"gold_lines", "gold_files_n", "f2p_n"} <= set(GOLD)
    assert input_columns() == (GROUPS["gold"] + ["task_cost"], GROUPS["gold"] + ["task_cost", "f"])
    assert input_columns("gold", False) == (GROUPS["gold_notask"], GROUPS["gold_notask"] + ["f"])


def test_budget_curves_pool_the_kappas_that_give_the_same_share():
    import budget_curves as bc

    rows = [{"agent": a, "method": m, "kappa": k, "relative_compute": 0.5 if a == "x" else 0.8,
             "relative_compute_actual": 0.6, "coverage": 0.95, "cost_fraction": max(k, 0.05)}
            for a in ["x", "y"] for m, kappas in [("PPI++", [0.02, 0.03, 0.5]), ("in-run", [0.02, 0.03])]
            for k in kappas]
    curve = bc.curves(pd.DataFrame(rows))
    assert curve.loc[curve["method"] == "PPI++", "setting"].tolist() == [0.05, 0.5]  # q = clip(kappa)
    assert curve.loc[curve["method"] == "in-run", "setting"].tolist() == [0.02, 0.03]
    assert curve["agents"].eq(2).all() and np.allclose(curve["reported"], np.sqrt(0.5 * 0.8))
