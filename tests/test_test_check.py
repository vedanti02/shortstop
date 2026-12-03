import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "coverage"))
sys.path.insert(0, str(Path(__file__).parent.parent / "predictor"))
import replay_checks
import test_check
import test_check_online as online
from test_check import FAIL, NONE, PASS


def _grades(tmp_path, monkeypatch, verdicts: dict[str, dict]):
    monkeypatch.setattr(test_check, "DATA", tmp_path)
    for h, g in verdicts.items():
        p = tmp_path / "grades" / "t" / f"{h}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"resolved": g["resolved"], "applied": True, "p2p_fail": g.get("p2p_fail", 0),
                                 "sandbox_seconds": 10.0}))


def test_check_states_are_causal_and_charge_only_new_diffs(tmp_path, monkeypatch):
    _grades(tmp_path, monkeypatch, {"a": {"resolved": False}, "b": {"resolved": True}})
    diffs = ["", "a", "a", "b", "b", "", "b"]  # the tree after steps 1..7
    rec = {"task": "t", "steps": [{"diff": d} for d in diffs]}
    state, secs, missing = test_check.check_states(rec, every=1, signal="resolved")
    # state after step k (k = 0..6) uses the diff after step k only
    assert state.tolist() == [NONE, NONE, FAIL, FAIL, PASS, PASS, NONE]
    # paid only when a new non-empty diff is graded: after steps 2 (a) and 4 (b)
    assert secs.tolist() == [0, 0, 10, 0, 10, 0, 0]
    assert missing == 0
    state2, _, _ = test_check.check_states(rec, every=2, signal="resolved")
    assert state2.tolist() == [NONE, NONE, FAIL, FAIL, PASS, PASS, NONE]


def test_layer_leaves_unchecked_steps_alone():
    r = {"f": np.array([0.3, 0.4, 0.5]), "state_resolved": np.array([NONE, PASS, FAIL])}
    layer = {PASS: (2.0, 1.0), FAIL: (-2.0, 1.0)}
    f = test_check.apply_layer(r, layer, "f", "resolved")
    assert f[0] == 0.3
    assert f[1] > 0.4 and f[2] < 0.5


def test_canonical_ignores_modes_and_preexisting_files():
    logged = ("diff --git a/x.py b/x.py\nnew file mode 100644\nindex 0..1\n--- /dev/null\n+++ b/x.py\n@@ -0,0 +1 @@\n+a\n"
              "diff --git a/issue.md b/issue.md\nnew file mode 100644\n--- /dev/null\n+++ b/issue.md\n@@ -0,0 +1 @@\n+i\n")
    replay = "diff --git a/x.py b/x.py\nnew file mode 100755\nindex 0..2\n--- /dev/null\n+++ b/x.py\n@@ -0,0 +1 @@\n+a\n"
    assert replay_checks.canonical(logged, ["issue.md"]) == replay_checks.canonical(replay, ["issue.md"])
    assert replay_checks.canonical(logged) != replay_checks.canonical(replay)


def test_msa_steps_parse_one_bash_block():
    import pandas as pd

    rows = pd.DataFrame([{"step": 1, "action": "THOUGHT: x\n\n```bash\nls -la\n```", "observation": "<returncode>0</returncode>"},
                         {"step": 2, "action": "two\n```bash\na\n```\n```bash\nb\n```", "observation": ""}])
    steps = replay_checks.msa_steps_from(rows)
    assert steps[0]["command"] == "ls -la" and steps[0]["rc"] == 0
    assert steps[1]["command"] is None  # a format error: mini-swe-agent ran nothing


def _synthetic(n, rng):
    runs = []
    for _ in range(n):
        f0 = rng.beta(2, 2)
        y = int(rng.random() < f0)
        T = int(rng.integers(8, 20))
        st = np.zeros(T, int)
        k = int(rng.integers(2, T))
        st[k:] = PASS if (y and rng.random() < 0.8) else FAIL
        runs.append({"f": np.full(T, f0), "y": y, "state_resolved": st, "cost": rng.uniform(1, 5, T),
                     "r_rel": np.ones(T), "secs_resolved": np.zeros(T)})
    return runs


def test_online_estimator_is_unbiased_and_covers():
    rng = np.random.default_rng(3)
    prior = online.fit_prior(online.prepare(_synthetic(200, rng), True, None))
    runs = online.prepare(_synthetic(120, rng), True, None)
    for method in ("check, plain", "check, adaptive+guard"):
        r = online.simulate(("t", "b", runs, method, 0.5, prior, 300, [0], 5.0, 5, 20.0))
        assert abs(r["bias"]) < 0.01
        assert 0.9 <= r["coverage"] <= 0.99


def test_guard_finishes_everything_when_stopping_cannot_pay():
    # the check misleads: it says "pass" on the runs that fail, so stopping them early is costly
    def run(y):
        X = np.zeros((10, 4))
        X[:, 0] = 1.0
        X[5:, 2] = 1.0 - y
        return X, float(y), np.ones(10), 1.0, 10.0

    labelled = [(run(y), 1.0) for y in [0, 1] * 20]
    misled = np.array([0.0, 0.0, 5.0, 0.0])
    assert online.guard_says_stop(misled, labelled, 0.5, "in-run")
    honest = np.array([0.0, 0.0, -5.0, 0.0])
    assert not online.guard_says_stop(honest, labelled, 0.5, "in-run")
