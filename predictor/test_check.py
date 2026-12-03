"""Does a mid-run test check move the outcome signal earlier, and does it save compute?

    python -I predictor/replay_checks.py ...          # replay runs and grade their diffs first
    python -I predictor/test_check.py                 # mini-swe-agent agents, each held out, and Nebius
    python -I predictor/test_check.py --every 5       # checks only at steps 5, 10, 15, ...

The signal: at a check after step k, the agent's working tree (its diff against the base commit)
is graded as SWE-bench grades a submission (replay_checks.py). It is measurable at step k, so any
prediction built on it keeps the roulette estimator unbiased. Checks follow a causal schedule:
after every --every-th step, only when the diff changed since the last check (an unchanged diff
keeps its grade and costs nothing; an empty diff means "no edit yet"). The state after step k is
the latest check's verdict: none, pass or fail.

A layer on top of a base prediction gives f_k: with no check yet, f_k is the base prediction;
after a check that passed (failed), f_k = sigmoid(a + b logit(base_k)) with (a, b) fitted by
logistic regression on the rows in that state, on agents other than the one evaluated (leave one
agent out among the replayed agents; everything is fitted on mini-swe-agent runs for Nebius).

    + check                 base = the held-out gold LightGBM prediction f_k (in-run features)
    step 0 + check          base = its step-0 prediction f_0 throughout: only the task-difficulty
                            prediction and the test signal, nothing about steps, tokens or actions
                            (the scaffold-invariant version)
    step 0 + P2P check      as above, but the check only runs PASS_TO_PASS (the repository's
                            existing tests the benchmark keeps): no hidden FAIL_TO_PASS test is
                            used. Pass = the diff applies and every PASS_TO_PASS test passes.

Each is run with baselines.py's in-run policy (P_k = kappa sqrt(f_k (1 - f_k) / r_k), running
minimum, floor 0.05), independently and in equal-chance strata of 50, against PPI, active PPI and
stratified active PPI, all scored as in baselines.py on the replayed tasks (tasks resampled),
kappa tuned on the other replayed agents (the cheapest among those whose intervals cover at least
93% of the time there: with 60 tasks the independent designs' intervals undercover at small
kappa, where few runs finish). A check's cost is its grading sandbox's wall time at
Modal's rate (2 CPUs), converted to tokens at --token-price dollars per million tokens and added
to the step it follows; rows "(free checks)" leave it out. Compute is relative to full runs
without checks.

Sections:
    1 replay    agreement of the replayed final diff with the logged submission, of the logged
                return codes, and of the grade of the final diff with the logged outcome
    2 timing    per agent, at 25/50/75% of each run: share of resolved runs whose tree passes
                already, P(resolved | pass), P(resolved | fail), AUC of the predictions
    3 compute   held-out agents: compute and coverage per method
    4 nebius    the same on Nebius's OpenHands runs (cross-scaffold), with the layer and kappa
                fitted on the mini-swe-agent agents only; base predictions as trained and with
                tool_ab_check.py's cross-fit logit shift

Output: predictor/results/<name>_{replay,timing,compute,tuning}.csv and, for Nebius,
<name>_{replay,timing}_nebius.csv and <name>_nebius.csv (--name, default test_check)
"""

from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import t as student_t
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "coverage"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import stopping
from balanced import FLOOR, Z, equal_chance_draws, proven_variance, reach_for
from tool_ab_check import calibrate

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data" / "test_check"
RESULTS = Path(__file__).parent / "results"
KAPPAS = np.geomspace(0.02, 2.0, 12)
BLOCK = 50
MIN_COVERAGE = 0.93  # kappa is tuned among those whose intervals cover on the tuning agents
CHECK_RATE = 2 * 0.1419 + 2 * 0.024  # $ per hour: a 2-CPU sandbox and about 2 GiB
NONE, PASS, FAIL = 0, 1, 2
VARIANTS = {"+ check": ("f", "resolved"), "step 0 + check": ("f0", "resolved"),
            "step 0 + P2P check": ("f0", "p2p")}


# --- data --------------------------------------------------------------------------------------


def grade_of(task: str, h: str) -> dict | None:
    p = DATA / "grades" / task / f"{h}.json"
    return json.loads(p.read_text()) if p.exists() else None


def verdict(g: dict, signal: str) -> int:
    if signal == "resolved":
        return PASS if g["resolved"] else FAIL
    return PASS if g["applied"] and g["p2p_fail"] == 0 else FAIL


def check_states(rec: dict, every: int, signal: str) -> tuple[np.ndarray, np.ndarray, int]:
    """State after steps 0..n-1 (none / pass / fail), the check's sandbox seconds paid after each
    step, and how many needed grades are missing."""
    n = len(rec["steps"])
    state, secs = np.zeros(n, dtype=int), np.zeros(n)
    cur, last, missing = NONE, None, 0
    for k in range(1, n):
        h = rec["steps"][k - 1]["diff"]
        if k % every == 0 and h != last:
            last = h
            if not h:
                cur = NONE
            else:
                g = grade_of(rec["task"], h)
                if g is None:
                    missing += 1
                    cur = NONE
                else:
                    cur = verdict(g, signal)
                    secs[k] = g["sandbox_seconds"]
        state[k] = cur
    return state, secs, missing


SKIPPED: list = []  # (agent, task) of runs left out because a needed grade is missing
SUBMISSIONS: dict = {}  # (agent, task) -> the logged submission, filled by assemble()


def load_base(source: str) -> pd.DataFrame:
    if source == "msa":
        d = pd.read_pickle(REPO / "data" / "predictor" / "cost_aware_inputs.pkl")
    else:
        d = pd.read_parquet(REPO / "data" / "openhands" / "pred_all_500x2.parquet")
    return d[["agent", "task_id", "k", "f", "next_cost", "outcome", "r_hat"]]


def assemble(source: str, every: int, base: pd.DataFrame | None = None) -> dict:
    """{agent: run table}: one row per replayed run with its arrays (per step k = 0..n-1)."""
    runs = json.loads((DATA / "runs.json").read_text())["runs"]
    base = load_base(source) if base is None else base
    keyed = {key: g.sort_values("k") for key, g in base.groupby(["agent", "task_id"])}
    r0 = base[base["k"] == 0].groupby("agent")["r_hat"].mean()  # each agent's mean at step 0, all its tasks
    out: dict[str, list] = {}
    for run in runs:
        if run["source"] != source:
            continue
        p = DATA / "replay" / run["agent"] / f"{run['task']}.json"
        if not p.exists():
            continue
        if source == "nebius" and not (grade_of(run["task"], "gold") or {}).get("resolved"):
            continue  # the task's gold patch does not pass its own tests here
        rec = json.loads(p.read_text())
        sub = run.get("submission", run["steps"][-1].get("submission") if run["steps"] else None)
        if sub is not None:
            SUBMISSIONS[(run["agent"], run["task"])] = sub
        agent = run["agent"] if source == "msa" else None
        g = keyed.get((agent, run["task"])) if agent else next(
            (v for (a, t), v in keyed.items() if t == run["task"]), None)
        if g is None:
            continue
        n = len(g)
        if n != len(rec["steps"]):
            continue
        row = {"agent": run["agent"], "task": run["task"], "y": int(g["outcome"].iloc[0]),
               "f": g["f"].to_numpy(), "cost": g["next_cost"].to_numpy().astype(float),
               "r_rel": g["r_hat"].to_numpy() / r0[g["agent"].iloc[0]], "rec": rec}
        row["f0"] = np.full(n, row["f"][0])
        missing = 0
        for sig in ("resolved", "p2p"):
            row[f"state_{sig}"], row[f"secs_{sig}"], m = check_states(rec, every, sig)
            missing += m
        row["missing"] = missing
        if missing:  # a diff could not be graded (its tests hang past the sandbox timeout)
            SKIPPED.append((run["agent"], run["task"]))
            continue
        out.setdefault(run["agent"], []).append(row)
    return out


# --- the layer ---------------------------------------------------------------------------------


def lg(p):
    return logit(np.clip(p, 1e-4, 1 - 1e-4))


def fit_layer(runs: list[dict], base: str, signal: str) -> dict:
    """{state: (a, b)}: logistic regression of the outcome on logit(base) in each checked state,
    every run weighted equally within a state."""
    out = {}
    for s in (PASS, FAIL):
        X, y, w = [], [], []
        for r in runs:
            m = r[f"state_{signal}"] == s
            if m.any():
                X.append(lg(r[base][m]))
                y.append(np.full(m.sum(), r["y"]))
                w.append(np.full(m.sum(), 1.0 / m.sum()))
        if not X:
            out[s] = None
            continue
        X, y, w = np.concatenate(X)[:, None], np.concatenate(y), np.concatenate(w)
        if len(np.unique(y)) < 2:
            out[s] = (float(lg(np.array([y.mean()]))[0]), 0.0)
            continue
        m = LogisticRegression(C=10.0).fit(X, y, sample_weight=w)
        out[s] = (float(m.intercept_[0]), float(m.coef_[0, 0]))
    return out


def apply_layer(r: dict, layer: dict, base: str, signal: str) -> np.ndarray:
    f = r[base].astype(float).copy()
    st = r[f"state_{signal}"]
    for s, ab in layer.items():
        if ab is not None:
            m = st == s
            f[m] = expit(ab[0] + ab[1] * lg(r[base][m]))
    return f


def arrays(runs: list[dict], fcol: str | None = None, layer: dict | None = None, base: str = "f",
           signal: str = "resolved", price: float | None = None) -> tuple:
    """Padded (F, cost, r_rel, full_cost) for baselines.py's machinery. With a layer, F holds
    the layered predictions and cost the checks (if priced); full_cost is always without checks."""
    T = max(len(r["f"]) for r in runs)
    n = len(runs)
    F, cost, rr = np.empty((n, T + 1)), np.zeros((n, T)), np.ones((n, T))
    for i, r in enumerate(runs):
        L = len(r["f"])
        f = apply_layer(r, layer, base, signal) if layer is not None else r[fcol or "f"]
        F[i, :L], F[i, L:] = f, r["y"]
        cost[i, :L] = r["cost"]
        rr[i, :L] = r["r_rel"]
    full = cost.sum(axis=1).mean()
    if layer is not None and price:
        for i, r in enumerate(runs):
            secs = r[f"secs_{signal}"]
            dollars = secs / 3600 * CHECK_RATE
            # the check after step k (k >= 1) is paid with step k, i.e. cost index k - 1
            cost[i, : len(secs) - 1] += dollars[1:] / price * 1e6
    rr = rr / rr[:, 0].mean()
    return F, cost, rr, full


# --- scoring (baselines.py's run(), with the full-run cost passed in) -------------------------


def reach_of(F, cost, r_rel, method: str, kappa: float) -> np.ndarray:
    if method == "PPI":
        return np.full_like(F[:, :-1], np.clip(kappa, FLOOR, 1.0))
    if method in ("active PPI", "stratified active PPI"):
        f0 = np.clip(F[:, 0], 1e-4, 1 - 1e-4)
        p1 = np.clip(kappa * np.sqrt(f0 * (1 - f0) / r_rel[:, 0]), FLOOR, 1.0)
        return np.repeat(p1[:, None], F.shape[1] - 1, axis=1)
    return reach_for(F, cost, r_rel, "cost-aware", kappa)


def score(job) -> dict:
    """job = (label, agent, F, cost, r_rel, full_cost, method, kappa, replicates, seed)."""
    label, agent, F, cost, r_rel, full_cost, method, kappa, replicates, seed = job
    rng = np.random.default_rng(seed)
    n, y = len(F), F[:, -1]
    target, var_y = y.mean(), y.var()
    paid_table = np.concatenate([np.zeros((n, 1)), np.cumsum(cost, axis=1)], axis=1)
    idx = rng.integers(0, n, (replicates, n))
    reach = reach_of(F, cost, r_rel, method, kappa)
    if "stratified" in method:
        if method == "stratified active PPI":
            reach = reach.copy()
            reach[:, 1:] = 1.0
        est, paid, omega, strata, steps = equal_chance_draws(F, reach, BLOCK, idx, paid_table, rng)
        v, df = proven_variance(est, F[idx, 0], steps >= 1, strata, omega, n)
    else:
        table = stopping.estimate_table(F, reach)
        u = rng.random((replicates, n))
        steps = stopping.sample_stop_steps(reach[idx], u)
        est, paid = table[idx, steps], paid_table[idx, steps]
        v, df = est.var(axis=1, ddof=1) / n, np.full(replicates, np.inf)
    mean = est.mean(axis=1)
    q = np.where(np.isinf(df), Z, student_t.ppf(0.975, np.where(np.isinf(df), 1.0, df)))
    half = q * np.sqrt(np.maximum(v, 0))
    return {"label": label, "agent": agent, "method": method, "kappa": kappa, "true_rate": target,
            "relative_compute": float((half.mean() / Z) ** 2 * n * paid.mean() / (var_y * full_cost)),
            "coverage": float((np.abs(mean - target) <= half).mean()),
            "bias": float(mean.mean() - target), "cost_fraction": float(paid.mean() / full_cost)}


def geo(s) -> float:
    return float(np.exp(np.log(np.asarray(s, dtype=float)).mean()))


# --- the designs -------------------------------------------------------------------------------


def designs(runs: list[dict], layer_fits: dict, price: float) -> dict:
    """{label: (method, F, cost, r_rel, full)} for one agent's runs."""
    out = {}
    F, c, rr, full = arrays(runs)
    for m in ("PPI", "active PPI", "stratified active PPI"):
        out[m] = (m, F, c, rr, full)
    out["in-run"] = ("in-run", F, c, rr, full)
    out["in-run, stratified"] = ("in-run, stratified", F, c, rr, full)
    for name, (base, signal) in VARIANTS.items():
        layer = layer_fits[name]
        for priced in (False, True):
            F2, c2, rr2, full2 = arrays(runs, layer=layer, base=base, signal=signal, price=price if priced else None)
            tag = "" if priced else " (free checks)"
            out[f"{name}{tag}"] = ("in-run", F2, c2, rr2, full2)
            out[f"{name}, stratified{tag}"] = ("in-run, stratified", F2, c2, rr2, full2)
    return out


def fit_layers(runs: list[dict]) -> dict:
    return {name: fit_layer(runs, base, sig) for name, (base, sig) in VARIANTS.items()}


def tune(groups: dict[str, list[dict]], layers: dict, price: float, reps: int, workers: int) -> pd.DataFrame:
    """Every design on every agent at every kappa (layers[agent]: the layer used on that agent)."""
    jobs = []
    for i, a in enumerate(sorted(groups)):
        for label, (m, F, c, rr, full) in designs(groups[a], layers[a], price).items():
            jobs += [(label, a, F, c, rr, full, m, k, reps, [i, j, 0]) for j, k in enumerate(KAPPAS)]
    with Pool(workers) as pool:
        return pd.DataFrame(pool.map(score, jobs, chunksize=4))


def final(eval_groups: dict[str, list[dict]], layers: dict, tuning: pd.DataFrame, held_in, price: float,
          reps: int, workers: int) -> pd.DataFrame:
    """Each agent of eval_groups scored at the kappa best on held_in(agent) in the tuning table."""
    log = tuning.assign(log=np.log(tuning["relative_compute"]))
    jobs = []
    for i, (a, runs) in enumerate(sorted(eval_groups.items())):
        g = log[log["agent"].isin(held_in(a))].groupby(["label", "kappa"])
        best = g["log"].mean().where(g["coverage"].mean() >= MIN_COVERAGE)  # valid intervals only
        for label, (m, F, c, rr, full) in designs(runs, layers[a], price).items():
            b = best.loc[label]
            k = float(b.idxmin()) if b.notna().any() else float(KAPPAS.max())
            jobs.append((label, a, F, c, rr, full, m, k, reps, [i, 1]))
    with Pool(workers) as pool:
        return pd.DataFrame(pool.map(score, jobs))


def summarize(res: pd.DataFrame) -> pd.DataFrame:
    t = res.groupby("label", sort=False).agg(
        geo_mean=("relative_compute", geo), worst=("relative_compute", "max"),
        coverage=("coverage", "mean"), worst_coverage=("coverage", "min"), tokens=("cost_fraction", "median"))
    ref = res[res["label"] == "stratified active PPI"].set_index("agent")["relative_compute"]
    t["vs_strat_active_PPI"] = [geo(res[res["label"] == lab].set_index("agent")["relative_compute"] / ref)
                                for lab in t.index]
    return t


# --- descriptive sections ----------------------------------------------------------------------


def canonical_match(r: dict) -> bool | None:
    """The replayed final diff equals the logged submission up to replay_checks.canonical."""
    from replay_checks import canonical

    rec = r["rec"]
    if rec.get("submission_matches") is None:
        return None
    sub = SUBMISSIONS.get((rec["agent"], rec["task"]))
    mine = rec["diffs"].get(rec["steps"][-1]["diff"], "")
    pre = rec.get("preexisting", [])
    return None if sub is None else canonical(sub, pre) == canonical(mine, pre)


def replay_table(groups: dict[str, list[dict]]) -> pd.DataFrame:
    rows = []
    for a, runs in groups.items():
        for r in runs:
            rec, steps = r["rec"], r["rec"]["steps"]
            last = steps[-1]["diff"]
            g = grade_of(r["task"], last) if last else {"resolved": False}
            rows.append({"agent": a, "task": r["task"], "y": r["y"],
                         "final_graded": None if g is None else int(g["resolved"]),
                         "submission_matches": rec.get("submission_matches"),
                         "submission_matches_canonical": canonical_match(r),
                         "rc_match": sum(s["rc"] == s["logged_rc"] for s in steps if s["logged_rc"] is not None),
                         "rc_known": sum(s["logged_rc"] is not None for s in steps),
                         "steps": len(steps), "missing_grades": r["missing"]})
    return pd.DataFrame(rows)


def at_fraction(r: dict, q: float, signal: str = "resolved") -> int:
    """The verdict on the tree after step round(q n) (every diff graded), none if empty."""
    n = len(r["rec"]["steps"])
    k = max(1, round(q * n))
    h = r["rec"]["steps"][k - 1]["diff"]
    if not h:
        return NONE
    g = grade_of(r["task"], h)
    return NONE if g is None else verdict(g, signal)


def timing_table(groups: dict[str, list[dict]], layers: dict) -> pd.DataFrame:
    rows = []
    for a, runs in sorted(groups.items()):
        y = np.array([r["y"] for r in runs])
        for q in (0.25, 0.5, 0.75, 1.0):
            st = np.array([at_fraction(r, q) for r in runs])
            row = {"agent": a, "fraction": q, "runs": len(runs), "solve_rate": y.mean(),
                   "pass_share": (st == PASS).mean(),
                   "resolved_already_passing": (st[y == 1] == PASS).mean() if (y == 1).any() else np.nan,
                   "p_resolved_given_pass": y[st == PASS].mean() if (st == PASS).any() else np.nan,
                   "p_resolved_given_fail": y[st == FAIL].mean() if (st == FAIL).any() else np.nan,
                   "p_resolved_given_no_edit": y[st == NONE].mean() if (st == NONE).any() else np.nan}
            if 0 < y.mean() < 1 and q < 1:
                ks = [max(0, round(q * len(r["f"])) - 0) for r in runs]
                fk = np.array([r["f"][min(k, len(r["f"]) - 1)] for r, k in zip(runs, ks)])
                f0 = np.array([r["f"][0] for r in runs])
                lay = layers[a]["step 0 + check"]
                comb = []
                for r, s0, s in zip(runs, f0, st):
                    ab = lay.get(s) if lay and s != NONE else None
                    comb.append(expit(ab[0] + ab[1] * lg(np.array([s0])))[0] if ab else s0)
                row.update({"auc_f0": roc_auc_score(y, f0), "auc_fk": roc_auc_score(y, fk),
                            "auc_f0_plus_check": roc_auc_score(y, np.array(comb))})
            rows.append(row)
    return pd.DataFrame(rows)


# --- main --------------------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--every", type=int, default=1, help="check after every n-th step (if the diff changed)")
    parser.add_argument("--token-price", type=float, default=1.0, help="$ per million tokens, to price checks")
    parser.add_argument("--tune-replicates", type=int, default=300)
    parser.add_argument("--replicates", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--name", default="test_check")
    parser.add_argument("--no-nebius", action="store_true")
    args = parser.parse_args()
    pd.set_option("display.width", 200)

    groups = assemble("msa", args.every)
    agents = sorted(groups)
    print(f"{sum(map(len, groups.values()))} mini-swe-agent runs from {len(agents)} agents "
          f"(checks after every {args.every} step(s); checks priced at ${args.token_price}/M tokens)")

    rep = replay_table(groups)
    rep.to_csv(RESULTS / f"{args.name}_replay.csv", index=False)
    print("\n1. Replay fidelity")
    s = rep.groupby("agent").agg(runs=("y", "size"), solve=("y", "mean"),
                                 submission_match=("submission_matches", "mean"),
                                 graded_final_agrees=("final_graded", lambda x: np.nan),
                                 missing_grades=("missing_grades", "sum"))
    ok = rep.dropna(subset=["final_graded"])
    s["graded_final_agrees"] = ok.assign(a=ok["final_graded"] == ok["y"]).groupby("agent")["a"].mean()
    s["rc_match"] = rep.groupby("agent")["rc_match"].sum() / rep.groupby("agent")["rc_known"].sum()
    s["canonical_match"] = rep.groupby("agent")["submission_matches_canonical"].mean()
    print(s.round(3).to_string())
    print(f"   runs left out for an ungradable diff: {SKIPPED or 'none'}")
    print(f"   all: submission match {rep['submission_matches'].mean():.3f} (canonical "
          f"{rep['submission_matches_canonical'].mean():.3f}), graded final = logged outcome "
          f"{(ok['final_graded'] == ok['y']).mean():.3f} ({len(ok)} runs), return codes "
          f"{rep['rc_match'].sum() / rep['rc_known'].sum():.3f}")

    loao = {a: [b for b in agents if b != a] for a in agents}
    layers = {a: fit_layers([r for b in loao[a] for r in groups[b]]) for a in agents}
    tim = timing_table(groups, layers)
    tim.to_csv(RESULTS / f"{args.name}_timing.csv", index=False)
    print("\n2. How early the tree passes the tests (diff after step round(fraction * n))")
    print(tim.round(3).to_string(index=False))
    for a in agents:
        print(f"   layer for {a[-30:]} (fit on the others): "
              + "; ".join(f"{n}: " + ", ".join(f"{'pass' if s == PASS else 'fail'} {v[0]:+.2f}{v[1]:+.2f}x"
                                               for s, v in layers[a][n].items() if v) for n in VARIANTS))

    tuning = tune(groups, layers, args.token_price, args.tune_replicates, args.workers)
    tuning.to_csv(RESULTS / f"{args.name}_tuning.csv", index=False)
    res = final(groups, layers, tuning, loao.get, args.token_price, args.replicates, args.workers)
    res.to_csv(RESULTS / f"{args.name}_compute.csv", index=False)
    print("\n3. Held-out agents (kappa and layer from the other replayed agents): compute and coverage")
    print(summarize(res).round(3).to_string())

    if args.no_nebius:
        return
    neb_base = load_base("nebius")
    neb_rep = replay_table(assemble("nebius", args.every, neb_base))
    if len(neb_rep):
        neb_rep.to_csv(RESULTS / f"{args.name}_replay_nebius.csv", index=False)
        ok = neb_rep.dropna(subset=["final_graded"])
        print(f"\n   Nebius: left out for an ungradable diff: {[t for a, t in SKIPPED if a == 'nebius'] or 'none'}")
        print(f"   Nebius ({len(neb_rep)} runs whose task's gold patch passes): submission match "
              f"{neb_rep['submission_matches'].mean():.3f} (canonical {neb_rep['submission_matches_canonical'].mean():.3f}), "
              f"graded final = logged outcome {(ok['final_graded'] == ok['y']).mean():.3f}, return codes "
              f"{neb_rep['rc_match'].sum() / neb_rep['rc_known'].sum():.3f}, solve rate {neb_rep['y'].mean():.3f}")
    everything = fit_layers([r for a in agents for r in groups[a]])
    neb = assemble("nebius", args.every, neb_base)
    if neb:
        neb_tim = timing_table(neb, {a: everything for a in neb})
        neb_tim.to_csv(RESULTS / f"{args.name}_timing_nebius.csv", index=False)
        print("   Nebius timing (layer from the mini-swe-agent agents)")
        print(neb_tim.round(3).to_string(index=False))
    rows = []
    for cal, base in {"as trained": neb_base, "cross-fit": calibrate(neb_base, "cross-fit")[0]}.items():
        neb = {f"nebius ({cal})": v for v in assemble("nebius", args.every, base).values()}
        if neb:
            rows.append(final(neb, {a: everything for a in neb}, tuning, lambda a: agents,
                              args.token_price, args.replicates, args.workers))
    if not rows:
        print("\n4. Nebius: no replayed runs yet")
        return
    neb_res = pd.concat(rows, ignore_index=True)
    neb_res.to_csv(RESULTS / f"{args.name}_nebius.csv", index=False)
    print("\n4. Nebius OpenHands runs (cross-scaffold; layer and kappa fitted on the mini-swe-agent agents only)")
    for a, g in neb_res.groupby("agent"):
        print(f"   {a}")
        print(summarize(g).round(3).to_string())


if __name__ == "__main__":
    main()
