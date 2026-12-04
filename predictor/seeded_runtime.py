"""A predictor runtime for a live seeded evaluation: 100 brand-new tasks, seeded by 3 cheap scouts.

    python -I predictor/seeded_runtime.py build    # -> data/predictor/runtime/seeded_scouts3/
    python -I predictor/seeded_runtime.py check    # offline validation -> results/seeded_runtime_*.csv

NEW_TASKS.md recommends seeding a benchmark nobody has run with a few cheap but competent "scout"
agents: their results on each task stand in for the solve rate among earlier agents, and later
agents then save compute (section 2: three of the cheapest agents bring later agents to 66% of
full-run compute). This script prepares that for a live run with Rishi's harness:

    python tool_ab/run_arm.py --arm <arm> --slice 0:100 --stop --runtime data/predictor/runtime/seeded_scouts3

The live run's tasks, the first 100 of tool_ab/configs/tasks.txt, are treated as brand-new: no run
of them is trained on. They are seeded by the three cheapest competent agents of the 37 SWE-bench
Verified agents (SCOUTS: gpt-5, gpt-5-mini and gpt-5.2, 150 to 176 thousand tokens per run, 60 to
69% solved), whose logged results stand in for the seeding runs.

build
    The two models export.py runtime trains, with its own functions, on the seeded data:
        success  train_lgbm.fit on the gold features, on the 34 other agents' runs of the other
                 400 tasks. task_rate is the 3 scouts' solve rate of the task (train_lgbm's
                 add_task_rate over the scouts), as with new_tasks.py --scouts: the scouts' own runs
                 are not trained on, so the rate never holds a row's own outcome and needs no
                 cross-fitting.
        cost     cost_aware.fit_reg on log(1 + tokens still to be spent), on a 400,000-row sample of
                 the same rows, as in export.py. Its task_cost input is the scouts' relative log
                 cost of the task (cost_aware.task_cost over the scouts; each scout's log tokens per
                 run minus its mean over the same tasks, as export.py centres them).
    meta.json is export.task_tables over the 100 seeded tasks with the scouts as the agents (so
    task_rate and task_cost cover exactly those tasks, and the defaults are their means), export.py's
    kappa (the usual tuned value), floor and strata, and a record of the seeding. Runtime.load and
    plugin_adapter read it as they read data/predictor/runtime/all.

check
    Replays the five Qwen3-Coder-30B full runs of the same 100 tasks as tool_ab_check.py does
    (predictions built step by step as runtime.py builds them live, checked against Runtime.predict;
    balanced.simulate with tasks resampled and the runtime's kappa), through this runtime and through
    data/predictor/runtime/all (known tasks: trained on all 500 tasks, with the 37 agents' solve
    rate). The runs: Rishi's four tool A/B arms of Nov 23 (data/tool_ab) and the second baseline run
    made for the probes (data/probes/qwen-baseline.jsonl, here qwen-baseline-2).
    Calibration, as plugin_adapter does with run_arm.py --calibrate-from:
        none          the runtime as trained
        earlier run   one logit shift from another run's outcomes on these tasks (Runtime.calibrate);
                      each run gets the run that would come first (EARLIER, as related_runs.FIRST:
                      the variants the baseline, each baseline run the other one). Every other
                      direction is scored too.
    Also:
        section 4     both runtimes under NEW_TASKS.md section 4's protocol (probe_gain: recalibrated
                      on the run's other tasks, tracking at its best kappa), next to that section's
                      numbers (results/related_runs.csv)
        verified      the 34 non-scout Verified agents on the 100 tasks (seen on the other 400), next
                      to held-out-agent predictions on known tasks (data/predictor/cost_aware_inputs.pkl)
        live path     the runtime loaded as run_arm.py --stop loads it (plugin_adapter, calibrated
                      from a run file), answering every logged step of a run: its predictions and
                      reach probabilities must equal the replay's

Output: predictor/results/seeded_runtime_{designs,signal,section4,verified,summary}.csv; per-step
predictions and the live-path check's decision log in data/predictor/seeded_runtime/.

The live run (local run_arm.py: tool_ab/remote/full_run.py ships only data/predictor/runtime/all).
Calibrate it: as trained, the models expect an agent like the 37 Verified agents, and on the Qwen
replays they cost more than full runs, with intervals covering under 90%. E.g. the search arm,
calibrated on the baseline's earlier full run (the run that would come first):

    python tool_ab/run_arm.py --arm search --slice 0:100 -w 16 --stop \\
        --runtime data/predictor/runtime/seeded_scouts3 \\
        --calibrate-from tool_ab/calibration/qwen-baseline.json -o data/tool_ab/seeded-100/runs/search
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "coverage"))
sys.path.insert(0, str(HERE))
from balanced import reach_for, simulate
from cost_aware import fit_reg, task_cost
from export import BLOCK, FEATURES, FLOOR, task_tables
from plugin_adapter import read_outcomes, read_tasks, slice_tasks
from runtime import Runtime, shift_probabilities
from tool_ab_check import largest_gap_to_runtime, predict_runs, run_arrays
from train_lgbm import GROUPS, add_task_rate, fit

from shortstop import load_trajectories

# The three cheapest agents in tokens per run (new_tasks.py --scouts cheapest), 60 to 69% solved.
SCOUTS = ["20250807_mini-v1.7.0_gpt-5", "20250807_mini-v1.7.0_gpt-5-mini",
          "20251211_mini-v1.17.2_gpt-5.2-2025-12-11"]
# The live run's tasks, read as run_arm.py and plugin_adapter read them. Paths are repo-relative.
TASKS_FILE = Path("tool_ab/configs/tasks.txt")
SLICE = "0:100"
RUNTIME_DIR = Path("data/predictor/runtime/seeded_scouts3")
KNOWN_DIR = Path("data/predictor/runtime/all")
WORK = Path("data/predictor/seeded_runtime")
GOLD_META = ["data/meta/swebench_verified.parquet"]
COST_ROWS = 400_000  # the remaining-cost model's training sample, as in export.py
RESULTS = HERE / "results"

RUNS = {"qwen-baseline": Path("data/tool_ab/qwen-baseline.jsonl"),
        "qwen-descriptions": Path("data/tool_ab/qwen-descriptions.jsonl"),
        "qwen-search": Path("data/tool_ab/qwen-search.jsonl"),
        "qwen-compressed": Path("data/tool_ab/qwen-compressed.jsonl"),
        "qwen-baseline-2": Path("data/probes/qwen-baseline.jsonl")}
# The run each one would follow in practice (related_runs.FIRST): the variants follow the baseline,
# and the two baseline runs (the same agent and config, run twice) follow each other.
EARLIER = {"qwen-baseline": "qwen-baseline-2", "qwen-descriptions": "qwen-baseline", "qwen-search": "qwen-baseline",
           "qwen-compressed": "qwen-baseline", "qwen-baseline-2": "qwen-baseline"}
RERUNS = {"qwen-baseline", "qwen-baseline-2"}
# NEW_TASKS.md section 4 (results/related_runs.csv) names the runs by arm
SECTION4_NAME = {"qwen-baseline": "baseline", "qwen-descriptions": "descriptions", "qwen-search": "search",
                 "qwen-compressed": "compressed", "qwen-baseline-2": "second baseline run"}
RUNTIMES = {"seeded": RUNTIME_DIR, "known": KNOWN_DIR}
STANDARD = ("cost-aware", "independent", "naive")  # runtime.py's standard design, the plug-in's


def at(path: Path) -> Path:
    return path if path.is_absolute() else REPO / path


def geo(x) -> float:
    return float(np.exp(np.mean(np.log(np.asarray(x, float)))))


def seeded_tasks() -> list[str]:
    return slice_tasks(read_tasks(at(TASKS_FILE)), SLICE)


def cheapest(features: pd.DataFrame, tasks) -> list[str]:
    """Agents by mean tokens per run on these tasks, cheapest first (new_tasks.py --scouts cheapest)."""
    rows = features[features["task_id"].isin(set(tasks))]
    return list(rows.groupby(["agent", "task_id"])["next_cost"].sum().groupby("agent").mean().sort_values().index)


def relative_log_cost(features: pd.DataFrame, agents: list[str], tasks) -> pd.DataFrame:
    """Each agent's log tokens per run of each task minus its mean over these tasks (export.py's
    rel_log_cost, restricted to these agents and tasks)."""
    rows = features[features["agent"].isin(agents) & features["task_id"].isin(set(tasks))]
    log_cost = np.log(rows.groupby(["agent", "task_id"])["next_cost"].sum().unstack("agent").clip(lower=1))
    return log_cost - log_cost.mean()


# -- build ------------------------------------------------------------------------------------------

def build(seed: int = 0) -> None:
    start = time.time()
    features = pd.read_pickle(at(FEATURES)).sort_values(["agent", "task_id", "k"]).reset_index(drop=True)
    features["task"] = features["task_id"]
    outcomes = features[features["k"] == 0].pivot(index="task_id", columns="agent", values="outcome").dropna()
    new = seeded_tasks()
    train_tasks = [t for t in outcomes.index if t not in set(new)]
    if len(new) != 100 or not set(new) <= set(outcomes.index) or len(train_tasks) != len(outcomes) - len(new):
        raise SystemExit(f"expected 100 seeded tasks among the {len(outcomes)} Verified tasks")
    if not set(SCOUTS) <= set(outcomes.columns) or set(cheapest(features, train_tasks)[:3]) != set(SCOUTS):
        raise SystemExit(f"the scouts should be the 3 cheapest agents on the training tasks: "
                         f"{cheapest(features, train_tasks)[:3]}")

    # the 34 other agents' runs of the 400 other tasks: no run of a seeded task, no scout run
    agents = [a for a in sorted(outcomes.columns) if a not in SCOUTS]
    d = features[features["agent"].isin(agents) & features["task"].isin(train_tasks)].copy()
    assert not d["task"].isin(new).any() and not d["agent"].isin(SCOUTS).any()
    run = d.groupby(["agent", "task_id"], sort=False)["next_cost"]
    d["log_remaining"] = np.log1p(run.transform(lambda s: s[::-1].cumsum()[::-1]))
    # the scouts' results stand in for the task's solve rate and cost among other agents
    d["task_rate"] = add_task_rate(d, outcomes.loc[train_tasks], SCOUTS, leave_own_out=False)
    d["task_cost"] = task_cost(d, relative_log_cost(features, SCOUTS, train_tasks), SCOUTS, crossfit=False)
    if d[["task_rate", "task_cost"]].isna().any().any():
        raise SystemExit("a training task lacks the scouts' results")

    success_cols, cost_cols = GROUPS["gold"], GROUPS["gold"] + ["task_cost"]
    train = d.sample(min(len(d), COST_ROWS), random_state=seed)
    cost = fit_reg(train, cost_cols, "log_remaining", seed)
    success = fit(d, success_cols, None, seed)

    tuned = pd.read_csv(RESULTS / "cost_aware.csv")  # export.py's kappa: the usual tuned value
    kappa = float(tuned.loc[tuned["rule"] == "+ predicted cost", "kappa"].mode().iloc[0])
    out = at(RUNTIME_DIR)
    out.mkdir(parents=True, exist_ok=True)
    success.save_model(str(out / "success.txt"), num_iteration=success.best_iteration)
    cost.save_model(str(out / "cost.txt"), num_iteration=cost.best_iteration)
    meta = {"success_features": success_cols, "cost_features": cost_cols, "success_models": ["success.txt"],
            **task_tables(outcomes.loc[new], SCOUTS, relative_log_cost(features, SCOUTS, new), d),
            "kappa": kappa, "floor": FLOOR, "block": BLOCK, "training_agents": agents, "gold_meta": GOLD_META,
            "training_data": str(FEATURES),
            "seeding": {"scouts": SCOUTS, "tasks_file": str(TASKS_FILE), "slice": SLICE, "tasks": len(new),
                        "training_tasks": len(train_tasks), "training_rows": len(d),
                        "built_by": "predictor/seeded_runtime.py build",
                        "note": "task_rate and task_cost are the scouts' results on the seeded tasks; no run "
                                "of a seeded task and no scout run was trained on"}}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))

    rt = Runtime.load(out)
    f0 = pd.Series({t: rt.predict(t, rt.tracker(t))[0] for t in new})
    rate = pd.Series(meta["task_rate"])
    print(f"wrote {RUNTIME_DIR}: {len(agents)} training agents, {len(train_tasks)} tasks, {len(d):,} rows, "
          f"kappa {kappa:.4f}, trees {success.best_iteration} (success) / {cost.best_iteration} (cost), "
          f"{time.time() - start:.0f}s")
    print(f"scouts' solve rate on the {len(new)} seeded tasks {rate.mean():.3f} "
          f"(0/1/2/3 of 3 solved: {(rate * 3).round().value_counts().sort_index().astype(int).tolist()}); "
          f"mean step-0 prediction {f0.mean():.3f}, its correlation with the scouts' rate "
          f"{np.corrcoef(f0, rate.reindex(f0.index))[0, 1]:.2f}")


# -- check ------------------------------------------------------------------------------------------

def kappas_for(rt: Runtime) -> dict[str, float]:
    """tool_ab_check.py's kappas: tracking as tuned in cost_aware.py, the runtime's for the learned cost."""
    tuned = pd.read_csv(RESULTS / "cost_aware.csv")
    return {"tracking": float(tuned.loc[tuned["rule"] == "tracking", "kappa"].mode().iloc[0]),
            "cost-aware": float(rt.meta["kappa"])}


def load_runs() -> dict:
    """{(task, run name): steps}; both baseline files name their agent qwen-baseline, so runs are
    renamed after their file."""
    runs = {}
    for name, path in RUNS.items():
        for (task, _), steps in load_trajectories(at(path)).items():
            runs[(task, name)] = steps
    return runs


def calibration_sources(run: str) -> list[str | None]:
    return [None, *[s for s in RUNS if s != run]]


def replay(rts: dict[str, Runtime], runs: dict, replicates: int, pool) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Per runtime, run and calibration source: the simulated designs and the step-0 signal."""
    outcomes = {name: read_outcomes(at(path)) for name, path in RUNS.items()}  # as --calibrate-from reads them
    preds, shifts, jobs, labels, signal = {}, {}, [], [], []
    for rname, rt in rts.items():
        pred = predict_runs(rt, runs)
        shifts[rname] = {src: rt.calibrate(outcomes[src]).shift for src in RUNS}
        gap = max(largest_gap_to_runtime(rt, runs, pred, s) for s in (0.0, shifts[rname]["qwen-baseline"]))
        print(f"{rname}: {len(runs)} runs, {len(pred):,} step prefixes; largest gap to Runtime.predict on 3 runs, "
              f"unshifted and shifted: {gap:.1e}; shifts from each run: "
              + ", ".join(f"{s} {v:+.2f}" for s, v in shifts[rname].items()))
        if gap > 1e-6:
            raise SystemExit("the batched predictions differ from Runtime.predict")
        preds[rname] = pred.assign(runtime=rname)
        kappas = kappas_for(rt)
        for i, run in enumerate(RUNS):
            g = pred[pred["agent"] == run]
            for src in calibration_sources(run):
                shift = 0.0 if src is None else shifts[rname][src]
                h = g.assign(f=shift_probabilities(g["f"].to_numpy(), shift))
                labels.append({"runtime": rname, "run": run, "source": src or "none", "shift": shift,
                               "first": src == EARLIER[run], "rerun": src is not None and {src, run} == RERUNS})
                # the same seed per run: every runtime and calibration sees the same resampled batches
                jobs.append((f"{rname}|{run}|{src}", *run_arrays(h), kappas, replicates, [], i))
                first = h[h["k"] == 0]
                signal.append({**labels[-1], "solve_rate": first["outcome"].mean(), "mean_f0": first["f"].mean(),
                               "brier_0": ((first["f"] - first["outcome"]) ** 2).mean(),
                               "auc_0": roc_auc_score(first["outcome"], first["f"])})
    rows = []
    for label, result in zip(labels, pool.map(simulate, jobs)):
        rows += [{**label, **{k: v for k, v in r.items() if k != "agent"}} for r in result]
    return pd.DataFrame(rows), pd.DataFrame(signal), preds


def standard(designs: pd.DataFrame) -> pd.DataFrame:
    p, d, i = STANDARD
    return designs[(designs["policy"] == p) & (designs["design"] == d) & (designs["interval"] == i)]


def summary_table(designs: pd.DataFrame) -> pd.DataFrame:
    """The standard design per run: as trained, and calibrated on the run that would come first;
    then geometric means, and the mean over calibrations from any other arm (18 directions)."""
    s = standard(designs)
    rows = []
    for rname in RUNTIMES:
        for cal, pick in [("none", s["source"] == "none"), ("earlier run (EARLIER)", s["first"])]:
            g = s[(s["runtime"] == rname) & pick].set_index("run").reindex(list(RUNS))
            row = {"runtime": rname, "calibration": cal}
            for run in RUNS:
                row[f"{run}: compute"] = g.loc[run, "relative_compute_reported"]
                row[f"{run}: coverage"] = g.loc[run, "coverage"]
            row |= {"geo mean compute": geo(g["relative_compute_reported"]), "mean coverage": g["coverage"].mean(),
                    "worst coverage": g["coverage"].min(), "tokens spent": g["cost_fraction"].mean()}
            rows.append(row)
        other = s[(s["runtime"] == rname) & (s["source"] != "none") & ~s["rerun"]]
        rows.append({"runtime": rname, "calibration": f"any other arm ({len(other)} directions)",
                     "geo mean compute": geo(other["relative_compute_reported"]),
                     "mean coverage": other["coverage"].mean(), "worst coverage": other["coverage"].min(),
                     "tokens spent": other["cost_fraction"].mean()})
    return pd.DataFrame(rows)


def section4(preds: dict, replicates: int, seed: int) -> pd.DataFrame:
    """NEW_TASKS.md section 4's protocol on both runtimes, next to that section's numbers."""
    import probe_gain as pg  # imported here: only this part needs it

    rows = []
    for rname, pred in preds.items():
        for run in RUNS:
            g = pred[pred["agent"] == run]
            x = g[["agent", "task_id", "k", "next_cost", "outcome"]]
            s = pg.score(x, pg.with_probe(x, g["f"].to_numpy(), seed, probe=False), replicates, seed)
            rows.append({"predictor": f"{rname} runtime, recalibrated", "run": run, **s})
    ref = pd.read_csv(RESULTS / "related_runs.csv")
    first = {SECTION4_NAME[r]: f"earlier run: {SECTION4_NAME[EARLIER[r]]}" for r in RUNS}
    for label, pick in [("section 4: none (recalibrated only)", ref["kind"] == "nothing"),
                        ("section 4: 3 random earlier agents", ref["kind"] == "3 earlier agents"),
                        ("section 4: the run that would come first", ref["variant"] == ref["scored run"].map(first)),
                        ("section 4: all 37 agents", ref["kind"] == "37 earlier agents")]:
        for run in RUNS:
            g = ref[pick & (ref["scored run"] == SECTION4_NAME[run])]
            rows.append({"predictor": label, "run": run, "compute": geo(g["compute"]),
                         "coverage": g["coverage"].mean(), "AUC at 0%": g["AUC at 0%"].mean(), "draws": len(g)})
    return pd.DataFrame(rows)


def verified(rt: Runtime, replicates: int, pool) -> pd.DataFrame:
    """The 34 non-scout Verified agents on the 100 seeded tasks, through the seeded runtime (agents seen
    on the other 400 tasks, tasks new), and their held-out-agent predictions on known tasks."""
    new = set(seeded_tasks())
    features = pd.read_pickle(at(FEATURES))
    agents = sorted(a for a in features["agent"].unique() if a not in SCOUTS)
    x = features[features["agent"].isin(agents) & features["task_id"].isin(new)].copy()
    x["task_rate"] = x["task_id"].map(rt.meta["task_rate"])
    x["task_cost"] = x["task_id"].map(rt.meta["task_cost"])
    f = np.mean([m.predict(x[rt.meta["success_features"]]) for m in rt.success_models], axis=0)
    x["f"] = shift_probabilities(f)
    x["r_hat"] = np.maximum(np.expm1(rt.cost_model.predict(x[rt.meta["cost_features"]])), 1.0)
    known = pd.read_pickle(at(Path("data/predictor/cost_aware_inputs.pkl")))  # cost_aware.py: each agent held out
    known = known[known["agent"].isin(agents) & known["task_id"].isin(new)]
    kappas, jobs, labels = kappas_for(rt), [], []
    for label, d in [("seeded runtime (new tasks, agent seen elsewhere)", x),
                     ("held-out agent, known tasks (cost_aware_inputs)", known)]:
        for i, (agent, g) in enumerate(d.groupby("agent", sort=True)):
            first = g[g["k"] == 0]
            labels.append({"predictor": label, "agent": agent, "auc_0": roc_auc_score(first["outcome"], first["f"])})
            jobs.append((agent, *run_arrays(g), kappas, replicates, [], 1000 + i))
    rows = []
    for label, result in zip(labels, pool.map(simulate, jobs)):
        rows += [{**label, **{k: v for k, v in r.items() if k != "agent"}} for r in result]
    return pd.DataFrame(rows)


def live_path(pred: pd.DataFrame, runs: dict, run: str = "qwen-baseline") -> dict:
    """Load the runtime as run_arm.py --stop does (plugin_adapter's predictor and policy, calibrated from
    the earlier run's file) and ask it about every logged step of one run: its predictions and reach
    probabilities must equal the replay's."""
    import plugin_adapter

    log = WORK / "check.decisions.jsonl"
    at(log).unlink(missing_ok=True)
    settings = {"runtime": str(RUNTIME_DIR), "tasks_file": str(TASKS_FILE), "slice": SLICE, "arm": run,
                "calibrate_from": str(RUNS[EARLIER[run]]), "log": str(log)}
    predictor, policy = plugin_adapter.predictor(**settings), plugin_adapter.policy()
    session = plugin_adapter.session_for(settings)
    rt = session.rt
    g = pred[pred["agent"] == run]
    F, cost, r_rel = run_arrays(g.assign(f=shift_probabilities(g["f"].to_numpy(), rt.shift)))
    reach = reach_for(F, cost, r_rel, "cost-aware", rt.meta["kappa"])
    gap_f = gap_reach = 0.0
    tasks = sorted(g["task_id"].unique())
    for i, task in enumerate(tasks):
        steps, f, P = runs[(task, run)], [], 1.0
        for k in range(len(steps)):  # before step k + 1, as the plug-in asks
            f.append(predictor(steps[:k], task_id=task))
            P *= policy(steps[:k], f, task_id=task)
            gap_f, gap_reach = max(gap_f, abs(f[-1] - F[i, k])), max(gap_reach, abs(P - reach[i, k]))
    session.close()
    out = {"run": run, "calibrate_from": str(RUNS[EARLIER[run]]), "tasks_planned": session.summary["tasks"],
           "runs_replayed": len(tasks), "steps": len(g), "shift": rt.shift, "mean_f0": session.summary["mean_f0"],
           "largest_prediction_gap": gap_f, "largest_reach_gap": gap_reach, "log": str(log)}
    print(f"live path ({run}, calibrated from {out['calibrate_from']}): {out['tasks_planned']} tasks planned, "
          f"shift {rt.shift:+.3f}, {len(g):,} steps asked; largest gap to the replay: predictions {gap_f:.1e}, "
          f"reach probabilities {gap_reach:.1e}")
    if gap_f > 1e-9 or gap_reach > 1e-9:
        raise SystemExit("the live path answers differently from the replay")
    return out


def check(replicates: int, section4_replicates: int, verified_replicates: int, workers: int, seed: int) -> None:
    rts = {name: Runtime.load(at(path)) for name, path in RUNTIMES.items()}
    new = set(seeded_tasks())
    meta = rts["seeded"].meta
    if set(meta["task_rate"]) != new or set(meta["task_cost"]) != new or set(meta["training_agents"]) & set(SCOUTS):
        raise SystemExit(f"{RUNTIME_DIR} is not the seeded runtime: run build first")
    runs = load_runs()
    if not {t for t, _ in runs} <= new:
        raise SystemExit("a Qwen run is outside the seeded tasks")
    at(WORK).mkdir(parents=True, exist_ok=True)
    with Pool(workers) as pool:
        designs, signal, preds = replay(rts, runs, replicates, pool)
        ver = verified(rts["seeded"], verified_replicates, pool)
    pd.concat(preds.values(), ignore_index=True).to_pickle(at(WORK / "predictions_qwen.pkl"))
    designs.to_csv(RESULTS / "seeded_runtime_designs.csv", index=False)
    signal.to_csv(RESULTS / "seeded_runtime_signal.csv", index=False)
    ver.to_csv(RESULTS / "seeded_runtime_verified.csv", index=False)
    summary = summary_table(designs)
    summary.to_csv(RESULTS / "seeded_runtime_summary.csv", index=False)
    s4 = section4(preds, section4_replicates, seed)
    s4.to_csv(RESULTS / "seeded_runtime_section4.csv", index=False)
    live = live_path(preds["seeded"], runs)
    (at(WORK) / "live_path_check.json").write_text(json.dumps(live, indent=1))

    pd.set_option("display.width", 250)
    print(f"\n1. Standard design (runtime.py's, the plug-in's), {replicates} resampled batches: compute for the "
          "reported width relative to full runs, and coverage")
    sig = signal[signal["source"] == "none"].set_index(["runtime", "run"])
    for rname in RUNTIMES:
        print(f"   {rname} runtime, step-0 AUC: " + ", ".join(f"{r} {sig.loc[(rname, r), 'auc_0']:.2f}" for r in RUNS))
    cols = [c for c in summary.columns if c.endswith(("compute", "coverage"))] + ["tokens spent"]
    print(summary[["runtime", "calibration", *cols]].round(3).to_string(index=False))
    print("\n2. NEW_TASKS.md section 4's protocol (recalibrated on the run's other tasks, tracking at its best kappa)")
    t = s4.pivot_table(index="predictor", columns="run", values="compute", sort=False)[list(RUNS)]
    t["geo mean"] = s4.groupby("predictor", sort=False)["compute"].apply(geo)
    t["coverage"] = s4.groupby("predictor", sort=False)["coverage"].mean()
    t["AUC at 0%"] = s4.groupby("predictor", sort=False)["AUC at 0%"].mean()
    print(t.round(3).to_string())
    print(f"\n3. The 34 non-scout Verified agents on the 100 seeded tasks ({verified_replicates} resampled batches)")
    for (label, policy), g in ver[ver["design"] == "independent"].groupby(["predictor", "policy"], sort=False):
        print(f"   {label}, {policy}: compute geo mean {geo(g['relative_compute_reported']):.1%}, median "
              f"{g['relative_compute_reported'].median():.1%}, above 100%: {(g['relative_compute_reported'] > 1).sum()}; "
              f"coverage {g['coverage'].mean():.1%} (worst {g['coverage'].min():.1%}); step-0 AUC {g['auc_0'].mean():.3f}")
    print(f"\nwrote predictor/results/seeded_runtime_{{designs,signal,section4,verified,summary}}.csv and {WORK}/")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("what", choices=["build", "check"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--replicates", type=int, default=4000, help="check: resampled batches per run (tool_ab_check's)")
    parser.add_argument("--section4-replicates", type=int, default=1000, help="check: as related_runs.py")
    parser.add_argument("--verified-replicates", type=int, default=2000, help="check: per Verified agent")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.what == "build":
        build(args.seed)
    else:
        check(args.replicates, args.section4_replicates, args.verified_replicates, args.workers, args.seed)


if __name__ == "__main__":
    main()
