"""Score live batches run with the balanced design (the final recipe), from their files.

    python -I predictor/live_balanced.py data/openhands_live/recipe_s1 data/openhands_live/recipe_s2 \
        --full data/openhands_live/full data/openhands_live/full_b --name live_recipe
    # tasks whose full runs are elsewhere: their resolve rate (tasks 100-300: 95 of 199, PR #10)
    python -I predictor/live_balanced.py data/openhands_live/recipe200_s1 --truth 0.4774 --name live_recipe_200

Each batch folder is what openhands_plugin/swebench/run_modal.py --design balanced writes: plan.json,
runs/<task>.shortstop.json and .decisions.jsonl, and eval/*.json, the grading report of the runs that
reached their end (tool_ab/evaluate.py). For each batch this script:
1. remakes the plan with the runtime (plugin_adapter.make_plan) and checks that it equals plan.json;
2. checks every run against the plan: its uniform, P_1 equal to its stratum's, each later P_k equal
   to min(P_{k-1}, the plan's policy at the logged prediction and remaining cost), and that the run
   went on exactly while its uniform stayed below P_k;
3. scores the batch with runtime.py's BalancedPlan: the final recipe (the proven interval with the
   scaled model floor, and from 200 tasks the cross-fitted shift) and, for comparison, the plain
   proven interval and the recipe with the cross-fitted shift switched the other way;
4. compares with full runs of the same tasks (--full): their resolve rate and their tokens.

Writes results/<name>.csv (one row per batch and scoring) and prints a summary. A run that ended on
an infrastructure error, or a finished run the report did not grade, stops the scoring: rerun or
regrade it first (the balanced design needs every planned task).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for path in (HERE, REPO / "src", REPO / "openhands_plugin"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
import plugin_adapter as pa
from runtime import Runtime
from shortstop_openhands.convert import load_report
from shortstop_openhands.status import is_infra_error

RESULTS = HERE / "results"
TOL = 1e-9
CROSSFIT_FROM = 200  # final_recipe.py's rule: the cross-fitted shift from 200 tasks per batch


def scorings(n_tasks: int) -> list[tuple[str, bool, bool]]:
    """(name, cross-fitted shift, scaled model floor): the final recipe at this batch size, the plain
    proven interval, and the recipe with the cross-fitted shift switched the other way (added below
    CROSSFIT_FROM tasks, removed from it), so each batch shows what the shift does."""
    on = n_tasks >= CROSSFIT_FROM
    return [("final recipe", on, True), ("proven interval", False, False),
            ("without the cross-fitted shift", False, True) if on else ("cross-fitted shift", True, True)]


def read_records(folder: Path) -> dict[str, dict]:
    records = {}
    for path in sorted((folder / "runs").glob("*.shortstop.json")):
        record = json.loads(path.read_text())
        records[record["instance_id"]] = record
    return records


def decision_rows(folder: Path, task: str) -> list[dict]:
    """The adapter's decision lines for the task's last attempt."""
    path = folder / "runs" / f"{task}.decisions.jsonl"
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    starts = [r["attempt"] for r in rows if r.get("event") == "run_start"]
    return [r for r in rows if r.get("event") == "decision" and starts and r["attempt"] == max(starts)]


def graded(folder: Path) -> tuple[set[str], set[str]]:
    """(resolved, graded) over the batch's grading reports."""
    resolved, scored = set(), set()
    for path in sorted((folder / "eval").glob("*.json")):
        res, sc = load_report(path)
        if sc is None:
            raise SystemExit(f"{path}: the report does not say which tasks it graded")
        resolved, scored = resolved | res, scored | sc
    return resolved, scored


def run_arrays(shortstop: dict, outcome: int | None) -> tuple[list[float], list[float], bool]:
    """(f, reach, finished) for runtime.Run from a plug-in record (controller.record): reach is
    P_1..P_s; f is f_0..f_s for a run stopped early, and the predictions with the outcome after
    them for a run that ended by itself (runtime.Run.finish)."""
    reach = [float(x) for x in np.cumprod(shortstop["continue_probs"])[: shortstop["s"]]]
    f = [float(x) for x in shortstop["predictions"]]
    if shortstop["stopped_early"]:
        return f, reach, False
    return [*f, float(outcome)], reach, True


def check_run(task: str, shortstop: dict, plan: pa.FrozenPlan, rows: list[dict]) -> list[str]:
    """How the run departs from the plan and its policy; empty if it does not."""
    problems = []
    u = plan.u[task]
    p = shortstop["continue_probs"]
    if not p:
        return ["no decision recorded"]
    P = np.cumprod(p)
    if abs(float(shortstop.get("uniform", -1.0)) - u) > TOL:
        problems.append(f"uniform {shortstop.get('uniform')} is not the plan's {u}")
    if abs(P[0] - plan.p1[task]) > TOL or abs(shortstop["predictions"][0] - plan.step0[task][0]) > TOL:
        problems.append("P_1 or f_0 is not the plan's")
    went_on = [bool(u < x) for x in P]
    if went_on != [True] * (len(P) - 1) + [not shortstop["stopped_early"]]:
        problems.append("the run did not go on exactly while its uniform stayed below P_k")
    if len(rows) != len(p):
        problems.append(f"{len(rows)} logged decisions for {len(p)} draws")
        return problems
    for k, row in enumerate(rows, 1):
        want = plan.p1[task] if k == 1 else min(P[k - 2], plan.target(row["f"], row["r_rel"]))
        if max(abs(row["reach"] - want), abs(row["reach"] - P[k - 1]),
               abs(row["f"] - shortstop["predictions"][k - 1])) > TOL:
            problems.append(f"step {k}: reach {row['reach']:.6g}, but the plan's policy gives {want:.6g}")
            break
    return problems


def step_tokens(record: dict) -> int:
    return int(sum(s["tokens_in"] + s["tokens_out"] for s in record["steps"]))


def full_runs(folders: list[Path]) -> tuple[dict[str, int], dict[str, int]]:
    """Full runs of the same tasks: {task: tokens} and {task: outcome}."""
    tokens, outcomes = {}, {}
    for folder in folders:
        resolved, scored = graded(folder)
        for task, record in read_records(folder).items():
            if task in scored:
                tokens[task], outcomes[task] = step_tokens(record), int(task in resolved)
    return tokens, outcomes


def score_batch(folder: Path, full_tokens: dict[str, int], truth: dict[str, int],
                truth_rate: float | None = None) -> tuple[list[dict], dict]:
    """truth_rate: the tasks' full-run resolve rate from elsewhere, used when --full does not cover
    every planned task."""
    data = json.loads((folder / "plan.json").read_text())
    plan = pa.FrozenPlan(data)
    remade = pa.make_plan(data["runtime"], plan.task_ids, seed=plan.seed, floor=plan.floor, kappa=plan.kappa,
                          model_floor=plan.model_scale, calibrate_from=data["calibrate_from"])
    if json.loads(json.dumps(remade)) != data:
        raise SystemExit(f"{folder}/plan.json is not the plan the runtime makes now: other models or settings")
    rt = Runtime.load(pa.resolve(data["runtime"]))
    if data["calibrate_from"]:
        rt = rt.calibrate(pa.read_outcomes(pa.resolve(data["calibrate_from"])))

    records = read_records(folder)
    missing = [t for t in plan.task_ids if t not in records]
    if missing:
        raise SystemExit(f"{folder}: {len(missing)} planned tasks have no record yet, e.g. {missing[:3]}")
    finished = [t for t in plan.task_ids if not records[t]["shortstop"]["stopped_early"]]
    resolved, scored = graded(folder) if finished else (set(), set())
    blocking = {t: "infrastructure error: rerun it" for t in finished if is_infra_error(records[t].get("exit_status"))}
    blocking |= {t: "finished but not graded" for t in finished if t not in scored and t not in blocking}
    if blocking:
        raise SystemExit(f"{folder}: " + "; ".join(f"{t}: {why}" for t, why in list(blocking.items())[:5]))

    runs, problems = {}, {}
    for t in plan.task_ids:
        shortstop = records[t]["shortstop"]
        found = check_run(t, shortstop, plan, decision_rows(folder, t))
        if found:
            problems[t] = found
        runs[t] = (*run_arrays(shortstop, int(t in resolved) if t in finished else None), step_tokens(records[t]))
    tokens = sum(r[3] for r in runs.values())
    if all(t in truth for t in plan.task_ids):
        truth_rate = float(np.mean([truth[t] for t in plan.task_ids]))
    base = {"batch": folder.name, "seed": plan.seed, "tasks": len(plan.task_ids), "floor": plan.floor,
            "kappa": plan.kappa, "truth": np.nan if truth_rate is None else float(truth_rate),
            "tokens": tokens, "token_share": tokens / sum(full_tokens[t] for t in plan.task_ids)
            if all(t in full_tokens for t in plan.task_ids) else np.nan,
            "runs_without_sandbox": sum(records[t].get("sandbox") is False for t in plan.task_ids),
            "problem_runs": len(problems)}
    rows = []
    for name, crossfit, use_floor in scorings(len(plan.task_ids)):
        bp = rt.plan(plan.task_ids, seed=plan.seed, design="balanced", floor=plan.floor, kappa=plan.kappa,
                     crossfit=crossfit, model_floor=plan.model_scale if use_floor else 0.0)
        for t, (f, reach, done_by_itself, tok) in runs.items():
            run = bp.start(t)
            run.f, run.reach, run.done, run.finished, run.tokens = f, reach, True, done_by_itself, tok
        result = bp.result()
        lo, hi = result["interval"]
        rows.append({**base, "scoring": name, "estimate": result["score"], "low": lo, "high": hi,
                     "half_width": result["half_width"], "runs_started": result["runs_started"],
                     "runs_finished": result["runs_finished"],
                     "covers_truth": None if truth_rate is None else bool(lo <= base["truth"] <= hi),
                     "crossfit_shift": json.dumps(result.get("crossfit_shift"))})
    return rows, problems


class StepCount:
    """A tracker that only counts steps: the replay looks predictions up by step."""

    def __init__(self):
        self.k = 0

    def update(self, step) -> None:
        self.k += 1


def replay_full_runs(data: dict, full_folders: list[Path], seeds) -> pd.DataFrame:
    """The batch's recipe replayed on full runs of the same tasks, for many plans (seeds): each run
    stops where its plan's draws would have stopped it. The runtime predicts from the full runs'
    logged steps, converted as the live plug-in converts them, so seed s replays plan s with the
    live run's own uniforms but the full runs' luck."""
    from runtime import as_dict
    from shortstop_openhands.steps import to_step_objects

    rt = Runtime.load(pa.resolve(data["runtime"]))
    if data["calibrate_from"]:
        rt = rt.calibrate(pa.read_outcomes(pa.resolve(data["calibrate_from"])))
    records, outcome = {}, {}
    for folder in full_folders:
        resolved, scored = graded(folder)
        for task, record in read_records(folder).items():
            if task in scored:
                records[task], outcome[task] = record, int(task in resolved)
    tasks = list(data["task_ids"])
    table, full_tokens = {}, 0
    for t in tasks:
        steps = [as_dict(s) for s in to_step_objects(records[t]["steps"], task_id=t, agent="openhands-qwen")]
        tracker, F, R = rt.tracker(t), [], []
        for k in range(len(steps) + 1):
            if k:
                tracker.update(steps[k - 1])
            f, r = rt.predict(t, tracker)
            F.append(f)
            R.append(r)
        table[t] = (steps, F, R)
        full_tokens += sum(int(s["tokens_in"]) + int(s["tokens_out"]) for s in steps)
    rt.tracker = lambda task_id: StepCount()
    rt.predict = lambda task_id, state: (table[task_id][1][state.k], table[task_id][2][state.k])
    truth = float(np.mean([outcome[t] for t in tasks]))
    rows = []
    for seed in seeds:
        bp = rt.plan(tasks, seed=seed, design="balanced", floor=float(data["floor"]), kappa=float(data["kappa"]),
                     crossfit=len(tasks) >= CROSSFIT_FROM, model_floor=float(data["model_floor"]))
        for t in tasks:
            run = bp.start(t)
            for step in table[t][0]:
                if not run.should_continue():
                    break
                run.observe(step)
            else:
                run.finish(outcome[t])
        result = bp.result()
        lo, hi = result["interval"]
        rows.append({"seed": seed, "estimate": result["score"], "low": lo, "high": hi,
                     "half_width": result["half_width"], "covers_truth": bool(lo <= truth <= hi),
                     "runs_started": result["runs_started"], "runs_finished": result["runs_finished"],
                     "token_share": result["tokens"] / full_tokens, "truth": truth})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("batches", nargs="+", type=Path, help="run folders written by run_modal.py --design balanced")
    parser.add_argument("--full", nargs="*", type=Path, default=[],
                        help="full runs of the same tasks (run folders with eval/*.json): the truth and the tokens")
    parser.add_argument("--truth", type=float, default=None,
                        help="the tasks' full-run resolve rate when their full runs are not here (e.g. 95/199 for "
                             "tasks 100-300, PR #10); --full's outcomes win when they cover every task")
    parser.add_argument("--name", default=None, help="write results/<name>.csv")
    parser.add_argument("--replay", type=int, default=0,
                        help="also replay the first batch's recipe on the --full runs for seeds 0..N-1")
    args = parser.parse_args()
    full_tokens, truth = full_runs([f.resolve() for f in args.full])
    rows, all_problems = [], {}
    for folder in args.batches:
        batch_rows, problems = score_batch(folder.resolve(), full_tokens, truth, args.truth)
        rows += batch_rows
        all_problems |= {f"{folder.name}/{t}": p for t, p in problems.items()}
    out = pd.DataFrame(rows)
    show = ["batch", "scoring", "estimate", "low", "high", "truth", "covers_truth", "runs_started",
            "runs_finished", "token_share", "problem_runs"]
    with pd.option_context("display.width", 200):
        print(out[show].round(4).to_string(index=False))
    for run, problems in all_problems.items():
        print(f"PROBLEM {run}: {'; '.join(problems)}")
    if args.name:
        out.to_csv(RESULTS / f"{args.name}.csv", index=False, float_format="%.6g")
        print(f"wrote {RESULTS / f'{args.name}.csv'}")
    if args.replay:
        data = json.loads((args.batches[0].resolve() / "plan.json").read_text())
        rep = replay_full_runs(data, [f.resolve() for f in args.full], range(args.replay))
        n, p = len(data["task_ids"]), rep["truth"].iloc[0]
        outcome_var = p * (1 - p) / n          # full runs' variance: the runs' own luck
        full_half = 1.96 * np.sqrt(outcome_var)
        # the replay holds each run's outcome fixed, so its spread over plans is the design's alone; a
        # live estimate has both, as in baselines.py's actual compute
        actual = (1 + rep.estimate.var(ddof=1) / outcome_var) * rep.token_share.mean()
        print(f"replay on the full runs, {len(rep)} plans: mean estimate {rep.estimate.mean():.4f} "
              f"(truth {p:.4f}), covers the full-run rate in {rep.covers_truth.mean():.3f} (outcomes held fixed), "
              f"tokens {rep.token_share.mean():.3f}, half-width {rep.half_width.mean():.3f} (full runs "
              f"{full_half:.3f}), compute at the reported width "
              f"{((rep.half_width / full_half) ** 2 * rep.token_share).mean():.3f}, at the actual spread {actual:.3f} "
              f"(design sd {rep.estimate.std(ddof=1):.4f})")
        live_seeds = sorted(out["seed"].unique())
        print(rep[rep.seed.isin(live_seeds)].round(4).to_string(index=False))
        if args.name:
            rep.to_csv(RESULTS / f"{args.name}_replay.csv", index=False, float_format="%.6g")
            print(f"wrote {RESULTS / f'{args.name}_replay.csv'}")


if __name__ == "__main__":
    main()
