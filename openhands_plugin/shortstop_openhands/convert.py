"""Convert runs saved by save_run() into the shared trajectory format.

    python -m shortstop_openhands.convert --runs path/to/runs --report eval_report.json \
        --agent openhands-baseline --out data/openhands_live

Reads <runs>/*.shortstop.json and an evaluation report, and writes <agent>.jsonl (one line per
step), <agent>.stops.json with what the plug-in recorded for each run (predictions, continue
probabilities, s, exit status) and <agent>.errors.json. The files and their conventions are
those of tool_ab/convert.py, so the same scoring code reads both.

The report can be the SWE-bench harness report ("resolved_ids" plus "unresolved_ids"), or a
per-task mapping {task_id: {"resolved": bool}}. A task the report did not score is left out,
not counted as unresolved; only a report with nothing but "resolved_ids" cannot say which
tasks it scored.

Outcome -1 means "stopped early, not evaluated": the plug-in stopped the run, so it has no
final result and the estimator does not need one. Runs that did not end with one of the
agent's own outcomes (see status.py) and unscored tasks are left out and listed in
<agent>.errors.json; rerun the first.

This module does not import OpenHands.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .status import is_infra_error
from .steps import UNKNOWN_OUTCOME, to_records

EMPTY_STEP = {"tokens_in": 0, "tokens_out": 0, "action": "", "observation": ""}
NOT_SCORED = "NotScored"


def load_report(report_path: Path) -> tuple[set[str], set[str] | None]:
    """(resolved tasks, scored tasks); scored is None when the report cannot tell."""
    data = json.loads(Path(report_path).read_text())
    if "resolved_ids" in data:
        resolved = set(data["resolved_ids"])
        if "unresolved_ids" not in data:
            return resolved, None
        return resolved, resolved | set(data["unresolved_ids"]) | set(data.get("empty_patch_ids") or [])
    scored = {task for task, result in data.items() if isinstance(result, dict) and "resolved" in result}
    return {task for task in scored if data[task]["resolved"]}, scored


def convert_run(run: dict, resolved: set[str], agent: str, scored: set[str] | None = None,
                tokens: str = "logged") -> tuple[list[dict], dict | None, str | None]:
    """One saved run to (step records, stop record, reason it is left out or None). tokens:
    "logged" (the SDK's counts) or "estimated" (characters / 4, for a replay through the
    OpenHands-trained models; needs runs saved with "steps_estimated")."""
    task_id = run["instance_id"]
    key = {"logged": "steps", "estimated": "steps_estimated"}[tokens]
    if key not in run and "steps" in run:
        raise ValueError(f"{task_id}: saved without {key!r}; save it with the current plug-in")
    record = run.get("shortstop") or {}
    exit_status = run.get("exit_status")
    if is_infra_error(exit_status):
        return [], None, str(exit_status)
    if record.get("stopped_early"):
        outcome = UNKNOWN_OUTCOME
    elif scored is not None and task_id not in scored:
        return [], None, NOT_SCORED
    else:
        outcome = int(task_id in resolved)
    steps = run.get(key) or [EMPTY_STEP]  # keep runs that ended before their first step
    records = to_records(steps, task_id=task_id, agent=agent, outcome=outcome)
    return records, {**record, "exit_status": exit_status}, None


def convert_runs(runs_dir: Path, resolved: set[str], agent: str, scored: set[str] | None = None,
                 tokens: str = "logged") -> tuple[list[dict], dict, dict]:
    """Returns (step records, stop records by task, left-out tasks with the reason)."""
    records: list[dict] = []
    stops: dict[str, dict] = {}
    errors: dict[str, str] = {}
    for path in sorted(Path(runs_dir).glob("*.shortstop.json")):
        run = json.loads(path.read_text())
        rows, stop, error = convert_run(run, resolved, agent, scored, tokens)
        if error is not None:
            errors[run["instance_id"]] = error
            continue
        records += rows
        stops[run["instance_id"]] = stop
    return records, stops, errors


def write_runs(records: list[dict], stops: dict, out_dir: Path, agent: str,
               errors: dict | None = None) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = agent.replace("/", "_")
    jsonl = out_dir / f"{name}.jsonl"
    jsonl.write_text("".join(json.dumps(r) + "\n" for r in records))
    (out_dir / f"{name}.stops.json").write_text(json.dumps(stops, indent=1))
    (out_dir / f"{name}.errors.json").write_text(json.dumps(errors or {}, indent=1))
    return jsonl


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, required=True, help="Folder of *.shortstop.json files")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--agent", default="openhands", help="Value of the `agent` field")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokens", choices=["logged", "estimated"], default="logged",
                        help="token counts to write: the SDK's, or characters / 4 for a replay through "
                             "the OpenHands-trained models")
    args = parser.parse_args(argv)

    resolved, scored = load_report(args.report)
    records, stops, errors = convert_runs(args.runs, resolved, args.agent, scored, args.tokens)
    path = write_runs(records, stops, args.out, args.agent, errors)
    n_resolved = len({r["task_id"] for r in records if r["outcome"] == 1})
    print(f"{args.agent}: {len(stops)} runs, {n_resolved} resolved, {len(records)} steps -> {path}")
    if errors:
        print(f"  {len(errors)} runs left out (errors or not scored): {sorted(set(errors.values()))}")


if __name__ == "__main__":
    main()
