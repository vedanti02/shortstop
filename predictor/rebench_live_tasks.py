"""Pick SWE-rebench tasks for live runs whose difficulty another agent has already measured.

    python -I predictor/rebench_live_tasks.py          # writes tool_ab/configs/rebench_tasks.txt

Candidates are the tasks of openhands_check.py's two batches (the first 1000 task ids with a
logged run in Nebius's OpenHands data) that have at least --min-runs logged runs, so each task's
solve rate from Nebius's agent (Qwen3-Coder-480B, OpenHands 0.54) rests on several runs, and that
are in nebius/SWE-rebench's test split with a prebuilt image. --n of them are drawn at random
(seed 0), in sorted order. The live runs (openhands_plugin/swebench/run_modal.py --dataset
nebius/SWE-rebench) then use another model and another OpenHands, so the rate is another agent's.

Also writes data/openhands/rebench_live_rates.json: {task: [outcome of each logged run]}.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", type=Path, default=REPO / "data/openhands/nebius.jsonl.gz")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--min-runs", type=int, default=5)
    parser.add_argument("--out", type=Path, default=REPO / "tool_ab/configs/rebench_tasks.txt")
    args = parser.parse_args()

    from swebench.harness.utils import load_swebench_dataset

    outcomes: dict[str, dict[int, float]] = {}
    with gzip.open(args.runs, "rt") as f:
        for line in f:
            d = json.loads(line)
            task, _, run = d["task_id"].partition("@")
            outcomes.setdefault(task, {})[int(run or 0)] = float(d["outcome"])
    batch_tasks = sorted(outcomes)[:1000]
    enough = [t for t in batch_tasks if len(outcomes[t]) >= args.min_runs]
    available = {i["instance_id"] for i in load_swebench_dataset("nebius/SWE-rebench", "test", enough)
                 if i.get("docker_image")}
    pool = sorted(t for t in enough if t in available)
    pick = sorted(np.random.default_rng(0).choice(pool, size=args.n, replace=False))
    args.out.write_text("".join(f"{t}\n" for t in pick))
    rates = {t: [outcomes[t][r] for r in sorted(outcomes[t])] for t in pick}
    (REPO / "data/openhands/rebench_live_rates.json").write_text(json.dumps(rates))
    mean = np.mean([np.mean(v) for v in rates.values()])
    print(f"{len(batch_tasks)} batch tasks, {len(enough)} with >= {args.min_runs} runs, {len(pool)} with an "
          f"image; picked {len(pick)} (mean solve rate {mean:.2f}) -> {args.out}")


if __name__ == "__main__":
    main()
