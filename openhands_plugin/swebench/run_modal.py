"""Run SWE-bench Verified tasks with OpenHands and the shortstop plug-in in Modal sandboxes.

    python openhands_plugin/swebench/run_modal.py --mode full --slice 0:20 -w 10 \
        --out data/openhands_live/full
    python openhands_plugin/swebench/run_modal.py --mode stop --slice 0:20 -w 10 \
        --calibrate-from data/openhands_live/full/outcomes.json --out data/openhands_live/stop
    # the OpenHands-trained models instead of the Verified-trained ones (predictor/fetch_models.py):
    ...  --runtime data/predictor/runtime/openhands --predictor-tokens estimated

Each task gets a sandbox built from its prebuilt SWE-bench image plus Python 3.12, the pinned
OpenHands SDK, this repository's code and the runtime models. run_task.py runs the agent inside
it, so the agent loop and the repository are in one process and one machine, which is what the
plug-in supports. The model is the one served by tool_ab/serving/serve_qwen.py (URL and key from
tool_ab/.env). Tasks come from tool_ab/configs/tasks.txt, so a slice is the same tasks as the
tool A/B runs. --tasks-file and --dataset nebius/SWE-rebench run SWE-rebench tasks instead, each in
its own prebuilt image (grade them with tool_ab/evaluate.py --dataset nebius/SWE-rebench).

Outputs in --out: runs/<task>.shortstop.json, runs/<task>.decisions.jsonl, logs/<task>.log and
preds.json for tool_ab/evaluate.py. Finished tasks are skipped on a rerun. Then:

    python tool_ab/evaluate.py --preds <out>/preds.json --run-id openhands-full --out <out>/eval
    python -m shortstop_openhands.convert --runs <out>/runs --report <out>/eval/openhands-full.json \
        --agent openhands-qwen --out <out>
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
REMOTE = "/opt/shortstop"
PYTHON = "/opt/oh/bin/python"
SDK = "1.64.1"
DATASET = "princeton-nlp/SWE-bench_Verified"
SANDBOX_TIMEOUT_SECONDS = 2 * 60 * 60
RUNTIME = "data/predictor/runtime/all"
GOLD_TABLE = "data/meta/swebench_verified.parquet"
TASKS = "tool_ab/configs/tasks.txt"
IGNORE = ["**/__pycache__", "results", "*.md", "tests", "*.egg-info"]


def read_tasks(path: Path, spec: str) -> list[str]:
    lines = (line.strip() for line in path.read_text().splitlines())
    tasks = [line for line in lines if line and not line.startswith("#")]
    return tasks[slice(*[int(x) if x else None for x in spec.split(":")])] if spec else tasks


def runtime_files(runtime: str) -> list[str]:
    """The model folder and the gold patch tables its meta.json lists (paths from the repo root):
    what the sandbox needs to load those models. predictor/fetch_models.py makes them."""
    meta_path = REPO / runtime / "meta.json"
    if not meta_path.exists():
        raise SystemExit(f"{meta_path} is missing: run python predictor/fetch_models.py")
    tables = json.loads(meta_path.read_text()).get("gold_meta", [GOLD_TABLE])
    missing = [t for t in tables if not (REPO / t).exists()]
    if missing:
        raise SystemExit(f"gold tables missing: {', '.join(missing)}: run python predictor/fetch_models.py")
    return [runtime, *tables]


def base_image(instance: dict) -> str:
    """The task's prebuilt image: SWE-rebench tasks name theirs (docker_image), SWE-bench's follow
    swebench's naming."""
    if instance.get("docker_image"):
        return f"docker.io/{instance['docker_image']}:latest"
    name = instance["instance_id"].replace("__", "_1776_").lower()
    return f"docker.io/swebench/sweb.eval.x86_64.{name}:latest"


def task_image(instance: dict, calibration: Path | None, runtime: str = RUNTIME, tasks_file: str = TASKS):
    """The task's SWE-bench image with Python 3.12, OpenHands, this repository and the models."""
    import modal

    uv = "/root/.local/bin/uv"
    image = (
        modal.Image.from_registry(base_image(instance))
        .run_commands(
            "(curl -LsSf https://astral.sh/uv/install.sh || wget -qO- https://astral.sh/uv/install.sh) | sh",
            f"{uv} venv /opt/oh --python 3.12",
            f"{uv} pip install --python {PYTHON} openhands-sdk=={SDK} openhands-tools=={SDK} "
            "lightgbm pandas scipy pyarrow",
        )
        .add_local_dir(REPO / "src", f"{REMOTE}/src", copy=True, ignore=IGNORE)
        .add_local_dir(REPO / "predictor", f"{REMOTE}/predictor", copy=True, ignore=IGNORE)
        .add_local_dir(REPO / "coverage", f"{REMOTE}/coverage", copy=True, ignore=IGNORE)  # stopping.py
        .add_local_dir(REPO / "openhands_plugin", f"{REMOTE}/openhands_plugin", copy=True, ignore=IGNORE)
        .add_local_file(REPO / tasks_file, f"{REMOTE}/{tasks_file}", copy=True)
    )
    folder, *tables = runtime_files(runtime)
    image = image.add_local_dir(REPO / folder, f"{REMOTE}/{folder}", copy=True)
    for table in tables:
        image = image.add_local_file(REPO / table, f"{REMOTE}/{table}", copy=True)
    if calibration is not None:
        image = image.add_local_file(calibration, f"{REMOTE}/calibration.json", copy=True)
    return image


def run_task(instance: dict, args, secret) -> dict:
    """One task in its own sandbox; returns the driver's result line and saves its files."""
    import modal

    task = instance["instance_id"]
    app = modal.App.lookup("shortstop-openhands", create_if_missing=True)
    sandbox = modal.Sandbox.create(image=task_image(instance, args.calibrate_from, args.runtime, args.tasks_file),
                                   app=app, secrets=[secret],
                                   timeout=SANDBOX_TIMEOUT_SECONDS, cpu=2, memory=4096)
    try:
        def sh(command: str, stdin: str | None = None) -> tuple[str, int]:
            process = sandbox.exec("bash", "-c", f"{command} 2>&1")
            if stdin is not None:
                process.stdin.write(stdin.encode())
                process.stdin.write_eof()
                process.stdin.drain()
            return process.stdout.read(), process.wait()

        sh("mkdir -p /tmp/ss && cat > /tmp/ss/problem.txt", instance["problem_statement"])
        command = [PYTHON, f"{REMOTE}/openhands_plugin/swebench/run_task.py", "--task", task,
                   "--problem-file", "/tmp/ss/problem.txt", "--mode", args.mode, "--seed", str(args.seed),
                   "--tasks-file", args.tasks_file, "--slice", args.slice, "--out", "/tmp/ss/out",
                   "--max-iterations", str(args.max_iterations), "--runtime", args.runtime,
                   "--predictor-tokens", args.predictor_tokens]
        if args.calibrate_from is not None:
            command += ["--calibrate-from", f"{REMOTE}/calibration.json"]
        # conda's testbed environment, so the agent's shell runs the repository's own Python
        log, code = sh("source /opt/miniconda3/bin/activate testbed && cd /testbed && "
                       + " ".join(shlex.quote(c) for c in command))
        (args.out / "logs").mkdir(parents=True, exist_ok=True)
        (args.out / "logs" / f"{task}.log").write_text(log)
        result = next((json.loads(line.split(" ", 1)[1]) for line in reversed(log.splitlines())
                       if line.startswith("SHORTSTOP_RESULT ")), None)
        if result is None:
            return {"task": task, "error": f"the driver exited with {code} and no result; see logs/{task}.log"}
        for suffix in ("shortstop.json", "decisions.jsonl", "patch"):
            content, _ = sh(f"cat /tmp/ss/out/{shlex.quote(task)}.{suffix}")
            (args.out / "runs" / f"{task}.{suffix}").write_text(content)
        return result
    finally:
        sandbox.terminate()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["full", "stop"], required=True)
    parser.add_argument("--slice", required=True, help="slice of --tasks-file, e.g. 0:20")
    parser.add_argument("--tasks-file", default=TASKS, help="task ids, one per line, relative to the repo root")
    parser.add_argument("--dataset", default=DATASET,
                        help="where the tasks come from: nebius/SWE-rebench for SWE-rebench tasks")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--calibrate-from", type=Path, default=None, help="{task_id: 0 or 1} from full runs")
    parser.add_argument("--max-iterations", type=int, default=100)
    parser.add_argument("-w", "--workers", type=int, default=5)
    parser.add_argument("--runtime", default=RUNTIME,
                        help="the predictor's models: data/predictor/runtime/openhands for the OpenHands-trained ones")
    parser.add_argument("--predictor-tokens", choices=["logged", "estimated"], default="logged",
                        help="token counts the predictor sees; 'estimated' (characters / 4) for the OpenHands-trained models")
    args = parser.parse_args()
    runtime_files(args.runtime)  # fail before any sandbox starts if the models or gold tables are missing
    args.out = args.out.resolve()
    (args.out / "runs").mkdir(parents=True, exist_ok=True)

    import modal
    from dotenv import dotenv_values
    from swebench.harness.utils import load_swebench_dataset

    env = {**dotenv_values(REPO / "tool_ab" / ".env"), **os.environ}
    secret = modal.Secret.from_dict({k: env[k] for k in ("HOSTED_VLLM_API_BASE", "HOSTED_VLLM_API_KEY")})
    tasks = read_tasks(REPO / args.tasks_file, args.slice)
    todo = [t for t in tasks if not (args.out / "runs" / f"{t}.shortstop.json").exists()]
    print(f"{len(tasks)} tasks, {len(tasks) - len(todo)} already done, mode {args.mode}", flush=True)
    instances = load_swebench_dataset(args.dataset, "test", todo) if todo else []

    def one(instance: dict) -> dict:
        try:
            result = run_task(instance, args, secret)
        except Exception as e:  # noqa: BLE001 -- one broken sandbox must not stop the others
            result = {"task": instance["instance_id"], "error": repr(e)[:500]}
        print(json.dumps({k: (v if k != "error" or v is None else str(v)[-300:]) for k, v in result.items()}), flush=True)
        return result

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        list(pool.map(one, instances))

    preds = {}
    for task in tasks:
        patch = args.out / "runs" / f"{task}.patch"
        if patch.exists():
            preds[task] = {"instance_id": task, "model_name_or_path": f"openhands-qwen-{args.mode}",
                           "model_patch": patch.read_text()}
    (args.out / "preds.json").write_text(json.dumps(preds, indent=1))
    print(f"wrote {args.out / 'preds.json'}: {len(preds)} of {len(tasks)} tasks")


if __name__ == "__main__":
    main()
