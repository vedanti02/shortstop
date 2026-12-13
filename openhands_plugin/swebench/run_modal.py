"""Run SWE-bench Verified tasks with OpenHands and the shortstop plug-in in Modal sandboxes.

    python openhands_plugin/swebench/run_modal.py --mode full --slice 0:20 -w 10 \
        --out data/openhands_live/full
    python openhands_plugin/swebench/run_modal.py --mode stop --slice 0:20 -w 10 \
        --calibrate-from data/openhands_live/full/outcomes.json --out data/openhands_live/stop
    # the OpenHands-trained models instead of the Verified-trained ones (predictor/fetch_models.py):
    ...  --runtime data/predictor/runtime/openhands --predictor-tokens estimated
    # the final recipe's balanced design (predictor/results/final_recipe.md); --limit for a pilot.
    # Its kappa: 0.8658 below 200 tasks, 0.5696 from 200 (final_recipe.rule_kappa)
    python openhands_plugin/swebench/run_modal.py --mode stop --slice 0:100 -w 4 --seed 1 \
        --design balanced --floor 0.05 --kappa 0.8658 --model-floor 0.61 --out data/openhands_live/recipe_s1
    # tasks never run on this Modal account: build their images first, with the GPU server off
    ... the same command with --build-images -w 16, then the run itself

With --design balanced the batch is planned here before any sandbox starts (plan.json in --out,
predictor/plugin_adapter.make_plan): each sandbox gets the plan and runs with its task's uniform.
A run whose uniform is not below its P_1 never takes step 1, so it gets no sandbox: the same
controller and adapter decide it here and write its files. Score the batch with
predictor/live_balanced.py.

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
import sys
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


def task_image(instance: dict, calibration: Path | None, runtime: str = RUNTIME, tasks_file: str = TASKS,
               plan: Path | None = None):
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
    if plan is not None:
        image = image.add_local_file(plan, f"{REMOTE}/plan.json", copy=True)
    return image


def adapter_settings(task: str, args, log: str, calibration: str | None, plan: str | None) -> dict:
    """The adapter's settings for one run, as run_task.py builds them (stopping_settings)."""
    settings = {"runtime": args.runtime, "tasks_file": args.tasks_file, "slice": args.slice,
                "arm": args.mode, "log": log}
    if calibration:
        settings["calibrate_from"] = calibration
    return settings | ({"design": "balanced", "plan": plan} if plan else {})


def make_or_check_plan(args) -> Path:
    """--design balanced: the batch's plan in <out>/plan.json, made here before any sandbox starts. A
    rerun reuses it, and stops if the settings now give another plan."""
    for path in (REPO / "predictor", REPO / "src", REPO / "openhands_plugin"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    import plugin_adapter

    tasks = read_tasks(REPO / args.tasks_file, args.slice)
    plan = plugin_adapter.make_plan(args.runtime, tasks, seed=args.seed, floor=args.floor, kappa=args.kappa,
                                    model_floor=args.model_floor, calibrate_from=args.calibrate_from)
    path = args.out / "plan.json"
    if path.exists():
        if json.loads(path.read_text()) != json.loads(json.dumps(plan)):
            raise SystemExit(f"{path} holds a different plan: use a new --out, or delete it if no run used it")
    else:
        path.write_text(json.dumps(plan, indent=1))
    return path


def record_unstarted(task: str, args, plan_path: Path) -> dict:
    """A planned run whose uniform is not below its P_1 never takes step 1. The plug-in's controller
    and the adapter decide that here, with the plan a sandbox would get, and its files are written
    as run_task.py writes them; no sandbox starts and the model is never called."""
    import plugin_adapter
    from shortstop_openhands.controller import StopController

    runs = args.out / "runs"
    plan = json.loads(plan_path.read_text())
    settings = adapter_settings(task, args, str(runs / f"{task}.decisions.jsonl"),
                                str(args.calibrate_from) if args.calibrate_from else None, str(plan_path))
    controller = StopController(task, seed=args.seed, uniform=plan["tasks"][task]["u"],
                                predictor="plugin_adapter.predictor", predictor_kwargs=settings,
                                stop_policy="plugin_adapter.policy", stop_policy_kwargs=settings,
                                agent_name="openhands-qwen")
    try:
        if controller.decide([]):
            raise RuntimeError(f"{task}: the plan says this run does not start, but the controller started it")
    finally:
        for session in plugin_adapter._SESSIONS.values():
            session.close()
        plugin_adapter._SESSIONS.clear()
    (runs / f"{task}.shortstop.json").write_text(json.dumps({
        "instance_id": task, "exit_status": "EarlyStopped", "sdk_version": SDK,
        "shortstop": controller.record(0), "steps": [], "steps_estimated": [], "sandbox": False}, indent=1))
    (runs / f"{task}.patch").write_text("")
    return {"task": task, "exit_status": "EarlyStopped", "steps": 0, "stopped_early": True, "patch_chars": 0,
            "nudges": 0, "error": None, "sandbox": False}


def build_images(instances: list[dict], args) -> list[str]:
    """--build-images: build each task's sandbox image as run_task makes it, without starting a
    sandbox or calling the model, so the GPU server can stay off while images build. A task's first
    image takes minutes (its SWE-bench image and the OpenHands install); Modal caches it, so the run
    itself then starts at once. Returns the tasks whose build failed (rerun to retry them)."""
    import modal

    app = modal.App.lookup("shortstop-openhands", create_if_missing=True)

    def one(instance: dict) -> str | None:
        task = instance["instance_id"]
        try:
            task_image(instance, args.calibrate_from, args.runtime, args.tasks_file, args.plan_path).build(app)
        except Exception as e:  # noqa: BLE001 -- one failed build must not stop the others
            print(f"FAILED {task}: {repr(e)[:300]}", flush=True)
            return task
        print(f"built {task}", flush=True)
        return None

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        failed = [t for t in pool.map(one, instances) if t is not None]
    print(f"built {len(instances) - len(failed)} of {len(instances)} images"
          + (f"; {len(failed)} failed: rerun to retry them" if failed else ""), flush=True)
    return failed


def run_task(instance: dict, args, secret) -> dict:
    """One task in its own sandbox; returns the driver's result line and saves its files."""
    import modal

    task = instance["instance_id"]
    app = modal.App.lookup("shortstop-openhands", create_if_missing=True)
    sandbox = modal.Sandbox.create(image=task_image(instance, args.calibrate_from, args.runtime, args.tasks_file,
                                                    args.plan_path),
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
        if args.plan_path is not None:
            command += ["--plan", f"{REMOTE}/plan.json"]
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
    parser.add_argument("--design", choices=["standard", "balanced"], default="standard",
                        help="balanced: the final recipe's design, planned here before any sandbox starts")
    parser.add_argument("--floor", type=float, default=None, help="balanced: the reach floor p_min (default meta.json's)")
    parser.add_argument("--kappa", type=float, default=None, help="balanced: kappa (default the runtime's for the floor)")
    parser.add_argument("--model-floor", type=float, default=0.0,
                        help="balanced: the scaled model floor's c for scoring (0.61 in the final recipe)")
    parser.add_argument("--limit", type=int, default=None, help="start at most this many sandboxes (a pilot)")
    parser.add_argument("--build-images", action="store_true",
                        help="only build the images of the runs that would start, then exit: no sandbox, no model "
                             "call, so the GPU server can stay off until they are ready")
    args = parser.parse_args()
    if args.design == "balanced" and args.mode != "stop":
        parser.error("--design balanced is for --mode stop")
    runtime_files(args.runtime)  # fail before any sandbox starts if the models or gold tables are missing
    args.out = args.out.resolve()
    (args.out / "runs").mkdir(parents=True, exist_ok=True)
    args.plan_path = make_or_check_plan(args) if args.design == "balanced" else None

    import modal
    from dotenv import dotenv_values
    from swebench.harness.utils import load_swebench_dataset

    env = {**dotenv_values(REPO / "tool_ab" / ".env"), **os.environ}
    secret = modal.Secret.from_dict({k: env[k] for k in ("HOSTED_VLLM_API_BASE", "HOSTED_VLLM_API_KEY")})
    tasks = read_tasks(REPO / args.tasks_file, args.slice)
    todo = [t for t in tasks if not (args.out / "runs" / f"{t}.shortstop.json").exists()]
    print(f"{len(tasks)} tasks, {len(tasks) - len(todo)} already done, mode {args.mode}", flush=True)
    if args.plan_path is not None:
        plan = json.loads(args.plan_path.read_text())
        starts = {t for t in tasks if plan["tasks"][t]["u"] < plan["tasks"][t]["p1"]}
        print(f"balanced plan (seed {plan['seed']}, floor {plan['floor']}, kappa {plan['kappa']:.4f}): "
              f"{len(starts)} of {len(tasks)} runs start; the others are recorded here without a sandbox", flush=True)
        for task in [t for t in todo if t not in starts]:
            print(json.dumps(record_unstarted(task, args, args.plan_path)), flush=True)
        todo = [t for t in todo if t in starts]
    if args.limit is not None:
        todo = todo[:args.limit]
    instances = load_swebench_dataset(args.dataset, "test", todo) if todo else []
    if args.build_images:
        build_images(instances, args)
        return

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
