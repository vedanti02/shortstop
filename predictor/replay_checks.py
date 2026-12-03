"""Replay logged agent runs in their task images and grade the working tree along the way.

    python -I predictor/replay_checks.py sample --agents <a> <b> ... --tasks 60     # mini-swe-agent runs
    python -I predictor/replay_checks.py sample-nebius --tasks 80                  # Nebius OpenHands runs
    python -I predictor/replay_checks.py replay -w 16                              # every sampled run
    python -I predictor/replay_checks.py grade -w 16                               # the diffs to check
    python -I predictor/replay_checks.py status

The question (test_check.py): how early in a run does the agent's working tree already pass the
task's tests? A logged run is replayed command by command in the task's own image, and after
every step the tree's diff against the base commit is recorded (through a scratch git index, so
the agent's own index is untouched). Chosen diffs are then graded as SWE-bench grades a
submission: in a fresh sandbox from the base image (none of the replay's side effects carry
over), the diff applied, the task's eval script run (FAIL_TO_PASS and PASS_TO_PASS), the log
scored with swebench's get_eval_report (tool_ab/evaluate.py does the grading).

Two sources:
    mini-swe-agent (data/swebench_verified/<agent>.jsonl.gz, SWE-bench Verified): each action's
        one ```bash block runs as mini-swe-agent ran it (DockerEnvironment, v1.x swebench.yaml):
        a fresh `bash -lc` with cwd /testbed, its env (PAGER=cat, ...) and a 60 s timeout. Only
        text-format agents are replayed (v2.0.0 logs flatten tool calls without a separator).
    Nebius OpenHands (nebius/SWE-rebench-openhands-trajectories, SWE-rebench tasks): the raw
        tool calls with their full arguments. execute_bash runs in a shell whose working directory
        and exported variables persist from call to call, as OpenHands' session does;
        str_replace_editor create / str_replace / insert / undo_edit are applied by a small
        editor script with OpenHands' rules (old_str must occur exactly once). The repository's
        path in the runs (/workspace/<name>) is linked to the image's /testbed.

Which diffs are graded (grade): for Nebius tasks the gold patch (as <hash> "gold"), and every
distinct non-empty diff at the steps of the check schedule
(--every: steps that are multiples of it, the last step, and 25/50/75% of the run, the latter
only for the descriptive table). Grades are cached by (task, diff hash), so a diff that does not
change between checks is graded once. Everything is resumable: replays go to
data/test_check/replay/<agent>/<task>.json, grades to data/test_check/grades/<task>/<hash>.json,
with each sandbox's wall time, for the Modal cost (CPU sandbox: $0.1419 / core / hour).

Output: data/test_check/{runs.json, replay/, grades/, logs/}
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import random
import re
import shlex
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tool_ab"))

OUT = REPO / "data" / "test_check"
VERIFIED = "princeton-nlp/SWE-bench_Verified"
REBENCH = "nebius/SWE-rebench"
NEBIUS = "datasets/nebius/SWE-rebench-openhands-trajectories/trajectories.parquet"
APP = "shortstop-testcheck"
BASH_BLOCK = re.compile(r"```bash\s*\n(.*?)\n```", re.DOTALL)  # mini-swe-agent's action regex
RETURNCODE = re.compile(r"<returncode>(-?\d+)</returncode>")
MSA_ENV = {"PAGER": "cat", "MANPAGER": "cat", "LESS": "-R", "PIP_PROGRESS_BAR": "off", "TQDM_DISABLE": "1"}
STEP_TIMEOUT = 60  # mini-swe-agent's swebench.yaml
OH_TIMEOUT = 120  # OpenHands' hard timeout for a blocking command
CPU_RATE = 0.1419  # $ per core-hour, Modal CPU sandboxes
MEM_RATE = 0.024  # $ per GiB-hour
SCRATCH_INDEX = "/tmp/.shortstop_index"
FRACTIONS = (0.25, 0.5, 0.75)


def sha(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:16]


def image_name(task: str) -> str:
    return f"docker.io/swebench/sweb.eval.x86_64.{task.replace('__', '_1776_').lower()}:latest"


class Box:
    """A Modal sandbox from one image, timed for the cost ledger."""

    def __init__(self, image: str, cpu: float, timeout: int = 2 * 3600):
        import modal

        self.cpu, self.start = cpu, time.time()
        app = modal.App.lookup(APP, create_if_missing=True)
        self.sandbox = modal.Sandbox.create(image=modal.Image.from_registry(image), app=app,
                                            timeout=timeout, cpu=cpu, workdir="/testbed")

    def exec(self, args: list[str], timeout: int | None = None, env: dict | None = None,
             stdin: str | None = None) -> tuple[str, int]:
        p = self.sandbox.exec(*args, timeout=timeout, env=env, workdir="/testbed", text=False)
        if stdin is not None:
            data = stdin.encode()
            for i in range(0, len(data), 1 << 20):  # Modal's stdin buffer is bounded
                p.stdin.write(data[i:i + (1 << 20)])
                p.stdin.drain()
        p.stdin.write_eof()  # no command waits on input: docker exec without -i gives none
        p.stdin.drain()
        out = p.stdout.read()
        err = p.stderr.read()
        # as mini-swe-agent decodes: errors="replace"
        return (out + err).decode("utf-8", errors="replace"), p.wait()

    def run(self, command: str, stdin: str | None = None) -> tuple[str, int]:  # tool_ab.evaluate.Sandbox
        return self.exec(["bash", "-c", f"{command} 2>&1"], stdin=stdin)

    def seconds(self) -> float:
        return time.time() - self.start

    def terminate(self) -> None:
        self.end = time.time()
        with contextlib.suppress(Exception):  # already gone
            self.sandbox.terminate()


def dollars(seconds: float, cpu: float, mem_gib: float = 1.0) -> float:
    return seconds / 3600 * (cpu * CPU_RATE + mem_gib * MEM_RATE)


# --- runs ------------------------------------------------------------------------------------


def msa_steps(agent: str, task: str) -> list[dict]:
    """[{k, command, rc}] of one logged mini-swe-agent run (rc: the logged return code)."""
    import pandas as pd

    d = pd.read_json(REPO / "data" / "swebench_verified" / f"{agent}.jsonl.gz", lines=True)
    return msa_steps_from(d[d["task_id"] == task])


def msa_steps_from(rows) -> list[dict]:
    steps = []
    for _, r in rows.sort_values("step").iterrows():
        blocks = BASH_BLOCK.findall(r["action"])
        rc = RETURNCODE.search(r["observation"] or "")
        steps.append({"k": int(r["step"]), "command": blocks[0].strip() if len(blocks) == 1 else None,
                      "rc": int(rc.group(1)) if rc else None,
                      "submission": (r["observation"] or "") if "FINAL_OUTPUT" in r["action"] else None})
    return steps


def load_runs() -> dict:
    path = OUT / "runs.json"
    return json.loads(path.read_text()) if path.exists() else {"runs": []}


def save_runs(runs: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "runs.json").write_text(json.dumps(runs, indent=1))


def cmd_sample(args) -> None:
    """Pick tasks (the same ones for every agent) and write the runs to replay."""
    import pandas as pd

    inputs = pd.read_pickle(REPO / "data" / "predictor" / "cost_aware_inputs.pkl")
    tasks = sorted(inputs["task_id"].unique())
    rng = random.Random(args.seed)
    chosen = sorted(rng.sample(tasks, args.tasks))
    runs = load_runs()
    have = {(r["agent"], r["task"]) for r in runs["runs"]}
    for agent in args.agents:
        d = pd.read_json(REPO / "data" / "swebench_verified" / f"{agent}.jsonl.gz", lines=True)
        for task in chosen:
            if (agent, task) in have:
                continue
            rows = d[d["task_id"] == task]
            runs["runs"].append({"source": "msa", "agent": agent, "task": task,
                                 "outcome": int(rows["outcome"].iloc[0]), "steps": msa_steps_from(rows)})
    save_runs(runs)
    print(f"{len(runs['runs'])} runs in {OUT / 'runs.json'}")


# --- Nebius OpenHands runs ---------------------------------------------------------------------


def oh_call(call: dict) -> tuple[str, dict]:
    fn = call.get("function") or {}
    a = fn.get("arguments") or {}
    if isinstance(a, str):
        try:
            a = json.loads(a)
        except json.JSONDecodeError:
            a = {"command": a}
    return fn.get("name") or "", a if isinstance(a, dict) else {}


def oh_steps(messages: list[dict]) -> list[dict]:
    """One step per assistant message, as convert_openhands.to_steps counts them; each step's
    tool calls in order: {tool, args}. rc: the last logged exit code of the step's bash calls."""
    steps = []
    for msg in messages:
        role = msg.get("role")
        if role == "assistant":
            calls = [oh_call(c) for c in (msg.get("tool_calls") or [])]
            steps.append({"k": len(steps) + 1, "calls": [{"tool": n, "args": a} for n, a in calls], "rc": None})
        elif role == "tool" and steps:
            content = msg.get("content") or ""
            content = content if isinstance(content, str) else json.dumps(content)
            m = re.findall(r"exit code (-?\d+)", content)
            if m:
                steps[-1]["rc"] = int(m[-1])
    return steps


def cmd_sample_nebius(args) -> None:
    """Nebius runs: the first run of tasks from openhands_check.py's two batches that have a
    prebuilt SWE-rebench image, drawn at random."""
    import pandas as pd
    import pyarrow.parquet as pq
    from datasets import load_dataset
    from huggingface_hub import HfFileSystem

    pred = pd.read_parquet(REPO / "data" / "openhands" / "pred_all_500x2.parquet")
    pool_tasks = set(pred["task_id"].unique())
    meta = {}
    for split in ("test",):  # the split the grader (evaluate.load_specs) reads
        try:
            ds = load_dataset(REBENCH, split=split)
        except Exception as e:  # noqa: BLE001
            print(f"split {split}: {e}")
            continue
        for r in ds.select_columns(["instance_id", "docker_image"]):
            if r["instance_id"] in pool_tasks and r["docker_image"]:
                meta.setdefault(r["instance_id"], {"split": split, "docker_image": r["docker_image"]})
    rng = random.Random(args.seed)
    chosen = set(rng.sample(sorted(meta), min(args.tasks, len(meta))))
    print(f"{len(meta)} of {len(pool_tasks)} tasks have an image; {len(chosen)} drawn")
    found = {}
    fs = HfFileSystem()
    with fs.open(NEBIUS) as fh:
        pf = pq.ParquetFile(fh)
        for g in range(pf.num_row_groups):
            ids = pf.read_row_group(g, columns=["instance_id"]).column(0).to_pylist()
            want = [i for i, t in enumerate(ids) if t in chosen and t not in found]
            if not want:
                continue
            t = pf.read_row_group(g, columns=["instance_id", "trajectory", "resolved", "model_patch"]).to_pylist()
            for i in want:
                if t[i]["instance_id"] not in found:  # the first run, as one_run_per_task keeps
                    found[t[i]["instance_id"]] = t[i]
            if len(found) == len(chosen):
                break
    runs = load_runs()
    have = {(r["agent"], r["task"]) for r in runs["runs"]}
    for task, r in sorted(found.items()):
        if ("nebius", task) in have:
            continue
        workspace = None
        for msg in r["trajectory"]:
            m = re.search(r"<uploaded_files>\s*(\S+)\s*</uploaded_files>", str(msg.get("content") or ""))
            if m:
                workspace = m.group(1)
                break
        runs["runs"].append({"source": "nebius", "agent": "nebius", "task": task, "outcome": int(r["resolved"]),
                             "image": f"docker.io/{meta[task]['docker_image']}:latest", "split": meta[task]["split"],
                             "workspace": workspace, "submission": r["model_patch"] or "",
                             "steps": oh_steps(r["trajectory"])})
    save_runs(runs)
    print(f"{len(runs['runs'])} runs in {OUT / 'runs.json'}")


EDITOR = r'''
import json, os, sys
state = "/tmp/.shortstop_editor"
os.makedirs(state, exist_ok=True)
a = json.loads(sys.stdin.read())
cmd, path = a.get("command"), a.get("path", "")
hist = os.path.join(state, path.replace("/", "%"))
def read(p):
    with open(p, encoding="utf-8", errors="surrogateescape") as f:
        return f.read()
def write(p, s):
    with open(p, "w", encoding="utf-8", errors="surrogateescape") as f:
        f.write(s)
def push(old):
    h = json.load(open(hist)) if os.path.exists(hist) else []
    h.append(old)
    json.dump(h, open(hist, "w"))
try:
    if cmd == "create":
        if os.path.exists(path):
            sys.exit("file exists")
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        write(path, a.get("file_text") or "")
        push(None)
    elif cmd == "str_replace":
        s = read(path)
        old, new = a.get("old_str") or "", a.get("new_str") or ""
        n = s.count(old) if old else 0
        if n == 0 and old.strip():
            old, new = old.strip(), new.strip()
            n = s.count(old)
        if n != 1:
            sys.exit(f"{n} occurrences")
        push(s)
        write(path, s.replace(old, new, 1))
    elif cmd == "insert":
        s = read(path)
        lines = s.split("\n")
        at = int(a.get("insert_line"))
        if at < 0 or at > len(lines):
            sys.exit("bad line")
        push(s)
        new = (a.get("new_str") or "").split("\n")
        write(path, "\n".join(lines[:at] + new + lines[at:]))
    elif cmd == "undo_edit":
        h = json.load(open(hist)) if os.path.exists(hist) else []
        if not h:
            sys.exit("no history")
        old = h.pop()
        json.dump(h, open(hist, "w"))
        if old is None:
            os.remove(path)
        else:
            write(path, old)
except SystemExit:
    raise
except Exception as e:
    sys.exit(str(e))
'''

OH_WRAP = """if [ -f /tmp/.oh_env ]; then source /tmp/.oh_env
else source /opt/miniconda3/bin/activate testbed >/dev/null 2>&1 || true; fi
cd "$(cat /tmp/.oh_cwd 2>/dev/null || echo {start})"
source /tmp/.oh_cmd
__rc=$?
pwd > /tmp/.oh_cwd
export -p > /tmp/.oh_env
exit $__rc
"""


# --- replay ------------------------------------------------------------------------------------


def tree_diff(box: Box, base: str) -> str:
    """The working tree against the base commit, untracked files included (what the agent's
    `git add -A && git diff --cached` submits), through a scratch index. Files that were already
    untracked in the image before step 1 (/tmp/.shortstop_preexisting; SWE-rebench images ship
    an issue.md) are left out: they are part of the base tree the grader starts from."""
    out, _ = box.exec(["bash", "-c", (f"cd /testbed && cp -f .git/index {SCRATCH_INDEX} 2>/dev/null; "
                       f"GIT_INDEX_FILE={SCRATCH_INDEX} git add -A >/dev/null 2>&1; "
                       "if [ -s /tmp/.shortstop_preexisting ]; then "
                       f"GIT_INDEX_FILE={SCRATCH_INDEX} git rm -q --cached --ignore-unmatch "
                       "--pathspec-from-file=/tmp/.shortstop_preexisting >/dev/null 2>&1; fi; "
                       f"GIT_INDEX_FILE={SCRATCH_INDEX} git diff --cached {base}")], timeout=120)
    return out


def replay_path(run: dict) -> Path:
    return OUT / "replay" / run["agent"] / f"{run['task']}.json"


def replay_one(run: dict) -> dict:
    path = replay_path(run)
    if path.exists():
        return json.loads(path.read_text())
    box = Box(run.get("image") or image_name(run["task"]), cpu=1)
    rec = {"agent": run["agent"], "task": run["task"], "outcome": run["outcome"], "steps": [], "diffs": {}}
    try:
        base, _ = box.exec(["bash", "-c", "cd /testbed && git rev-parse HEAD"], timeout=60)
        base = base.strip().splitlines()[-1]
        rec["base"] = base
        pre, _ = box.exec(["bash", "-c", ("cd /testbed && git ls-files --others --exclude-standard "
                           "| tee /tmp/.shortstop_preexisting")], timeout=60)
        rec["preexisting"] = pre.split()
        if run["source"] == "nebius":
            ws = run.get("workspace") or "/workspace/repo"
            box.exec(["bash", "-c", (f"mkdir -p {shlex.quote(str(Path(ws).parent))} && "
                      f"ln -sfn /testbed {shlex.quote(ws)}")], timeout=60)
            box.exec(["bash", "-c", "cat > /tmp/.shortstop_editor.py"], stdin=EDITOR, timeout=60)
        for step in run["steps"]:
            t0 = time.time()
            rc = replay_step(box, run, step)
            diff = tree_diff(box, base)
            h = sha(diff) if diff.strip() else ""
            if h:
                rec["diffs"].setdefault(h, diff)
            rec["steps"].append({"k": step["k"], "rc": rc, "logged_rc": step.get("rc"), "diff": h,
                                 "seconds": round(time.time() - t0, 2)})
        sub = run.get("submission", run["steps"][-1].get("submission") if run["steps"] else None)
        if sub is not None:
            rec["submission"] = sha(sub) if sub.strip() else ""
            sub = without_files(sub, rec["preexisting"])  # Nebius's patches include the image's issue.md
            rec["submission_matches"] = normalize(sub) == normalize(rec["diffs"].get(rec["steps"][-1]["diff"], ""))
    except Exception:  # noqa: BLE001 -- recorded; the run is replayed again next time
        rec["error"] = traceback.format_exc()
    finally:
        box.terminate()
        rec["sandbox_seconds"] = round(box.end - box.start, 1)
    if "error" not in rec:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rec))
    return rec


def without_files(diff: str, paths: list[str]) -> str:
    """The diff without the sections of these files."""
    parts = re.split(r"(?m)^(?=diff --git )", diff)
    return "".join(x for x in parts if not any(x.startswith(f"diff --git a/{q} ") for q in paths))


def normalize(diff: str) -> str:
    """A diff without its index lines and trailing space, for comparing submissions."""
    return "\n".join(line.rstrip() for line in diff.strip().splitlines() if not line.startswith("index "))


def canonical(diff: str, preexisting: list[str] = ()) -> str:
    """A diff for comparing with the logged submission, without what the environment and not the
    agent decides: file modes (new files are 0755 in the replay's sandboxes), the setup files
    the Sphinx images modify before the agent starts (tox.ini, setup.py), and files already
    untracked in the image."""
    d = without_files(diff, ["tox.ini", "setup.py", *preexisting])
    return "\n".join(line for line in normalize(d).splitlines()
                     if not re.match(r"(new file mode|old mode|new mode|deleted file mode)", line))


def replay_step(box: Box, run: dict, step: dict) -> int | None:
    if run["source"] == "msa":
        if not step["command"]:
            return None  # a format error: mini-swe-agent ran nothing
        _, rc = box.exec(["bash", "-lc", step["command"]], timeout=STEP_TIMEOUT, env=MSA_ENV)
        return rc
    rc = None
    start = run.get("workspace") or "/testbed"
    for call in step["calls"]:
        tool, a = call["tool"], call["args"]
        if tool == "execute_bash":
            command = str(a.get("command", ""))
            if not command.strip() or a.get("is_input") in (True, "true"):
                continue  # input to a running process: nothing is running in the replay
            box.exec(["bash", "-c", "cat > /tmp/.oh_cmd"], stdin=command + "\n", timeout=60)
            _, rc = box.exec(["bash", "-lc", OH_WRAP.format(start=shlex.quote(start))], timeout=OH_TIMEOUT)
        elif tool == "str_replace_editor" and a.get("command") in ("create", "str_replace", "insert", "undo_edit"):
            box.exec(["bash", "-lc", "python3 /tmp/.shortstop_editor.py || python /tmp/.shortstop_editor.py"],
                     stdin=json.dumps(a), timeout=60)
    return rc


# --- grading -----------------------------------------------------------------------------------


def harness():
    """tool_ab/evaluate.py (named so it does not clash with predictor/evaluate.py)."""
    import importlib.util

    if "tool_ab_evaluate" not in sys.modules:
        spec = importlib.util.spec_from_file_location("tool_ab_evaluate", REPO / "tool_ab" / "evaluate.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules["tool_ab_evaluate"] = module
        spec.loader.exec_module(module)
    return sys.modules["tool_ab_evaluate"]


_specs: dict = {}


def load_all_specs(tasks: list[str], dataset: str) -> None:
    for s in harness().load_specs(dataset, sorted(set(tasks))):
        _specs[s.instance_id] = s


def grade_path(task: str, h: str) -> Path:
    return OUT / "grades" / task / f"{h}.json"


def grade_one(task: str, h: str, diff: str, image: str | None) -> dict:
    path = grade_path(task, h)
    if path.exists():
        return json.loads(path.read_text())
    evaluate = harness()
    spec = _specs[task]
    boxes = []

    def make(_):
        boxes.append(Box(image or image_name(task), cpu=2, timeout=evaluate.SANDBOX_TIMEOUT_SECONDS))
        return boxes[-1]

    pred = {"instance_id": task, "model_patch": diff, "model_name_or_path": "replay"}
    result = evaluate.evaluate_one(spec, pred, OUT / "logs" / h, make)
    status = result.get("tests_status") or {}
    rec = {"task": task, "diff": h, "resolved": bool(result.get("resolved")),
           "applied": bool(result.get("patch_successfully_applied", bool(boxes)))}
    for key, name in (("FAIL_TO_PASS", "f2p"), ("PASS_TO_PASS", "p2p")):
        s = status.get(key) or {}
        rec[f"{name}_pass"], rec[f"{name}_fail"] = len(s.get("success", [])), len(s.get("failure", []))
    rec["sandbox_seconds"] = round(sum(b.end - b.start for b in boxes), 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec))
    return rec


def check_steps(n: int, every: int) -> set[int]:
    """Steps (1..n) whose diff is graded: the causal schedule (multiples of every, and the last
    step) and the fraction checkpoints of the descriptive table."""
    ks = {k for k in range(every, n + 1, every)} | {n}
    ks |= {max(1, round(f * n)) for f in FRACTIONS}
    return ks


def grade_jobs(every: int) -> list[tuple[str, str, str, str | None]]:
    runs = load_runs()["runs"]
    jobs, seen = [], set()
    nebius = sorted({(r["task"], r.get("image")) for r in runs if r["source"] == "nebius"})
    if nebius:  # the gold patch too: tasks whose gold patch fails are left out (test_check.py)
        import pandas as pd

        gold = pd.read_parquet(REPO / "data" / "meta" / "swerebench_gold.parquet").set_index("instance_id")["patch"]
        jobs += [(t, "gold", gold[t], image) for t, image in nebius if t in gold.index]
    for run in runs:
        path = replay_path(run)
        if not path.exists():
            continue
        rec = json.loads(path.read_text())
        steps = rec["steps"]
        for k in sorted(check_steps(len(steps), every)):
            h = steps[k - 1]["diff"]
            if h and (run["task"], h) not in seen:
                seen.add((run["task"], h))
                jobs.append((run["task"], h, rec["diffs"][h], run.get("image")))
    return jobs


# --- commands ----------------------------------------------------------------------------------


def cmd_replay(args) -> None:
    runs = [r for r in load_runs()["runs"] if (not args.agents or r["agent"] in args.agents)]
    todo = [r for r in runs if not replay_path(r).exists()][: args.limit or None]
    print(f"{len(runs)} runs, {len(todo)} to replay", flush=True)
    done = [0]

    def go(run):
        try:
            rec = replay_one(run)
        except Exception:  # noqa: BLE001 -- the sandbox did not start; replayed next time
            rec = {"error": traceback.format_exc(), "steps": []}
        done[0] += 1
        ok = "error" not in rec
        match = sum(s["rc"] == s["logged_rc"] for s in rec["steps"] if s["logged_rc"] is not None)
        known = sum(s["logged_rc"] is not None for s in rec["steps"])
        print(f"[{done[0]}/{len(todo)}] {run['agent'][:40]} {run['task']}: {'ok' if ok else 'ERROR'} "
              f"{len(rec['steps'])} steps, rc match {match}/{known}, {rec.get('sandbox_seconds')} s"
              + ("" if ok else "\n" + rec["error"][-500:]), flush=True)

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(go, todo))


def cmd_grade(args) -> None:
    runs = load_runs()["runs"]
    jobs = [j for j in grade_jobs(args.every) if not grade_path(j[0], j[1]).exists()]
    if args.agents:
        keep = {r["task"] for r in runs if r["agent"] in args.agents}
        jobs = [j for j in jobs if j[0] in keep]
    rebench_tasks = sorted({r["task"] for r in runs if r["source"] == "nebius"})
    msa_tasks = sorted({r["task"] for r in runs if r["source"] == "msa"})
    need = {t for t, *_ in jobs}
    if need & set(msa_tasks):
        load_all_specs(sorted(need & set(msa_tasks)), VERIFIED)
    if need & set(rebench_tasks):
        load_all_specs(sorted(need & set(rebench_tasks)), REBENCH)
    jobs = jobs[: args.limit or None]
    print(f"{len(jobs)} diffs to grade", flush=True)
    done = [0]

    def go(job):
        task, h, diff, image = job
        try:
            rec = grade_one(task, h, diff, image)
            msg = (f"resolved={rec['resolved']} f2p {rec['f2p_pass']}/{rec['f2p_pass'] + rec['f2p_fail']} "
                   f"p2p {rec['p2p_pass']}/{rec['p2p_pass'] + rec['p2p_fail']} {rec['sandbox_seconds']} s")
        except Exception:  # noqa: BLE001
            msg = "ERROR\n" + traceback.format_exc()[-600:]
        done[0] += 1
        print(f"[{done[0]}/{len(jobs)}] {task} {h}: {msg}", flush=True)

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(go, jobs))


def cmd_status(args) -> None:
    runs = load_runs()["runs"]
    rep = [json.loads(replay_path(r).read_text()) for r in runs if replay_path(r).exists()]
    grades = [json.loads(p.read_text()) for p in (OUT / "grades").glob("*/*.json")]
    rs = sum(r["sandbox_seconds"] for r in rep)
    gs = sum(g["sandbox_seconds"] for g in grades)
    jobs = grade_jobs(args.every)
    print(f"replayed {len(rep)}/{len(runs)} runs, {rs / 3600:.1f} sandbox-hours (cpu 1), ${dollars(rs, 1):.2f}")
    print(f"graded {len(grades)} diffs ({len(jobs)} needed at --every {args.every}), "
          f"{gs / 3600:.1f} sandbox-hours (cpu 2), ${dollars(gs, 2, 2.0):.2f}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--agents", nargs="+", required=True)
    s.add_argument("--tasks", type=int, default=60)
    s.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("sample-nebius")
    s.add_argument("--tasks", type=int, default=80)
    s.add_argument("--seed", type=int, default=0)
    for name in ("replay", "grade", "status"):
        s = sub.add_parser(name)
        s.add_argument("-w", "--workers", type=int, default=16)
        s.add_argument("--agents", nargs="*", default=None)
        s.add_argument("--limit", type=int, default=0)
        s.add_argument("--every", type=int, default=5, help="check schedule: steps that are multiples of it")
    args = parser.parse_args(argv)
    {"sample": cmd_sample, "sample-nebius": cmd_sample_nebius, "replay": cmd_replay,
     "grade": cmd_grade, "status": cmd_status}[args.cmd](args)


if __name__ == "__main__":
    main()
