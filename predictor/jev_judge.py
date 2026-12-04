"""Jev's one-pass decisions on our tasks and runs: a calibrated probability, with no text generated.

    python -I predictor/jev_judge.py prepare     # -> data/predictor/jev/{tasks,diffs,progress,found}.jsonl
    sbatch ... predictor/babel_llm.sh jev tasks  # JEV-27B on vLLM, `decide` -> data/predictor/jev/tasks_j27.jsonl
    sbatch ... predictor/babel_llm.sh jev diffs  #   (and progress, found)   -> data/predictor/jev/diffs_j27.jsonl
    python -I predictor/jev_judge.py table       # -> data/predictor/new_tasks/jev_ratings_j27.csv (j_ columns)
    python -I predictor/jev_judge.py gain        # -> results/jev_diffs_j27.csv, results/jev_gain_j27.csv
    python -I predictor/jev_judge.py progress    # -> results/jev_progress_auc_j27.csv, results/jev_progress_j27.csv
                                                 #    (--smooth n, --every n, --charge: other files)
    sbatch ... predictor/babel_llm.sh jev-embed  # `embed` -> data/predictor/jev/embed_j27.npz (transformers)
    python -I predictor/jev_judge.py embed-table # -> data/predictor/new_tasks/jev_embed_j27.csv (je_ columns)

Jev is TypeSafe AI's hosted decision model. autotrust/JEV-27B and JEV-9B are open distillations of
it: a frozen Qwen backbone, a LoRA adapter and a decision head over 24 answer tokens (noul: false and
true; score: 0 to 5; choice: A to P) with a temperature per kind. A decision is one prefill pass
over the template

    [kind] noul
    [state] <the facts>
    [question] <one question>
    [options]
    false
    true
    [decision]:

The server returns the answer tokens' log-probabilities; adding the head's bias and dividing by the
kind's temperature gives a probability for each option, as the model card and its reference server
compute it.

Two uses:
  tasks  a first guess for brand-new tasks, from the task alone (as llm_difficulty.py). The state is
         the repository and issue (`issue`), plus the reference fix and the tests (`patch`):
           noul   "Will an autonomous coding agent ... resolve this issue ...?"  -> P(true)
           score  "How hard is it ... from 0 (trivial) to 5 (extremely hard)?"   -> expected score
  diffs  a reader of the agent's code mid-run: the 751 diffs that probes.py graded with the hidden
         tests. The state is the issue and the agent's diff (`code`), plus the reference fix and the
         tests (`ref`): noul "Does this change resolve the issue, so that the hidden tests pass?"
  progress  a reader of the agent's work so far, at every row of the graded runs (row k comes after
         k turns): its earlier commands one line each, its latest turns in full, and the files it has
         changed. `progress` asks "Is the agent on track to resolve the issue ...?"; `found` also shows
         the reference fix and asks "Has the agent already found the code that the reference fix
         changes?". An agent finds the code by reading, before it edits anything, so this can come before any diff.

`decide` uses only the standard library, so it runs beside the server on a cluster node
(babel_llm.sh jev). It appends answers as they arrive and skips requests already answered.
`table` writes the task answers as j_<tag>_<prompt>_<kind> columns, which task_features.py build
joins (groups jev27 and jev9 of new_tasks.py), and prints how well each ranks the 37 agents' runs.
`gain` compares Jev's verdict on each diff with the hidden tests' grade of the same diff and with
the run's outcome, then adds it to probe_gain.py's starting predictors the way the probe is added
(20 fold seeds). Next to it runs a placebo: random numbers in place of the verdict, with the same
"has the agent changed any code yet" flag. On 100 runs a meaningless feature moves compute by a
few points in a single seed, so a real gain has to beat the placebo across seeds.
Jev was distilled on 53 decision domains, none of them about code, so all of this is zero-shot.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
JEV = ROOT / "data" / "predictor" / "jev"
NEW_TASKS = ROOT / "data" / "predictor" / "new_tasks"
PROBES = ROOT / "data" / "probes"
SOURCE = "~/.cache/huggingface/hub/datasets--princeton-nlp--SWE-bench_Verified/snapshots/*/data/test-*.parquet"
MAX_DIFF = 24000  # characters of an agent's diff; a longer one keeps its first 60% and last 40%
AGENT = ("an autonomous coding agent (a language model working in a shell in the checked-out repository, "
         "without internet access and without the hidden tests)")
QUESTIONS = {
    ("tasks", "noul"): f"Will {AGENT} resolve this issue, so that the hidden tests pass?",
    ("tasks", "score"): f"How hard is it for {AGENT} to resolve this issue, from 0 (trivial) to 5 (extremely hard)?",
    ("diffs", "noul"): "Does this change resolve the issue, so that the hidden tests pass?",
    ("progress", "noul"): "Is the agent on track to resolve the issue, so that the hidden tests will pass?",
    ("found", "noul"): "Has the agent already found the code that the reference fix changes?",
}
OPTIONS = {"noul": ["false", "true"], "score": [str(i) for i in range(6)]}
PROGRESS_ISSUE, PROGRESS_PATCH = 3000, 3000  # characters of the issue and reference fix in a progress state
RECENT, EARLIER = 5, 2500  # the agent's latest turns in full; its earlier commands, one line each, up to this


def clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = int(limit * 0.6)
    return text[:head] + f"\n[... {len(text) - limit} characters cut ...]\n" + text[len(text) - (limit - head):]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {path} ({len(rows)} requests)")


def turns_of(traj: dict) -> list[tuple[str, str, str]]:
    """The agent's turns in a mini-swe-agent trajectory: (its text, its command, the command's output)."""
    msgs, out = traj["messages"], []
    for i, m in enumerate(msgs):
        if m.get("role") != "assistant":
            continue
        calls = m.get("tool_calls") or []
        command = ""
        if calls:
            arguments = calls[0].get("function", {}).get("arguments", "")
            try:
                command = json.loads(arguments).get("command", "")
            except (TypeError, ValueError, AttributeError):
                command = str(arguments)
        reply = msgs[i + 1] if i + 1 < len(msgs) and msgs[i + 1].get("role") == "tool" else {}
        output = reply.get("content") or ""
        out.append((m.get("content") or "", command, output if isinstance(output, str) else json.dumps(output)))
    return out


def changed_files(step_diffs: dict[int, dict], k: int) -> list[str]:
    """Files in the agent's diff as of step k (a step marked unchanged repeats the one before)."""
    import re

    for s in sorted((s for s in step_diffs if s <= k), reverse=True):
        if not step_diffs[s].get("unchanged"):
            return re.findall(r"(?m)^diff --git a/(\S+) b/", step_diffs[s].get("diff") or "")
    return []


def progress_state(turns: list[tuple[str, str, str]], files: list[str]) -> str:
    """The agent's work after len(turns) turns: earlier commands one line each, the latest in full."""
    k, recent, earlier = len(turns), turns[-RECENT:], turns[:-RECENT]
    parts = []
    if earlier:
        lines = [f"{i + 1}. $ {c.strip().splitlines()[0][:120] if c.strip() else '(no command)'}"
                 for i, (_, c, _) in enumerate(earlier)]
        parts.append("Its earlier commands:\n" + "\n".join(lines)[-EARLIER:])
    parts.append("Its latest steps:\n" + "\n\n".join(
        f"Step {j}: {clip(text.strip(), 400)}\n$ {clip(command, 300)}\nOutput: {clip(output, 500)}"
        for j, (text, command, output) in enumerate(recent, start=k - len(recent) + 1)))
    parts.append("Files it has changed so far: " + (", ".join(files[:10]) if files else "none"))
    return f"The agent has taken {k} steps.\n\n" + "\n\n".join(parts)


def prepare(source: str, sets: list[str]) -> None:
    sys.path.insert(0, str(HERE))
    import pandas as pd
    from llm_difficulty import MAX_ISSUE, MAX_PATCH, MAX_TESTS, load_tasks

    tasks = load_tasks(source).set_index("instance_id")

    def issue(t: pd.Series) -> str:
        return f"Repository: {t['repo']}\n\nIssue:\n{t['problem_statement'][:MAX_ISSUE]}"

    def reference(t: pd.Series) -> str:
        tests = t["FAIL_TO_PASS"]
        tests = json.loads(tests) if isinstance(tests, str) else list(tests)
        more = " and more" if len(tests) > MAX_TESTS else ""
        return (f"Reference fix (written by the maintainers; the agent does not see it):\n{t['patch'][:MAX_PATCH]}\n\n"
                f"Tests that must go from failing to passing: {', '.join(tests[:MAX_TESTS])}{more}")

    if "tasks" in sets:
        rows = []
        for task, t in tasks.iterrows():
            for prompt, state in (("issue", issue(t)), ("patch", issue(t) + "\n\n" + reference(t))):
                for kind in ("noul", "score"):
                    rows.append({"id": f"{task}|{prompt}|{kind}", "kind": kind, "state": state,
                                 "question": QUESTIONS[("tasks", kind)]})
        write_jsonl(JEV / "tasks.jsonl", rows)

    if "diffs" in sets:
        index = pd.read_csv(PROBES / "rounds" / "index.csv")  # the diffs probes.py graded, as graded
        patches = {r: json.loads((PROBES / "rounds" / f"round_{r:02d}.json").read_text())
                   for r in index["round"].unique()}
        rows = []
        for _, p in index.iterrows():
            t = tasks.loc[p["task"]]
            change = ("The agent's current change to the repository (git diff):\n"
                      + clip(patches[p["round"]][p["task"]]["model_patch"], MAX_DIFF))
            for variant, state in (("code", f"{issue(t)}\n\n{change}"),
                                   ("ref", f"{issue(t)}\n\n{reference(t)}\n\n{change}")):
                rows.append({"id": f"{p['task']}|{p['round']}|{variant}", "kind": "noul", "state": state,
                             "question": QUESTIONS[("diffs", "noul")]})
        write_jsonl(JEV / "diffs.jsonl", rows)

    if "progress" in sets:  # the agent's work so far, at every row of the graded runs
        graded = set(pd.read_pickle(PROBES / "probe_steps.pkl")["task"])
        progress, found = [], []
        for path in sorted((PROBES / "runs" / "baseline").glob("*/*.traj.json")):
            task = path.parent.name
            if task not in graded:
                continue
            t, traj = tasks.loc[task], json.loads(path.read_text())
            turns = turns_of(traj)
            step_diffs = {int(r["step"]): r for r in traj["info"].get("step_diffs", [])}
            short = f"Repository: {t['repo']}\n\nIssue:\n{t['problem_statement'][:PROGRESS_ISSUE]}"
            fix = ("Reference fix (written by the maintainers; the agent does not see it):\n"
                   + t["patch"][:PROGRESS_PATCH])
            for k in range(1, len(turns)):  # row k of a run comes after k turns; its last row is len - 1
                work = progress_state(turns[:k], changed_files(step_diffs, k))
                progress.append({"id": f"{task}|{k}|progress", "kind": "noul", "state": f"{short}\n\n{work}",
                                 "question": QUESTIONS[("progress", "noul")]})
                found.append({"id": f"{task}|{k}|found", "kind": "noul", "state": f"{short}\n\n{fix}\n\n{work}",
                              "question": QUESTIONS[("found", "noul")]})
        write_jsonl(JEV / "progress.jsonl", progress)
        write_jsonl(JEV / "found.jsonl", found)


class Jev:
    """System 1 decisions from an autotrust/JEV-* checkpoint that vLLM serves with its adapter as
    `jev-decision` (--enable-lora --lora-modules jev-decision=<dir>/adapter_vllm
    --logprobs-mode processed_logprobs): only the option tokens are allowed, and their
    log-probabilities plus the head's bias, over the kind's temperature, are softmaxed."""

    def __init__(self, endpoint: str, jev_dir: Path):
        self.base = endpoint.rstrip("/").removesuffix("/v1") + "/v1"
        self.head = json.loads((jev_dir / "adapter_vllm" / "decision_head.json").read_text())
        self.temp = json.loads((jev_dir / "calibration.json").read_text())["per_kind"]

    def decide(self, kind: str, state: str, question: str) -> tuple[list[float], int | None]:
        options = OPTIONS[kind]
        prompt = (f"[kind] {kind}\n[state] {state}\n[question] {question}\n[options]\n"
                  + "\n".join(options) + "\n[decision]:")
        lo = self.head["slots"]["ranges"][kind][0]
        ids = self.head["verbalizer_ids"][lo:lo + len(options)]
        body = {"model": "jev-decision", "prompt": prompt, "max_tokens": 1, "temperature": 1.0, "top_k": 0,
                "top_p": 1.0, "logprobs": len(options), "allowed_token_ids": ids, "add_special_tokens": False,
                "return_tokens_as_token_ids": True}
        request = urllib.request.Request(f"{self.base}/completions", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=1800) as response:
            r = json.load(response)
        top = {int(k.split(":")[1]): v for k, v in r["choices"][0]["logprobs"]["top_logprobs"][0].items()}
        z = [(top.get(t, -1e9) + self.head["bias"][lo + i]) / self.temp[kind] for i, t in enumerate(ids)]
        e = [math.exp(x - max(z)) for x in z]
        return [x / sum(e) for x in e], r.get("usage", {}).get("prompt_tokens")

    def wait_ready(self, minutes: float) -> None:
        deadline = time.time() + 60 * minutes
        while True:
            try:
                with urllib.request.urlopen(f"{self.base}/models", timeout=10):
                    return
            except (urllib.error.URLError, OSError):
                if time.time() > deadline:
                    raise SystemExit(f"no server at {self.base} after {minutes} minutes") from None
                time.sleep(10)

    def smoke(self) -> None:
        """Guards against a broken setup (no adapter, wrong head) with a decision of the kind Jev was
        trained on; a code decision is printed for information only."""
        q = "Is the customer asking for a refund?"
        yes = self.decide("noul", "Customer: I was charged twice for order 1182, please give me my money back.", q)[0][1]
        no = self.decide("noul", "Customer: Can you tell me when order 1182 will arrive?", q)[0][1]
        issue = "Repository: calc\n\nIssue:\nadd(a, b) in calc.py returns a - b instead of a + b."
        fix = self.decide("noul", issue + "\n\nThe agent's change:\n-    return a - b\n+    return a + b",
                          QUESTIONS[("diffs", "noul")])[0][1]
        nofix = self.decide("noul", issue + "\n\nThe agent's change:\n-# adds two numbers\n+# adds two numbers together",
                            QUESTIONS[("diffs", "noul")])[0][1]
        print(f"smoke P(true): refund {yes:.3f} vs not {no:.3f}; code fix {fix:.3f} vs comment edit {nofix:.3f}",
              flush=True)
        if not (yes > 0.5 and yes - no > 0.3):
            raise SystemExit("smoke failed: the server is not giving Jev's decisions")


def decide(args: argparse.Namespace) -> None:
    jev = Jev(args.endpoint, args.jev_dir)
    jev.wait_ready(args.wait_minutes)
    jev.smoke()
    requests = [json.loads(line) for line in args.requests.open() if line.strip()]
    done = set()
    if args.out.exists():
        done = {r["id"] for r in map(json.loads, args.out.open()) if not r.get("error")}
    todo = [r for r in requests if r["id"] not in done]
    print(f"{len(requests)} requests, {len(done)} answered, {len(todo)} to do", flush=True)
    lock = threading.Lock()

    def one(r: dict) -> bool:
        state, cut, error, start = r["state"], 0, None, time.time()
        probs, tokens = None, None
        for attempt in range(4):  # as built, then cut to 75% up to three times if the server says too long
            try:
                probs, tokens = jev.decide(r["kind"], state, r["question"])
                error = None
                break
            except urllib.error.HTTPError as e:
                error = f"HTTP {e.code}: {e.read()[:300]!r}"
                if e.code != 400 or attempt == 3:
                    break
                state, cut = clip(state, int(len(state) * 0.75)), cut + 1
            except Exception as e:  # noqa: BLE001  (the server gone, a timeout: recorded, retried on a rerun)
                error = f"{type(e).__name__}: {e}"
                break
        row = {"id": r["id"], "kind": r["kind"], "probs": probs, "prompt_tokens": tokens, "cut": cut,
               "seconds": round(time.time() - start, 2), "error": error}
        with lock, args.out.open("a") as f:
            f.write(json.dumps(row) + "\n")
        return error is None

    with ThreadPoolExecutor(args.workers) as pool:
        ok = sum(pool.map(one, todo))
    print(f"{ok} of {len(todo)} answered", flush=True)
    if ok < len(todo):
        sys.exit(1)


def answers(path: Path) -> dict[str, dict]:
    return {r["id"]: r for r in map(json.loads, path.open()) if not r.get("error")}


def embed(args: argparse.Namespace) -> None:
    """What Jev's decision head reads, for training a head of our own: the last token's state after
    the final norm, with the decision adapter merged into the backbone (the model card's transformers
    recipe; the LoRA is merged by hand, W += alpha/r * B A, so peft is not needed), and the state at
    three quarters of the depth. Only the `noul` requests. The head's own P(true) is recomputed from
    the final state and, given --check, compared with the vLLM answers, to show the merge is right."""
    import numpy as np
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    d = args.jev_dir
    tok = AutoTokenizer.from_pretrained(d)
    try:
        model = AutoModelForCausalLM.from_pretrained(d, dtype=torch.bfloat16, device_map="cuda")
    except (ImportError, ValueError):  # without accelerate: load on the CPU, then move
        model = AutoModelForCausalLM.from_pretrained(d, dtype=torch.bfloat16).cuda()
    model.eval()
    lora = json.loads((d / "adapter" / "adapter_config.json").read_text())
    scale = lora["lora_alpha"] / lora["r"]
    params = dict(model.named_parameters())
    with safe_open(str(d / "adapter" / "adapter_model.safetensors"), "pt") as f, torch.no_grad():
        pairs = [k for k in f.keys() if k.endswith("lora_A.weight")]  # noqa: SIM118  (safe_open is not a dict)
        for key in pairs:
            weight = params[key.removeprefix("base_model.model.").replace(".lora_A.weight", ".weight")]
            a = f.get_tensor(key).to("cuda", torch.float32)
            b = f.get_tensor(key.replace("lora_A", "lora_B")).to("cuda", torch.float32)
            weight += (scale * (b @ a)).to(weight.dtype)
    print(f"merged {len(pairs)} LoRA pairs (scale {scale})", flush=True)
    head = load_file(str(d / "head.safetensors"))
    W, bias = head["proj.weight"].to("cuda", torch.float32), head["proj.bias"].to("cuda", torch.float32)
    temp = json.loads((d / "calibration.json").read_text())["per_kind"]["noul"]
    lo = json.loads((d / "judge_config.json").read_text())["slots"]["ranges"]["noul"][0]
    depth = round(0.75 * model.config.num_hidden_layers)
    vllm = {k: r["probs"][1] for k, r in answers(args.check).items()} if args.check else {}

    requests = [r for r in map(json.loads, args.requests.open()) if r["kind"] == "noul"]
    ids, final, middle, p_true = [], [], [], []
    start = time.time()
    for i, r in enumerate(requests):
        text = (f"[kind] noul\n[state] {r['state']}\n[question] {r['question']}\n[options]\n"
                + "\n".join(OPTIONS["noul"]) + "\n[decision]:")
        enc = tok(text, return_tensors="pt", add_special_tokens=False).to("cuda")
        with torch.no_grad():
            out = model.model(**enc, output_hidden_states=True, use_cache=False)
        h = out.last_hidden_state[0, -1].float()
        final.append(h.cpu().numpy())
        middle.append(out.hidden_states[depth][0, -1].float().cpu().numpy())
        p_true.append(torch.softmax((W @ h + bias)[lo:lo + 2] / temp, 0)[1].item())
        ids.append(r["id"])
        if i in (19, 99) or (i + 1) % 250 == 0:
            both = [(p, vllm[k]) for k, p in zip(ids, p_true) if k in vllm]
            agree = (f", correlation with the vLLM answers {np.corrcoef(np.array(both).T)[0, 1]:.4f} "
                     f"over {len(both)}") if len(both) > 2 else ""
            print(f"{i + 1} of {len(requests)}, {time.time() - start:.0f}s{agree}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, ids=np.array(ids), p_true=np.array(p_true), final=np.stack(final),
             **{f"layer_{depth}": np.stack(middle)})
    print(f"wrote {args.out}: final and layer {depth} states of {len(ids)} requests")


def table(tag: str, data: Path) -> None:
    import numpy as np
    import pandas as pd
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score

    rows = []
    for key, r in answers(JEV / f"tasks_{tag}.jsonl").items():
        task, prompt, kind = key.split("|")
        p = r["probs"]
        rows.append({"task": task, "column": f"j_{tag}_{prompt}_{kind}",
                     "value": p[1] if kind == "noul" else sum(i * x for i, x in enumerate(p))})
    out = pd.DataFrame(rows).pivot(index="task", columns="column", values="value")
    path = NEW_TASKS / f"jev_ratings_{tag}.csv"
    out.to_csv(path)
    print(out.describe().round(3).to_string())

    features = pd.read_pickle(data / "features_rich.pkl")
    first = features[features["k"] == 0]
    outcomes = first.pivot_table(index="task_id", columns="agent", values="outcome").dropna()
    outcomes.index = outcomes.index.str.split("@").str[0]
    rate = outcomes.mean(axis=1)
    for col in out.columns:  # a score is a difficulty: its AUC is of the negated score
        guess = out[col].reindex(outcomes.index) * (-1 if col.endswith("_score") else 1)
        ok = guess.notna()
        aucs = [roc_auc_score(outcomes.loc[ok, a], guess[ok]) for a in outcomes.columns
                if outcomes.loc[ok, a].nunique() == 2]
        print(f"{col}: run AUC (mean over agents) {np.mean(aucs):.3f}, rank correlation with the solve rate "
              f"{spearmanr(guess[ok], rate[ok]).statistic:.3f} ({ok.sum()} tasks)")
    print(f"wrote {path}")


def embed_table(tag: str, components: int) -> None:
    """embed's states as task columns je_<prompt>_<layer>_<i>: standardized, then principal components
    per prompt and layer, as llm_embed.py does. A head trained on agents' outcomes is then the ridge
    that task_features.py check and new_tasks.py fit on them, on held-out repositories."""
    import numpy as np
    import pandas as pd
    from sklearn.decomposition import PCA

    z = np.load(JEV / f"embed_{tag}.npz")
    keys = [str(k).split("|") for k in z["ids"]]
    said = answers(JEV / f"tasks_{tag}.jsonl") if (JEV / f"tasks_{tag}.jsonl").exists() else {}
    both = [(p, said[k]["probs"][1]) for k, p in zip(z["ids"], z["p_true"]) if str(k) in said]
    if both:
        print(f"the head's P(true) from the states against the vLLM answers: correlation "
              f"{np.corrcoef(np.array(both).T)[0, 1]:.4f} over {len(both)} requests")
    layers = {name: name.removeprefix("layer_") for name in z.files if name.startswith("layer_")}
    layers["final"] = "final"
    parts = []
    for name, layer in layers.items():
        for prompt in ("issue", "patch"):
            rows = [i for i, (_, p, _) in enumerate(keys) if p == prompt]
            X = z[name][rows]
            X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-6)
            pca = PCA(n_components=components, random_state=0).fit(X)
            parts.append(pd.DataFrame(pca.transform(X), index=[keys[i][0] for i in rows])
                         .add_prefix(f"je_{prompt}_{layer}_"))
            print(f"{prompt}, {layer}: {components} components keep {pca.explained_variance_ratio_.sum():.0%} "
                  "of the variance")
    out = pd.concat(parts, axis=1).rename_axis("task")
    path = NEW_TASKS / f"jev_embed_{tag}.csv"
    out.to_csv(path)
    print(f"wrote {path} ({out.shape[1]} columns)")


def gain(tag: str, seeds: int, replicates: int, runtime: Path, data: Path) -> None:
    import numpy as np
    import pandas as pd
    from sklearn.metrics import roc_auc_score

    said = answers(JEV / f"diffs_{tag}.jsonl")
    index = pd.read_csv(PROBES / "rounds" / "index.csv")
    for variant in ("code", "ref"):
        index[variant] = [said.get(f"{t}|{r}|{variant}", {}).get("probs", [np.nan, np.nan])[1]
                          for t, r in zip(index["task"], index["round"])]
    index["placebo"] = np.random.default_rng(0).uniform(0.02, 0.98, len(index))  # what a meaningless verdict does
    steps = pd.read_pickle(PROBES / "probe_steps.pkl")
    graded = steps.dropna(subset=["probe"]).drop_duplicates(["task", "probe_step"])
    graded = graded.assign(step=graded["probe_step"].astype(int))[["task", "step", "probe", "outcome"]]
    diffs = index.merge(graded, on=["task", "step"], how="inner")

    # 1. can Jev grade a diff? against the hidden tests' grade of the same diff and the run's outcome
    rows = []
    for variant in ("code", "ref"):
        ok = diffs[variant].notna()
        d = diffs[ok]
        last = d.sort_values("step").groupby("task").tail(1)
        failing = d[d["probe"] == 0]
        rows.append({"Jev reads": {"code": "the issue and the diff", "ref": "+ the reference fix and tests"}[variant],
                     "diffs": len(d), "AUC for the tests' grade": roc_auc_score(d["probe"], d[variant]),
                     "AUC for the run's outcome": roc_auc_score(d["outcome"], d[variant]),
                     "AUC for the outcome, diffs whose tests fail": roc_auc_score(failing["outcome"], failing[variant])
                     if failing["outcome"].nunique() == 2 else np.nan,
                     "AUC for the outcome, each run's last diff": roc_auc_score(last["outcome"], last[variant]),
                     "mean P(true), passing diffs": d.loc[d["probe"] == 1, variant].mean(),
                     "mean P(true), failing diffs": d.loc[d["probe"] == 0, variant].mean()})
    agreement = pd.DataFrame(rows)
    print(f"{len(diffs)} graded diffs of {diffs['task'].nunique()} runs; the tests pass on "
          f"{diffs['probe'].mean():.0%}; the tests' grade has AUC "
          f"{roc_auc_score(diffs['outcome'], diffs['probe']):.3f} for the run's outcome")
    print(agreement.round(3).to_string(index=False))
    agreement.to_csv(HERE / "results" / f"jev_diffs_{tag}.csv", index=False)

    # 2. the compute it saves: Jev's verdict on the diff in force at each step, as the probe is used
    x, known, new = run_rows(runtime, data)
    verdicts = index.rename(columns={"task": "task_id", "step": "probe_step"})[
        ["task_id", "probe_step", "code", "ref", "placebo"]]
    verdicts["probe_step"] = verdicts["probe_step"].astype(float)  # NaN before a run's first graded diff
    rows_before = len(x)
    x = x.merge(verdicts, on=["task_id", "probe_step"], how="left")
    if len(x) != rows_before:
        raise SystemExit("more than one diff per run and step in rounds/index.csv")
    variants = {"recalibrated": [], "+ probe": ["probe"], "+ Jev (code)": ["code"], "+ Jev (code + reference)": ["ref"],
                "+ probe + Jev (code)": ["probe", "code"], "+ placebo (random numbers)": ["placebo"]}
    compute(x, known, new, variants, seeds, replicates, f"jev_gain_{tag}")


def run_rows(runtime: Path, data: Path) -> tuple:
    """probe_gain.py's rows of the Qwen runs (row k comes after k turns), with the probe in force at
    each row, and its two starting predictors: known tasks and new tasks."""
    sys.path.insert(0, str(HERE))
    import pandas as pd
    import probe_gain as pg
    from runtime import Runtime

    from shortstop import load_trajectories

    rt = Runtime.load(runtime)
    x = pg.feature_rows(rt, load_trajectories(PROBES / "qwen-baseline.jsonl"))
    steps = pd.read_pickle(PROBES / "probe_steps.pkl").rename(columns={"task": "task_id"})
    x = x.merge(steps[["task_id", "k", "probe", "probe_step"]], on=["task_id", "k"], how="left")
    return x, pg.known_task_predictions(rt, x), pg.new_task_predictions(x, data, 0)


def compute(x, known, new, variants: dict[str, list[str]], seeds: int, replicates: int, name: str,
            costs: dict | None = None) -> None:
    """Each variant's columns added to both starting predictors through probe_gain.py's cross-fitted
    regression; the tracking policy's compute as means over fold seeds -> results/<name>.csv.
    "probe" is the hidden tests' grade; any other column is a probability, entered as its logit
    with a flag for rows that have one. costs[variant], if given, is added to each row's next_cost
    (what asking the reader costs), and compute and tokens spent stay relative to full runs without it."""
    sys.path.insert(0, str(HERE))
    import numpy as np
    import pandas as pd
    import probe_gain as pg

    def logit(p: np.ndarray) -> np.ndarray:
        p = np.clip(p, 1e-4, 1 - 1e-4)
        return np.log(p / (1 - p))

    def features(base: np.ndarray, extra: list[str]) -> np.ndarray:
        cols = [logit(base)]
        for col in extra:
            if col == "probe":
                cols += [(x["probe"] == 1).to_numpy(), (x["probe"] == 0).to_numpy()]
            else:  # 0, with the flag off, on rows without a verdict
                has = x[col].notna().to_numpy()
                cols += [np.where(has, logit(x[col].fillna(0.5).to_numpy()), 0.0), has]
        return np.column_stack(cols).astype(float)

    rows = x[["agent", "task_id", "k", "next_cost", "outcome"]]
    costs = costs or {}
    per_seed = []
    for seed in range(seeds):
        for start, base in (("known tasks", known), ("new tasks", new)):
            for label, extra in variants.items():
                f = pg.cross_fit(x, features(base, extra), seed)
                charged = rows.assign(next_cost=rows["next_cost"].to_numpy() + costs[label]) if label in costs else rows
                result = pg.score(charged, f, replicates, seed)
                scale = charged["next_cost"].sum() / rows["next_cost"].sum()  # full runs pay no reader
                result["compute"] *= scale
                result["tokens spent"] *= scale
                per_seed.append({"variant": f"{start}, {label}", "seed": seed, **result})
        print(f"seed {seed} done", flush=True)
    per = pd.DataFrame(per_seed)
    per.to_csv(HERE / "results" / f"{name}_seeds.csv", index=False)
    summary = per.drop(columns="seed").groupby("variant", sort=False).mean()
    summary.insert(1, "compute sd over seeds", per.groupby("variant", sort=False)["compute"].std())
    wide = per.pivot(index="seed", columns="variant", values="compute")
    for start in ("known tasks", "new tasks"):
        for label in list(variants)[1:]:
            summary.loc[f"{start}, {label}", "seeds better than recalibrated"] = int(
                (wide[f"{start}, {label}"] < wide[f"{start}, recalibrated"]).sum())
    print(f"means over {seeds} fold seeds:")
    print(summary.round(3).to_string())
    summary.to_csv(HERE / "results" / f"{name}.csv")
    print(f"wrote {HERE / 'results' / f'{name}.csv'}")


def progress_gain(tag: str, seeds: int, replicates: int, runtime: Path, data: Path, smooth: int = 0,
                  every: int = 1, charge: bool = False) -> None:
    """Jev on the agent's work so far, at every row: how well it foretells the run's result at a
    share of the run, and the compute it saves when added like the probe. With smooth = n each
    verdict is replaced by the mean of the run's last n verdicts (only past rows, so a live run can
    do the same): the "on track?" verdict moves by about 0.11 from one step to the next, and the
    fair estimator pays variance for movement that carries no information. With every = n Jev is
    asked only after every n-th turn and its last answer carries forward. With charge, the prompt
    tokens of each question asked are added to the cost of reaching that row."""
    import numpy as np
    import pandas as pd
    from sklearn.metrics import roc_auc_score

    x, known, new = run_rows(runtime, data)
    said = {**answers(JEV / f"progress_{tag}.jsonl"), **answers(JEV / f"found_{tag}.jsonl")}
    verdicts = pd.DataFrame([{"task_id": key.split("|")[0], "k": int(key.split("|")[1]),
                              "question": key.split("|")[2], "p": r["probs"][1],
                              "tokens": r.get("prompt_tokens") or 0} for key, r in said.items()])
    verdicts = verdicts.pivot_table(index=["task_id", "k"], columns="question", values=["p", "tokens"])
    verdicts.columns = [q if v == "p" else f"{q}_tokens" for v, q in verdicts.columns]
    rows_before = len(x)
    x = x.merge(verdicts.reset_index(), on=["task_id", "k"], how="left")
    if len(x) != rows_before:
        raise SystemExit("more than one verdict per run and row")
    x["placebo"] = np.where(x["k"] >= 1, np.random.default_rng(0).uniform(0.02, 0.98, len(x)), np.nan)
    labels = {"progress": "on track?", "found": "found the reference's code?"}
    name = ("jev_progress" + (f"_smooth{smooth}" if smooth else "") + (f"_every{every}" if every > 1 else "")
            + ("_charged" if charge else "") + f"_{tag}")
    for col in labels:  # rows are in step order within each run (probe_gain.feature_rows)
        if every > 1:  # asked after every n-th turn only; the last answer holds until the next
            asked = x["k"] % every == 0
            x[col] = x[col].where(asked).groupby(x["task_id"]).ffill()
            x[f"{col}_tokens"] = x[f"{col}_tokens"].where(asked, 0)
        if smooth:
            x[col] = x.groupby("task_id")[col].transform(lambda s: s.rolling(smooth, min_periods=1).mean())

    x["T"] = x.groupby("task_id")["k"].transform("max") + 1
    rows = []
    for frac in (0.1, 0.25, 0.5, 0.75, 0.9):
        pick = x[x["k"] == np.floor(frac * x["T"]).astype(int)]
        row = {"share of the run": frac, "runs": len(pick)}
        for col, label in labels.items():
            ok = pick[col].notna()
            row[f"AUC, Jev: {label}"] = (roc_auc_score(pick.loc[ok, "outcome"], pick.loc[ok, col])
                                         if pick.loc[ok, "outcome"].nunique() == 2 else np.nan)
        row["AUC, known-task predictor"] = roc_auc_score(pick["outcome"], known[pick.index])
        row["AUC, new-task predictor"] = roc_auc_score(pick["outcome"], new[pick.index])
        rows.append(row)
    foretell = pd.DataFrame(rows)
    print(f"{x['task_id'].nunique()} runs, {x[list(labels)].notna().all(axis=1).sum()} rows with both verdicts")
    print(foretell.round(3).to_string(index=False))
    foretell.to_csv(HERE / "results" / f"{name.replace('jev_progress', 'jev_progress_auc', 1)}.csv", index=False)

    variants = {"recalibrated": [], "+ on track?": ["progress"], "+ found the reference's code?": ["found"],
                "+ both": ["progress", "found"], "+ placebo (random numbers)": ["placebo"]}
    costs = {}
    if charge:  # a question asked at row k is paid on the way there: with the step from row k - 1
        for label, cols in variants.items():
            asked = [c for c in cols if c in labels]
            if asked:
                paid = x[[f"{c}_tokens" for c in asked]].fillna(0).sum(axis=1)
                costs[label] = paid.groupby(x["task_id"]).shift(-1).fillna(0).to_numpy()
        for label, extra in costs.items():
            print(f"{label}: Jev's prompts are {extra.sum() / x['next_cost'].sum():.1%} of the agent's tokens")
    compute(x, known, new, variants, seeds, replicates, name, costs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare", help="build the request sets")
    p.add_argument("--source", default=SOURCE, help="SWE-bench Verified's test split (parquet)")
    p.add_argument("--sets", nargs="+", default=["tasks", "diffs", "progress"], choices=["tasks", "diffs", "progress"],
                   help="progress writes progress.jsonl and found.jsonl")
    p = sub.add_parser("decide", help="ask a running JEV server (standard library only)")
    p.add_argument("--requests", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--endpoint", required=True, help="the vLLM server, e.g. http://127.0.0.1:8100/v1")
    p.add_argument("--jev-dir", type=Path, required=True, help="the checkpoint: adapter_vllm/ and calibration.json")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--wait-minutes", type=float, default=40)
    p = sub.add_parser("embed", help="the states Jev's head reads, with the adapter merged (torch, transformers)")
    p.add_argument("--requests", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--jev-dir", type=Path, required=True, help="the checkpoint: adapter/, head.safetensors")
    p.add_argument("--check", type=Path, help="vLLM answers to the same requests, to check the merge")
    p = sub.add_parser("embed-table", help="embed's states -> je_ columns (principal components)")
    p.add_argument("--tag", default="j27")
    p.add_argument("--components", type=int, default=32)
    p = sub.add_parser("table", help="task answers -> j_ columns, and how well they rank runs")
    p.add_argument("--tag", default="j27")
    p.add_argument("--data", type=Path, default=ROOT / "data" / "swebench_verified")
    for command, text in (("gain", "Jev on the diffs: agreement with the tests, and compute"),
                          ("progress", "Jev on the agent's work so far: how early it foretells the result, and compute")):
        p = sub.add_parser(command, help=text)
        p.add_argument("--tag", default="j27")
        p.add_argument("--seeds", type=int, default=20)
        p.add_argument("--replicates", type=int, default=500)
        p.add_argument("--runtime", type=Path, default=ROOT / "data" / "predictor" / "runtime" / "all")
        p.add_argument("--data", type=Path, default=ROOT / "data" / "swebench_verified")
    p.add_argument("--smooth", type=int, default=0, help="progress: average each verdict over the run's last n")
    p.add_argument("--every", type=int, default=1, help="progress: ask Jev after every n-th turn only")
    p.add_argument("--charge", action="store_true", help="progress: count Jev's prompt tokens as cost")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.source, args.sets)
    elif args.command == "decide":
        decide(args)
    elif args.command == "embed":
        embed(args)
    elif args.command == "embed-table":
        embed_table(args.tag, args.components)
    elif args.command == "table":
        table(args.tag, args.data)
    elif args.command == "gain":
        gain(args.tag, args.seeds, args.replicates, args.runtime, args.data)
    else:
        progress_gain(args.tag, args.seeds, args.replicates, args.runtime, args.data, args.smooth,
                      args.every, args.charge)


if __name__ == "__main__":
    main()
