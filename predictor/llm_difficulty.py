"""An LLM's guess of how likely an agent is to resolve each SWE-bench Verified task, read from the
task alone, before any agent runs it.

    python -I predictor/llm_difficulty.py rate      # -> data/predictor/new_tasks/llm_ratings.jsonl
    python -I predictor/llm_difficulty.py table     # -> data/predictor/new_tasks/llm_ratings.csv
    python -I predictor/task_features.py build && python -I predictor/task_features.py check
    python -I predictor/new_tasks.py new --priors 0 --task-cols llm --guess-as offset

For each task the model is asked for the chance, from 0 to 100, that a capable autonomous coding
agent resolves it. There are two prompts:

    issue  (l_plain_issue)  the repository and the issue text: what an agent sees
    patch  (l_plain_patch)  also the reference patch and the tests it must make pass: what the
                            people who build a benchmark see (the agent does not)

Each prompt is sampled --samples times (temperature 0.7) and the answers are averaged. `rate`
works with any OpenAI-compatible chat endpoint. By default it is the Qwen3-Coder-30B server of
tool_ab/serving/serve_qwen.py, whose address and key come from tool_ab/.env (HOSTED_VLLM_API_BASE,
HOSTED_VLLM_API_KEY; neither is printed). --env, --base-var, --key-var and --model point it
elsewhere, for example to a vLLM server on a university cluster (predictor/babel_llm.sh); --tag
keeps another model's answers in their own file. It appends answers as they
arrive and skips tasks already rated, so it can be stopped and restarted.

--method geval asks instead in the manner of G-Eval (Liu et al., 2023): a rubric of five criteria
(localization, solution, subtlety, verification, clarity; 1 = easy to 5 = hard) and an overall
score (1 to 9), written evaluation steps, a short analysis, then the scores. Each score is the
expectation over the score tokens' probabilities (the server's top log-probabilities), not the
digit written, which spreads out answers that a plain rating bunches together. Its answers go to
llm_geval.jsonl and its columns are l_g_<prompt>_<criterion>.

`table` averages the answers per task and prompt, and prints how well each column ranks the 37
Verified agents' runs. task_features.py build adds the averages as the `llm` column
group (prefix l_) when llm_ratings.csv exists. Open models may have seen these public issues and
their fixes, so a good score here can be partly memory; on a truly new benchmark it could not be.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import ssl
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import certifi
except ImportError:  # a bare environment, e.g. next to a local vLLM server
    certifi = None

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "data" / "predictor" / "new_tasks"  # as new_tasks.py; kept here so a bare environment can rate
CACHE = "~/.cache/huggingface/hub/datasets--princeton-nlp--SWE-bench_Verified/snapshots/*/data/test-*.parquet"
RATINGS = OUT / "llm_ratings.jsonl"
GEVAL = OUT / "llm_geval.jsonl"
TABLE = ROOT / OUT / "llm_ratings.csv"
PROMPTS = ("issue", "patch")
ANSWER = re.compile(r"PROBABILITY\W*(\d{1,3})", re.IGNORECASE)
MAX_ISSUE, MAX_PATCH, MAX_TESTS = 8000, 6000, 10
SSL = ssl.create_default_context(cafile=certifi.where() if certifi else None)  # some builds lack certificates
SYSTEM = "You are an expert software engineer who assesses the tasks of a coding-agent benchmark."
ASK = ("An autonomous coding agent (a language model working in a shell in the checked-out repository, "
       "without internet access and without the hidden tests) will try to resolve this issue. Its change "
       "is judged by hidden tests.\n\n"
       "How likely is a capable agent to resolve it? Think briefly about what the fix needs: where the "
       "change goes, how much code, and how subtle it is. Then end with one line of the form\n"
       "PROBABILITY: <an integer from 0 to 100>")
CRITERIA = {"localization": "how hard it is to find where in the code the change goes",
            "solution": "how much code the fix needs and how intricate it is",
            "subtlety": "how much domain knowledge or careful reasoning about edge cases it needs",
            "verification": "how hard it is to tell that a fix is right without the hidden tests",
            "clarity": "how vague or ambiguous the expected behavior is"}
SCALE = {**{c: 5 for c in CRITERIA}, "overall": 9}
GEVAL_ASK = ("You will assess how hard this task is for an autonomous coding agent (a language model working in "
             "a shell in the checked-out repository, without internet access and without the hidden tests that "
             "judge its change).\n\nEvaluation criteria, each from 1 (easy) to 5 (hard):\n"
             + "".join(f"- {c.capitalize()}: {d}.\n" for c, d in CRITERIA.items())
             + "Then Overall: how hard the whole task is for a capable agent, from 1 (very easy) to 9 (very hard)."
             "\n\nEvaluation steps:\n1. Identify the expected behavior and where it lives in the code.\n"
             "2. Judge what the fix involves{patch_step}.\n3. Consider what an agent would have to explore, "
             "write and check.\n4. Score each criterion.\n\nWrite your analysis in a few sentences, then end "
             "with exactly these lines, one number each:\n"
             + "".join(f"{c.capitalize()}: <1-{SCALE[c]}>\n" for c in SCALE))
SCORE_AT = re.compile(r"(" + "|".join(c.capitalize() for c in SCALE) + r")\**\s*:\s*\**\s*$")


def load_tasks(source: str) -> pd.DataFrame:
    paths = glob.glob(os.path.expanduser(source))
    if not paths:
        raise SystemExit(f"no SWE-bench Verified table at {source}; pass --source")
    return pd.read_parquet(paths[0])


def prompt(task: pd.Series, kind: str, method: str = "direct") -> str:
    text = f"Repository: {task['repo']}\n\nIssue:\n{task['problem_statement'][:MAX_ISSUE]}\n\n"
    if kind == "patch":
        tests = task["FAIL_TO_PASS"]
        tests = json.loads(tests) if isinstance(tests, str) else list(tests)
        more = " and more" if len(tests) > MAX_TESTS else ""
        text += (f"Reference fix (hidden from the agent):\n```diff\n{task['patch'][:MAX_PATCH]}\n```\n\n"
                 f"Tests that must go from failing to passing: {', '.join(tests[:MAX_TESTS])}{more}\n\n")
    if method == "geval":
        return text + GEVAL_ASK.format(patch_step=": the size of the reference fix and what it changes"
                                       if kind == "patch" else "")
    return text + ASK


def geval_scores(choice: dict) -> dict:
    """Per criterion, the expected score over the score token's top log-probabilities ("<c>_p")
    and the digit written ("<c>"), from one chat completion choice with logprobs."""
    out, text = {}, ""
    for item in (choice.get("logprobs") or {}).get("content") or []:
        token, found = item["token"], SCORE_AT.search(text[-40:])
        if found and re.fullmatch(r"[0-9]", token.strip()):
            name = found.group(1).lower()
            probs = {}
            for alt in item.get("top_logprobs") or []:
                digit = alt["token"].strip()
                if re.fullmatch(r"[0-9]", digit) and 1 <= int(digit) <= SCALE[name]:
                    probs[int(digit)] = probs.get(int(digit), 0.0) + float(np.exp(alt["logprob"]))
            if probs:
                out[f"{name}_p"] = sum(d * q for d, q in probs.items()) / sum(probs.values())
                out[name] = float(token.strip())
        text += token
    return out


def parse(text: str) -> float:
    """The last PROBABILITY line's number, clipped to 0..100; NaN if there is none."""
    found = ANSWER.findall(text or "")
    return float(min(int(found[-1]), 100)) if found else float("nan")


def read_env(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            out[key.strip()] = value.strip().strip("'\"")
    return out


def request(url: str, key: str, payload: dict | None, timeout: float) -> dict:
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json",
                                                          "Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=timeout, context=SSL) as response:
        return json.loads(response.read())


def wait_ready(base: str, key: str, minutes: float) -> None:
    """Wait for the server (a scaled-down Modal app starts on the first request)."""
    start = time.time()
    while time.time() - start < minutes * 60:
        try:
            request(f"{base}/models", key, None, timeout=900)
            print(f"endpoint ready after {time.time() - start:.0f}s", flush=True)
            return
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise SystemExit("the endpoint rejected the key") from None
            print(f"endpoint answered {e.code}; waiting ({time.time() - start:.0f}s)", flush=True)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            print(f"endpoint not up yet ({type(e).__name__}); waiting ({time.time() - start:.0f}s)", flush=True)
        time.sleep(20)
    raise SystemExit("the endpoint did not come up")


def rate(args: argparse.Namespace) -> None:
    env = read_env(args.env)
    base, key = env[args.base_var].rstrip("/"), env[args.key_var]
    if not base.endswith("/v1"):
        base += "/v1"
    tasks = load_tasks(args.source)
    path = GEVAL if args.method == "geval" else RATINGS
    if args.tag:
        path = path.with_name(f"{path.stem}_{args.tag}.jsonl")
    done = set()
    if path.exists():
        done = {(r["task"], r["prompt"]) for r in map(json.loads, path.open())}
    jobs = [(t, kind) for _, t in tasks.iterrows() for kind in PROMPTS if (t["instance_id"], kind) not in done]
    jobs = jobs[: args.limit] if args.limit else jobs
    print(f"{len(tasks)} tasks, {len(done)} answers already saved, {len(jobs)} to ask", flush=True)
    if not jobs:
        return
    wait_ready(base, key, args.wait_minutes)

    def ask(task: pd.Series, kind: str) -> dict:
        payload = {"model": args.model, "temperature": 0.7, "top_p": 0.8, "max_tokens": args.max_tokens,
                   "n": args.samples, "messages": [{"role": "system", "content": SYSTEM},
                                                   {"role": "user", "content": prompt(task, kind, args.method)}]}
        if args.method == "geval":
            payload |= {"logprobs": True, "top_logprobs": 10}
        if args.no_thinking:  # Qwen3's chat template: answer without a thinking block
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        error = ""
        for attempt in range(3):
            try:
                out = request(f"{base}/chat/completions", key, payload, timeout=900)
                texts = [c["message"]["content"] or "" for c in out["choices"]]
                row = {"task": task["instance_id"], "prompt": kind, "answers": texts, "usage": out.get("usage", {})}
                if args.method == "geval":
                    return row | {"scores": [geval_scores(c) for c in out["choices"]]}
                return row | {"probabilities": [parse(t) for t in texts]}
            except (urllib.error.URLError, TimeoutError, ConnectionError, KeyError, json.JSONDecodeError) as e:
                error = type(e).__name__
                time.sleep(15 * (attempt + 1))
        return {"task": task["instance_id"], "prompt": kind, "error": error}

    path.parent.mkdir(parents=True, exist_ok=True)
    failed, start = 0, time.time()
    with ThreadPoolExecutor(args.workers) as pool, path.open("a") as f:
        futures = [pool.submit(ask, t, kind) for t, kind in jobs]
        for i, future in enumerate(as_completed(futures), 1):
            row = future.result()
            if "error" in row:
                failed += 1
            else:
                f.write(json.dumps(row) + "\n")
                f.flush()
            if i % 50 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} asked, {failed} failed, {time.time() - start:.0f}s", flush=True)
    if failed:
        print(f"{failed} requests failed; run rate again to retry them")


def table(data: Path) -> None:
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score

    rows = []
    for r in map(json.loads, RATINGS.open()):
        probs = np.array(r["probabilities"], dtype=float)
        rows.append({"task": r["task"], "prompt": r["prompt"], "p": np.nanmean(probs) if np.isfinite(probs).any()
                     else np.nan, "parsed": np.isfinite(probs).mean()})
    df = pd.DataFrame(rows).drop_duplicates(["task", "prompt"], keep="last")
    out = df.pivot(index="task", columns="prompt", values="p").add_prefix("l_plain_")
    for path in sorted(OUT.glob("llm_geval*.jsonl")):  # llm_geval.jsonl -> l_g_*, llm_geval_<tag>.jsonl -> l_<tag>_*
        prefix = "l_g" if path.stem == "llm_geval" else f"l_{path.stem.removeprefix('llm_geval_')}"
        geval = {}
        for r in map(json.loads, path.open()):
            scores = pd.DataFrame(r["scores"])
            for c in SCALE:
                if f"{c}_p" in scores:
                    geval.setdefault(r["task"], {})[f"{prefix}_{r['prompt']}_{c}"] = scores[f"{c}_p"].mean()
        geval = pd.DataFrame.from_dict(geval, orient="index")
        print(f"{path.name}: {len(geval)} tasks, share of criteria scored: {geval.notna().to_numpy().mean():.0%}")
        out = out.join(geval, how="outer")
    out.to_csv(TABLE)
    parsed = df.groupby("prompt")["parsed"].mean()
    print(f"{len(out)} tasks; answers with a parsable probability: "
          + ", ".join(f"{k} {v:.0%}" for k, v in parsed.items()))
    print(out.describe().round(1).to_string())

    features = pd.read_pickle(data / "features_rich.pkl")
    first = features[features["k"] == 0]
    outcomes = first.pivot_table(index="task_id", columns="agent", values="outcome").dropna()
    outcomes.index = outcomes.index.str.split("@").str[0]
    rate_ = outcomes.mean(axis=1)
    for col in out.columns:
        guess = out[col].reindex(outcomes.index)
        ok = guess.notna()
        aucs = [roc_auc_score(outcomes.loc[ok, a], guess[ok]) for a in outcomes.columns
                if outcomes.loc[ok, a].nunique() == 2]
        print(f"{col}: run AUC (mean over agents) {np.mean(aucs):.3f}, rank correlation with the solve rate "
              f"{spearmanr(guess[ok], rate_[ok]).statistic:.3f} ({ok.sum()} tasks)")
    print(f"wrote {TABLE}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["rate", "table"])
    parser.add_argument("--method", choices=["direct", "geval"], default="direct")
    parser.add_argument("--tag", default="", help="rate: write llm_<method file>_<tag>.jsonl, e.g. for another model")
    parser.add_argument("--no-thinking", action="store_true", help="rate: ask Qwen3 models to answer without thinking")
    parser.add_argument("--source", default=CACHE, help="SWE-bench Verified test split as parquet")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "swebench_verified")
    parser.add_argument("--env", type=Path, default=ROOT / "tool_ab" / ".env")
    parser.add_argument("--base-var", default="HOSTED_VLLM_API_BASE")
    parser.add_argument("--key-var", default="HOSTED_VLLM_API_KEY")
    parser.add_argument("--model", default="qwen3-coder", help="the served model name")
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=500)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0, help="ask only this many (task, prompt) pairs")
    parser.add_argument("--wait-minutes", type=float, default=30)
    args = parser.parse_args()
    if args.command == "rate":
        rate(args)
    else:
        table(args.data)


if __name__ == "__main__":
    main()
