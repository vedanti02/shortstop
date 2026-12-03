"""Embeddings of SWE-bench Verified tasks from an open model, for a guess of each task's difficulty.

    python predictor/llm_embed.py embed --model <dir> --tag q14 --layers 0.5 0.75 1.0   # on a GPU
    python -I predictor/llm_embed.py table --tag q14        # -> data/predictor/new_tasks/llm_embed_q14.csv
    python -I predictor/task_features.py build && python -I predictor/task_features.py check
    python -I predictor/new_tasks.py new --priors 0 --task-cols emb --guess-as offset

After Ge et al. (2026, arXiv 2604.00594), the model reads the task as the people who build a
benchmark see it (--kind patch: the issue, the reference patch and the tests to flip; --kind issue:
the issue alone) and then a question about its difficulty. The task's embedding is the last token's
hidden state at a few depths (--layers, as fractions of the model's layers). --instruct wraps the
text in the instruction format of Qwen3-Embedding models, whose last layer is the embedding.

`table` reduces each depth to --components principal components (fitted on all tasks without any
outcome, so no run's result enters it) as columns e_<tag>_<layer>_<i>. task_features.py build adds
them as the `emb` group, and new_tasks.py's ridge maps them to a guess of the task's solve rate,
fitted on training tasks only. `embed` needs torch and transformers only; predictor/babel_llm.sh
runs it on a Slurm node with a shared Hugging Face cache, offline.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "data" / "predictor" / "new_tasks"
CACHE = "~/.cache/huggingface/hub/datasets--princeton-nlp--SWE-bench_Verified/snapshots/*/data/test-*.parquet"
MAX_ISSUE, MAX_PATCH, MAX_TESTS = 8000, 6000, 10
QUESTION = "\n\nQuestion: how hard is this task for an autonomous coding agent to resolve? Answer:"
INSTRUCT = "Instruct: Judge how hard this software issue is for an autonomous coding agent to resolve.\nQuery: "


def task_text(task: pd.Series, kind: str) -> str:
    text = f"Repository: {task['repo']}\n\nIssue:\n{task['problem_statement'][:MAX_ISSUE]}"
    if kind == "patch":
        tests = task["FAIL_TO_PASS"]
        tests = json.loads(tests) if isinstance(tests, str) else list(tests)
        text += (f"\n\nReference fix:\n```diff\n{task['patch'][:MAX_PATCH]}\n```\n\n"
                 f"Tests that must go from failing to passing: {', '.join(tests[:MAX_TESTS])}")
    return text


def embed(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModel, AutoTokenizer

    paths = glob.glob(os.path.expanduser(args.tasks))
    if not paths:
        raise SystemExit(f"no SWE-bench Verified table at {args.tasks}")
    tasks = pd.read_parquet(paths[0])
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="auto").eval()
    n = model.config.num_hidden_layers
    layers = sorted({min(n, max(1, round(f * n))) for f in args.layers})
    out = np.zeros((len(tasks), len(layers), model.config.hidden_size), dtype=np.float32)
    start = time.time()
    for i, (_, task) in enumerate(tasks.iterrows()):
        text = task_text(task, args.kind)
        text = INSTRUCT + text if args.instruct else text + QUESTION
        ids = tok(text, return_tensors="pt", truncation=True, max_length=args.max_tokens).to(model.device)
        with torch.no_grad():
            hidden = model(**ids, output_hidden_states=True).hidden_states
        for j, layer in enumerate(layers):
            out[i, j] = hidden[layer][0, -1].float().cpu().numpy()
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(tasks)} tasks, {time.time() - start:.0f}s", flush=True)
    path = Path(args.out or OUT / f"llm_embed_{args.tag}.npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, tasks=tasks["instance_id"].to_numpy(), layers=np.array(layers), emb=out,
                        kind=args.kind, model=Path(args.model).name)
    print(f"wrote {path}: {out.shape[0]} tasks x {len(layers)} layers x {out.shape[2]}")


def table(args: argparse.Namespace) -> None:
    from sklearn.decomposition import PCA

    data = np.load(OUT / f"llm_embed_{args.tag}.npz", allow_pickle=True)
    columns = {}
    for j, layer in enumerate(data["layers"]):
        X = data["emb"][:, j]
        X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-6)
        pca = PCA(n_components=args.components, random_state=0).fit(X)
        Z = pca.transform(X)
        for c in range(args.components):
            columns[f"e_{args.tag}_{layer}_{c}"] = Z[:, c]
        print(f"layer {layer}: {args.components} components keep {pca.explained_variance_ratio_.sum():.0%} of the variance")
    df = pd.DataFrame(columns, index=pd.Index(data["tasks"], name="task"))
    path = OUT / f"llm_embed_{args.tag}.csv"
    df.to_csv(path)
    print(f"wrote {path} ({df.shape[1]} columns)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["embed", "table"])
    parser.add_argument("--model", help="embed: a local model directory (or Hugging Face name)")
    parser.add_argument("--tag", required=True, help="names the output files and columns, e.g. q14")
    parser.add_argument("--tasks", default=CACHE, help="SWE-bench Verified test split as parquet")
    parser.add_argument("--kind", choices=["patch", "issue"], default="patch")
    parser.add_argument("--layers", type=float, nargs="+", default=[1.0], help="fractions of the model's depth")
    parser.add_argument("--instruct", action="store_true", help="Qwen3-Embedding instruction format")
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--components", type=int, default=32)
    args = parser.parse_args()
    if args.command == "embed":
        embed(args)
    else:
        table(args)


if __name__ == "__main__":
    main()
