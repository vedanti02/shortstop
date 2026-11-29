"""Download the predictor's models from Hugging Face and build the gold patch tables they need.

    python predictor/fetch_models.py                       # both models
    python predictor/fetch_models.py --models openhands    # only the OpenHands-trained ones

The models are public on Hugging Face (REPO_ID below):

    runtime/all         trained on 37 mini-swe-agent submissions on SWE-bench Verified
    runtime/openhands   trained on Nebius's OpenHands runs ("An OpenHands-trained predictor" in
                        predictor/README.md); use them with the plug-in's predictor_tokens="estimated"

They go to data/predictor/runtime/<name>/, where runtime.py, plugin_adapter.py and the OpenHands
runner look for them. The gold patch tables are not re-hosted: each model's meta.json lists the
tables it reads, and the missing ones are built here from their public sources (SWE-bench
Verified, 1.3 MB, for both models; SWE-rebench, 148 MB, for the OpenHands-trained ones). Each
model is then loaded once as a check.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
REPO_ID = "kjejfksjl/shortstop-predictor"
MODELS = ["all", "openhands"]
VERIFIED = "data/meta/swebench_verified.parquet"
REBENCH = "data/meta/swerebench_gold.parquet"
COLUMNS = ["instance_id", "repo", "patch", "test_patch", "FAIL_TO_PASS", "PASS_TO_PASS", "created_at"]


def download(names: list[str], repo_id: str = REPO_ID, revision: str | None = None,
             root: Path = REPO / "data" / "predictor") -> list[Path]:
    """The model folders runtime/<name> of the Hugging Face repo, into <root>/runtime/<name>."""
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id, repo_type="model", revision=revision, local_dir=root,
                      allow_patterns=[f"runtime/{n}/*" for n in names])
    folders = [root / "runtime" / n for n in names]
    missing = [str(f) for f in folders if not (f / "meta.json").exists()]
    if missing:
        raise SystemExit(f"{repo_id} has no model folder for: {', '.join(missing)}")
    return folders


def build_verified(out: Path) -> None:
    """SWE-bench Verified's gold patches and tests (step 1 of "Run it" in predictor/README.md)."""
    import pandas as pd
    from huggingface_hub import HfFileSystem

    src = "datasets/princeton-nlp/SWE-bench_Verified/data/test-00000-of-00001.parquet"
    pd.read_parquet(HfFileSystem().open(src), columns=COLUMNS).to_parquet(out)


def build_rebench(out: Path) -> None:
    """SWE-rebench's gold patches and tests, as convert_openhands.py builds them."""
    from huggingface_hub import HfFileSystem

    sys.path.insert(0, str(HERE))
    from convert_openhands import fetch_gold

    fetch_gold(HfFileSystem(), out)


BUILDERS = {VERIFIED: build_verified, REBENCH: build_rebench}


def ensure_gold(folder: Path, repo: Path = REPO, builders: dict | None = None) -> list[str]:
    """Build the gold tables the model folder's meta.json lists that are not there yet; returns them."""
    builders = BUILDERS if builders is None else builders
    tables = json.loads((folder / "meta.json").read_text()).get("gold_meta", [VERIFIED])
    built = []
    for table in tables:
        path = repo / table
        if path.exists():
            continue
        if table not in builders:
            raise SystemExit(f"{folder} needs {table}, and there is no recipe to build it")
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"building {table} from its public source", flush=True)
        builders[table](path)
        built.append(table)
    return built


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--repo-id", default=REPO_ID)
    parser.add_argument("--revision", help="a commit or tag of the Hugging Face repo (default: latest)")
    parser.add_argument("--no-gold", action="store_true", help="download the models only")
    args = parser.parse_args(argv)

    for folder in download(args.models, args.repo_id, args.revision):
        if args.no_gold:
            print(f"downloaded {folder}")
            continue
        built = ensure_gold(folder)
        sys.path.insert(0, str(HERE))
        from runtime import Runtime

        rt = Runtime.load(folder)  # fails if a gold table is still missing
        print(f"ready: {folder.relative_to(REPO)} (kappa {rt.meta['kappa']:.3f}, "
              f"{len(rt.gold)} tasks with a gold patch{'; built ' + ', '.join(built) if built else ''})")


if __name__ == "__main__":
    main()
