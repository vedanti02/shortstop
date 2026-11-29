"""Serve Qwen3-Coder with vLLM on Modal behind an OpenAI-compatible, key-protected endpoint.

One-time setup (the key is any long random string you choose; keep it out of git):

    modal secret create shortstop-vllm-key VLLM_API_KEY=<random-key>

Then:

    modal deploy tool_ab/serving/serve_qwen.py     # prints the endpoint URL
    modal app stop shortstop-qwen                  # stop it when the runs are done

For OpenHands runs (openhands_plugin/swebench/), a 128K context on an H100 with cascade attention
off. With it on, vLLM 0.11.0 died under 20 concurrent runs (see DISABLE_CASCADE below); with it
off, 12 workers ran cleanly:

    SHORTSTOP_GPU=H100 SHORTSTOP_MAX_MODEL_LEN=131072 SHORTSTOP_DISABLE_CASCADE=1 \\
        modal deploy tool_ab/serving/serve_qwen.py

Put the URL (with /v1 appended) and the key in tool_ab/.env (see .env.example).

Spending guards: at most one GPU container, and it shuts down after 10 idle minutes. The
first start downloads about 31 GB of weights into a Modal volume; later starts reuse them.
"""

from __future__ import annotations

import os
import subprocess

import modal

MODEL = "Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8"
SERVED_NAME = "qwen3-coder"  # base.yaml uses hosted_vllm/qwen3-coder
GPU = os.environ.get("SHORTSTOP_GPU", "L40S")  # 48 GB fits the FP8 weights plus a KV cache
# The context window. 64K suits the mini-swe-agent runs. OpenHands runs need 128K (in Nebius's
# OpenHands runs a quarter go past 64K and none past 128K; predictor/README.md), and a 128K
# context does not fit next to the weights on an L40S: use SHORTSTOP_GPU=H100 with it.
MAX_MODEL_LEN = int(os.environ.get("SHORTSTOP_MAX_MODEL_LEN", "65536"))
# 1: vLLM's --disable-cascade-attn. With 20 OpenHands runs sharing one long prompt prefix, vLLM
# 0.11.0's engine died with "CUDA error: an illegal memory access" on the H100; cascade attention is
# the path for shared prefixes, and turning it off does not change the outputs' correctness.
DISABLE_CASCADE = os.environ.get("SHORTSTOP_DISABLE_CASCADE", "0") == "1"
PORT = 8000

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .pip_install("vllm==0.11.0", "huggingface_hub[hf_transfer]==0.35.3")
    # the container imports this module again: bake in the deploy-time settings so it sees them
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "SHORTSTOP_GPU": GPU, "SHORTSTOP_MAX_MODEL_LEN": str(MAX_MODEL_LEN),
          "SHORTSTOP_DISABLE_CASCADE": "1" if DISABLE_CASCADE else "0"})
)
hf_cache = modal.Volume.from_name("shortstop-hf-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("shortstop-vllm-cache", create_if_missing=True)

app = modal.App("shortstop-qwen")


@app.function(
    image=image,
    gpu=GPU,
    max_containers=1,
    scaledown_window=10 * 60,
    timeout=24 * 60 * 60,
    volumes={"/root/.cache/huggingface": hf_cache, "/root/.cache/vllm": vllm_cache},
    secrets=[modal.Secret.from_name("shortstop-vllm-key")],
)
@modal.concurrent(max_inputs=64)
@modal.web_server(port=PORT, startup_timeout=30 * 60)
def serve() -> None:
    # vLLM reads VLLM_API_KEY from the environment and rejects requests without it.
    if not os.environ.get("VLLM_API_KEY"):
        raise RuntimeError("VLLM_API_KEY is missing from the shortstop-vllm-key secret")
    cmd = [
        "vllm", "serve", MODEL,
        "--served-model-name", SERVED_NAME,
        "--host", "0.0.0.0",
        "--port", str(PORT),
        "--max-model-len", str(MAX_MODEL_LEN),
        "--gpu-memory-utilization", "0.92",
        "--enable-prefix-caching",
        "--enable-auto-tool-choice",
        "--tool-call-parser", "qwen3_coder",
        "--disable-fastapi-docs",  # the key guards /v1/*; do not publish /docs either
        *(["--disable-cascade-attn"] if DISABLE_CASCADE else []),
    ]
    subprocess.Popen(cmd)
