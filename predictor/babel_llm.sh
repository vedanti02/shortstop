#!/bin/bash
# LLM task-difficulty jobs on a Slurm GPU node, offline: models from a shared Hugging Face cache,
# Python packages from the uv cache, the environments on the node's local disk.
#
#   sbatch -p <partition> --qos=<qos> --account=<account> --gres=gpu:<type>:1 predictor/babel_llm.sh <job>
#
# Submit from a copy of the repository holding predictor/ and data/verified.parquet (SWE-bench
# Verified's test split). Outputs land in that copy's data/predictor/new_tasks/:
#   embed8   llm_embed_q8.npz   Qwen3-8B hidden states (a 48 GB GPU)
#   embed32  llm_embed_q32.npz  Qwen3-32B hidden states (an 80 GB GPU)
#   geval32  llm_geval_q32.jsonl  Qwen3-32B on vLLM, G-Eval rubric without thinking (an 80 GB GPU)
# A model needs a complete snapshot in the cache (config.json and its shards); the job stops if not.
# Environment overrides: HUB (model cache), UV, PY (a Python matching the cached wheels), SCRATCH_DIR.
#SBATCH -J llm_difficulty
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 03:00:00
#SBATCH -o %x_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
HUB=${HUB:-/data/hf_cache/hub}
UV=${UV:-$HOME/.local/bin/uv}
PY=${PY:-/usr/bin/python3.12}
SCRATCH=${SCRATCH_DIR:-/scratch/$USER}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=$SCRATCH/hf_home

snapshot() {  # the model's local snapshot directory, or stop: nothing is ever downloaded
  local dir
  dir=$(ls -d "$HUB/models--$1/snapshots/"*/ 2>/dev/null | head -1)
  [ -n "$dir" ] && [ -f "$dir/config.json" ] || { echo "no complete local copy of $1 under $HUB" >&2; exit 3; }
  echo "$dir"
}
venv() {  # venv <name> <packages...>: built once per node from the uv cache, never downloaded
  local dir=$SCRATCH/venv_$1
  shift
  [ -x "$dir/bin/python" ] || "$UV" venv --python "$PY" "$dir" >&2
  "$UV" pip install --offline --python "$dir/bin/python" "$@" >&2
  echo "$dir"
}

mkdir -p "$SCRATCH" data/predictor/new_tasks
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
case "${1:-}" in
  embed8 | embed32)  # last-token hidden states at half, three quarters and all of the depth
    V=$(venv embed torch==2.10.0 transformers==4.57.6 accelerate pandas pyarrow numpy)
    if [ "$1" = embed8 ]; then name=Qwen--Qwen3-8B tag=q8; else name=Qwen--Qwen3-32B tag=q32; fi
    MODEL=$(snapshot "$name")  # a failed lookup stops the job here (set -e on assignments)
    "$V/bin/python" predictor/llm_embed.py embed --tasks data/verified.parquet --tag "$tag" --layers 0.5 0.75 1.0 \
        --model "$MODEL"
    ;;
  geval32)  # Qwen3-32B in bf16 needs about 64 GB: an 80 GB GPU
    V=$(venv vllm vllm==0.18.1 pandas pyarrow numpy certifi)
    MODEL=$(snapshot Qwen--Qwen3-32B)
    port=$((8100 + SLURM_JOB_ID % 500))
    "$V/bin/vllm" serve "$MODEL" --served-model-name qwen3-32b --api-key local --port "$port" \
        --max-model-len 12288 --gpu-memory-utilization 0.95 > "vllm_${SLURM_JOB_ID}.log" 2>&1 &
    server=$!
    trap 'kill $server 2>/dev/null' EXIT
    printf 'LOCAL_BASE=http://127.0.0.1:%s/v1\nLOCAL_KEY=local\n' "$port" > "local_${SLURM_JOB_ID}.env"
    "$V/bin/python" predictor/llm_difficulty.py rate --method geval --tag q32 --no-thinking --model qwen3-32b \
        --env "local_${SLURM_JOB_ID}.env" --base-var LOCAL_BASE --key-var LOCAL_KEY \
        --source data/verified.parquet --max-tokens 700 --workers 16 --wait-minutes 40
    ;;
  *)
    echo "usage: babel_llm.sh embed8|embed32|geval32" >&2
    exit 2
    ;;
esac
