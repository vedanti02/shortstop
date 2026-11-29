---
license: mit
library_name: lightgbm
tags:
- lightgbm
- agent-evaluation
- early-stopping
- swe-bench
- openhands
---

# shortstop predictor

LightGBM models that read a coding agent's run step by step and predict two things: the chance that the run ends solved, and how many tokens it still needs. The [shortstop](https://github.com/vedanti02/shortstop) project uses them to stop agent evaluations early, at random, and reweight what it saw ("Russian roulette", or randomized truncation). The score stays exactly unbiased, and the error bar stays valid, whatever the quality of these models. Better models only make the evaluation cheaper.

## The two models

| Folder | Trained on | Use it for |
| --- | --- | --- |
| `runtime/all` | 37 mini-swe-agent submissions on SWE-bench Verified (18,500 runs) | mini-swe-agent runs on SWE-bench Verified |
| `runtime/openhands` | OpenHands runs of Qwen3-Coder-480B on SWE-rebench tasks (55,953 runs, from Nebius's trajectories) | OpenHands runs; give the shortstop OpenHands plug-in `predictor_tokens="estimated"` |

Each folder holds:
- `success.txt`, a LightGBM model of P(the run ends solved | the steps so far);
- `cost.txt`, a LightGBM model of log(1 + tokens still to be spent);
- `meta.json`, with the feature lists, the stopping rule's κ and floor, and the gold patch tables the models read.

## Results

These come from replaying logged runs. "Compute" is the share of full-run compute needed for an error bar of the same width (lower is better).

- **`runtime/all`**, on SWE-bench Verified with each of the 37 agents held out: 47.7% (the `standard` design), with 95% coverage.
- **`runtime/openhands`**, on 1,000 held-out Nebius tasks (two batches of 500): 88% and 90%, with 96% coverage. On the same tasks, `runtime/all` costs 126% and 115%.
- **Why the OpenHands saving is modest:** in these runs, 90% of the outcome information arrives at the last step.

## How to use them

From a clone of the [shortstop repository](https://github.com/vedanti02/shortstop):

```bash
python predictor/fetch_models.py      # both folders into data/predictor/runtime/, plus the gold tables
```

Then load one with `Runtime.load("data/predictor/runtime/openhands")` (`predictor/runtime.py`), or with the plug-in adapter (`predictor/plugin_adapter.py`). The gold patch tables aren't included here. `fetch_models.py` builds them from their public sources, [princeton-nlp/SWE-bench_Verified](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified) and [nebius/SWE-rebench](https://huggingface.co/datasets/nebius/SWE-rebench).

## Training data

- **`runtime/all`:** SWE-bench Verified trajectories of 37 mini-swe-agent submissions, from the public SWE-bench submissions bucket.
- **`runtime/openhands`:** [nebius/SWE-rebench-openhands-trajectories](https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories) (CC-BY-4.0). Tasks were held out by repository.
- **Gold patches and tests:** princeton-nlp/SWE-bench_Verified and nebius/SWE-rebench.

## Limitations

- Both models have run in one live evaluation so far: OpenHands with Qwen3-Coder-30B on 100 SWE-bench Verified tasks, where `runtime/all` needed 44–50% of full-run compute and `runtime/openhands` 73–82% (`predictor/results/live_openhands_verified.md` in the shortstop repository). The other numbers come from replaying logged runs.
- `runtime/openhands` comes from one model on OpenHands 0.54, and it has never seen a SWE-bench Verified repository. Its training data logs no tokens, so it counts tokens as characters / 4. Give it the same, which is what the plug-in's `predictor_tokens="estimated"` does.

## License

MIT (see `LICENSE`), copyright (c) 2026 Deepika Palagani, Vedanti Kshirsagar and Rishiraj Nagarajan. It covers the model files in this repository. The training data keeps its own terms: nebius/SWE-rebench-openhands-trajectories is CC-BY-4.0 and credited above, and the SWE-bench submission trajectories come with no stated license.
