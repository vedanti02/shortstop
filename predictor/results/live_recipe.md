# The final recipe live: OpenHands on 100 SWE-bench Verified tasks (Dec 13)

**Question.** Does the final recipe ([final_recipe.md](final_recipe.md)) work in a live run, and does it
behave as the replays predict?

## Setup

- **Agent:** OpenHands SDK 1.64.1 with Qwen3-Coder-30B-A3B (FP8), served by vLLM 0.11.0 on one H100
  (128K context, cascade attention off), temperature 0.7, 12 sandboxes at a time. It is the same
  agent as the Nov 29 runs ([live_openhands_verified.md](live_openhands_verified.md)).
- **Tasks:** 0–100 of `tool_ab/configs/tasks.txt` (SWE-bench Verified). Their Nov 29 full runs solved
  54 of 100: that is the truth we compare with.
- **Predictor:** the Verified-trained models (`data/predictor/runtime/all`), not calibrated on this
  agent. Its mean first guess is 0.616 against the true 0.54, and nothing from these tasks' earlier
  runs enters the plan.
- **The recipe at 100 tasks:**
  - the balanced design, in 2 groups of 50 tasks;
  - p_min 0.05, and κ 0.8658, the recipe's tuned κ at 100 tasks;
  - the scaled model floor, c = 0.61;
  - no cross-fitted shift, since it applies only from 200 tasks.
- **Three seeds, three independent plans.** In each plan, every run in one group has a 0.24 chance
  to start and every run in the other 0.44, so exactly 34 of the 100 runs start.
- **How it ran:** `run_modal.py --design balanced` made each plan before any run started. The 66
  runs per seed that never take step 1 got no sandbox. The same controller and adapter code decided
  them and wrote their records on the launching machine.

## Results

| Seed | Estimate (95% interval) | Contains 0.54 | Runs started / finished | Tokens vs full runs | Compute at reported width |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.477 (0.289 to 0.665) | yes | 34 / 19 | 18.6% | 0.69 |
| 2 | 0.443 (0.243 to 0.643) | yes | 34 / 20 | 21.1% | 0.88 |
| 3 | 0.544 (0.399 to 0.688) | yes | 34 / 17 | 17.0% | 0.37 |

- **All three intervals contain the full-run rate.** Each live run has new luck (temperature 0.7),
  so the target is the agent's expected solve rate. The 0.54 from full runs estimates that target
  with its own error of about ±0.10.
- **The scaled model floor did not bind** on these batches, so the recipe's interval equals the
  plain proven interval.
- **The cross-fitted shift** is not part of the recipe at this size. Applied after the fact, it
  moves the estimates by at most 0.008.
- **Every live decision matches its plan.** For all 102 runs that ran in sandboxes,
  `live_balanced.py` checked the uniform, P_1 and every later P_k, recomputed from the logged
  prediction and remaining cost. In every sandbox the step-0 predictions equal the plan's exactly.
- **No failures:**
  - the model server answered about 2,100 calls, none failed;
  - no sandbox failed;
  - grading had no errors.

## Live against replay

To compare, the same recipe was replayed on the Nov 29 full runs of these tasks for 300 plans, with
predictions computed from the full runs' logged steps as the live adapter computes them. Replay
seeds 1–3 use the live runs' own random draws (`live_recipe_replay.csv`).

| | Live, 3 seeds | Replay, 300 plans |
| --- | --- | --- |
| Tokens vs full runs | 17.0–21.1% (mean 18.9%) | 18.7% |
| Interval half-width (full runs: 0.098) | 0.145–0.200 (mean 0.178) | 0.181 |
| Runs finished, seeds 1–3 | 19, 20, 17 | 18, 20, 18 |
| Mean estimate | 0.488 | 0.536 (truth 0.540) |
| Compute at the reported width | 0.37–0.88 (geometric mean 0.61) | 0.67 |
| Compute at the actual spread | (3 seeds cannot measure it) | 0.60 |

"Compute" is tokens × variance, relative to full runs at equal precision. The replay holds every
run's outcome fixed, so its spread over plans is the design's alone. Its actual-spread compute
adds the runs' own luck, which full runs have too, as `baselines.py` does.

## What it means

- **The recipe runs live as designed.** One plan is made before the batch, every decision follows
  it, runs that never start need no sandbox, and the intervals contain the truth.
- **Live behaviour matches the replay.** The two agree on the share of tokens, the interval width
  and the number of finished runs. The live mean (0.488) is about one standard error below 0.54,
  which is noise for three seeds.
- **For this agent at 100 tasks, the recipe saves about 40% at equal precision.** The replay puts it
  at 0.60 of full runs' compute, against 0.49 for the mini-swe-agent agents of the main table
  (final_recipe.md). Here the predictor is not calibrated, and the agent's scaffold differs from the
  training agents'.
- **The trade-off.** The interval is about 1.8 times as wide as full runs' (±0.18 against ±0.10), for
  19% of the tokens.

## Cost and issues

- **Modal cost: $3.15 in total**, from Modal's billing report: $2.11 for the GPU server, $0.94 for
  the task sandboxes and $0.10 for grading. The GPU server was stopped as soon as the last run
  ended.
- **Sandboxes failed to start on the first pilot** with `CERTIFICATE_VERIFY_FAILED`. This laptop's
  python.org Python finds no CA bundle, and uploading the repository to Modal needs one.
  - Fix: `SSL_CERT_FILE` pointing at certifi's bundle (documented in predictor/README.md).
  - No run was lost. The GPU sat idle for about 5 minutes and was stopped by hand rather than left
    for its 10-minute shutdown.
- **The launcher's packages** (modal, python-dotenv, swebench 4.1.0) were added to `.venv` with
  every existing package pinned, so none changed.

## Limits

- **Three seeds on one agent and 100 tasks.** That is enough to check that the live machinery works
  and matches the replay. It is not enough to measure coverage, since each seed is one draw.
- **The truth (0.54) has its own error,** about ±0.10, because it is the full runs' rate.
- **The cross-fitted shift is not part of the recipe at 100 tasks.** Its live check, on 200 tasks,
  is in [live_recipe_200.md](live_recipe_200.md).
- **κ = 0.866 was the top of its tuning grid.** A grid up to 2.0 keeps it
  ([final_recipe.md](final_recipe.md), "The κ grid").

## Reproduce

```bash
export SSL_CERT_FILE=$(python -c 'import certifi; print(certifi.where())')   # if sandboxes fail with CERTIFICATE_VERIFY_FAILED
SHORTSTOP_GPU=H100 SHORTSTOP_MAX_MODEL_LEN=131072 SHORTSTOP_DISABLE_CASCADE=1 modal deploy tool_ab/serving/serve_qwen.py
for s in 1 2 3; do
  python openhands_plugin/swebench/run_modal.py --mode stop --slice 0:100 -w 4 --seed $s --design balanced \
      --floor 0.05 --kappa 0.8658 --model-floor 0.61 --out data/openhands_live/recipe_s$s &
done; wait
modal app stop shortstop-qwen
# grade the runs that reached their end (predictor/README.md, "Scoring a stop run") into <out>/eval/, then
python -I predictor/live_balanced.py data/openhands_live/recipe_s{1,2,3} \
    --full data/openhands_live/full data/openhands_live/full_b --name live_recipe --replay 300
```

The run folders (`data/openhands_live/recipe_s*`) are not committed. `live_recipe.csv` holds the
three batches under each scoring, and `live_recipe_replay.csv` the 300 replayed plans.
