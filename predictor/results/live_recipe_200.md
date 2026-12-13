# The final recipe live at 200 tasks: the cross-fitted shift (Dec 13)

**Question.** From 200 tasks per batch the final recipe ([final_recipe.md](final_recipe.md)) adds the
cross-fitted shift: after the batch, the predictor's guesses are shifted, each group's from the other
groups' finished runs. Does that correction work in a live run, and what does it change?

## Setup

- **Agent:** OpenHands SDK 1.64.1 with Qwen3-Coder-30B-A3B (FP8), served by vLLM 0.11.0 on one H100,
  temperature 0.7, 12 sandboxes at a time: the same agent and settings as the 100-task live run
  ([live_recipe.md](live_recipe.md)).
- **Tasks:** 100–300 of `tool_ab/configs/tasks.txt` (SWE-bench Verified). Vedanti's full runs of these
  tasks (PR #10) solved 95 of 199: the truth we compare with, 0.477. Their per-task runs are not on
  this machine, so there is no replay and no exact token share here (see "Tokens").
- **Predictor:** the Verified-trained models (`data/predictor/runtime/all`), not calibrated on this
  agent. Its mean first guess for these tasks is 0.618, about 0.14 above the truth: the kind of
  error the cross-fitted shift is meant to remove.
- **The recipe at 200 tasks:**
  - the balanced design, in 4 groups of 50 tasks;
  - p_min 0.05 and κ 0.570, the recipe's tuned κ at 200 tasks (`final_recipe.rule_kappa`);
  - the scaled model floor, c = 0.61;
  - the cross-fitted shift.
- **Three seeds, three independent plans.** The four groups' chances to start are 0.12, 0.20, 0.24
  and 0.32, so 44 of the 200 runs start in each plan; the other 156 never take step 1 and get no
  sandbox.
- **Scoring:** `live_balanced.py` checks every run against its plan, then scores each batch three
  ways on the same runs: the final recipe, the same without the cross-fitted shift, and the plain
  proven interval.

## Results

| Seed | Final recipe: estimate (95% interval) | Contains 0.477 | Runs started / finished / resolved | Tokens |
| --- | --- | --- | --- | --- |
| 1 | 0.511 (0.319 to 0.704) | yes | 44 / 25 / 15 | 17.0M |
| 2 | 0.585 (0.440 to 0.729) | yes | 44 / 26 / 17 | 17.2M |
| 3 | 0.462 (0.327 to 0.597) | yes | 44 / 24 / 11 | 13.8M |

- **All three intervals contain the full-run rate,** under all three scorings. The mean estimate is
  0.519, about one standard error from 0.477, which is noise for three seeds; the full-run rate has
  its own error of about ±0.07.
- **Every live decision matches its plan.** For all 132 runs that ran in sandboxes,
  `live_balanced.py` checked the uniform, P_1 and every later P_k, and the step-0 predictions equal
  the plan's exactly.
- **No failures.** No model call failed (2,289 agent steps in all). No sandbox failed, no run hit
  the 100-step cap (the longest took 86 steps), and grading had no errors.
- **The scaled model floor bound a little** on all three batches: it widens the plain proven interval
  by 1–4%. (On the 100-task batches it did not bind.)

## What the cross-fitted shift did

Each batch's four groups get their own shift, fitted on the other three groups' finished runs. The
shift is in logit units; a negative shift lowers the predictor's guesses.

| Seed | Shifts of the 4 groups (mean) | Estimate without → with | Half-width without → with |
| --- | --- | --- | --- |
| 1 | −0.20, −0.91, −0.50, −1.07 (−0.67) | 0.518 → 0.511 | 0.194 → 0.192 (−1%) |
| 2 | −0.08, +0.02, −0.22, −0.03 (−0.08) | 0.585 → 0.585 | 0.145 → 0.145 (0%) |
| 3 | −1.08, −0.34, −1.15, −1.23 (−0.95) | 0.477 → 0.462 | 0.146 → 0.135 (−8%) |

- **The shift points the right way.** The predictor guesses too high for this agent, and 11 of the
  12 fitted shifts are negative. They vary from batch to batch because each rests on 16 to 23 finished
  runs: seed 2's finished runs happened to resolve more often (17 of 26), so its shifts are near zero.
- **It changed little here, as the replay predicts.** In the replay on the 37 Verified agents
  (`final_recipe_verified.csv`, 200 tasks), an agent whose guesses are off by about 0.5 in logit keeps
  about 0.99 of its interval width with the shift; the gains are for agents much further off, where
  the shift narrows the interval by 1–33% (a 9% agent: 33%). This agent is off by about 0.6.
- **It never hurt:** the interval with the shift is as narrow or narrower in all three batches, and
  the estimate moved by at most 0.015.

## Tokens and compute

The tokens of the full runs of tasks 100–300 are not on this machine, so the token share is an
estimate. Two estimates of their total: 126.7M (the tasks 0–100 full runs' mean per task, 633K, times
200) and 138.0M (the same scaled by the cost model's per-task prediction for these tasks).

- **Tokens:** 10–14% of full runs' per batch (mean 16.0M of about 127–138M).
- **Compute at the reported width,** relative to full runs at equal precision (full runs'
  half-width at 200 tasks: ±0.069): 0.38–1.04 per batch, geometric mean 0.58–0.63. Without the
  cross-fitted shift: 0.62–0.67.
- **As at 100 tasks** ([live_recipe.md](live_recipe.md): geometric mean 0.61, replay 0.60–0.67):
  about 40% saved at equal precision for this agent and predictor. The interval is about 2.3 times
  as wide as full runs' (±0.16 against ±0.07) for about 12% of the tokens.

## What it means

- **The after-batch correction runs live as designed.** The plan is made before the batch, every
  decision follows it, the shift is fitted after the batch from finished runs only, and all
  intervals contain the truth.
- **For this agent the correction changes little,** because the predictor is off by only about 0.6
  in logit. Its value in the replays is for agents much further from the training agents; this run
  checks that it is safe and correct live, not how much it saves for such agents.
- **The recipe saves about 40% at equal precision at 200 tasks, as at 100,** with an uncalibrated
  predictor on a scaffold it was not trained on.

## Cost and issues

- **Modal cost: about $4.25** (Modal's billing report): $2.15 for the GPU server (29.5 minutes),
  $1.63 for the task sandboxes, $0.37 for building the new tasks' images and $0.09 for grading.
- **The GPU server ran only while runs did.** These tasks' sandbox images had never been built on this
  Modal account (a few minutes each), so they were built first, with the GPU server off
  (`run_modal.py --build-images`, added after this run; here a script doing the same). The server
  was woken when they were ready, and a watcher stopped it the second the last launcher exited. Its
  last 4 minutes served one long run, which the plan required to finish.
- **One image build lost its connection** and was rebuilt; no run was affected.

## Limits

- **Three seeds on one agent and 200 tasks.** That checks the live machinery and the correction's
  behaviour; it cannot measure coverage.
- **The truth comes from one full run per task** (PR #10), with its own error of about ±0.07. One of
  the 200 tasks has no full-run result there (95 of 199), which moves the 200-task rate by at most
  0.003.
- **No replay comparison and only an estimated token share:** the per-task full runs of tasks
  100–300 are on Vedanti's machine. With them, `live_balanced.py --full <folders> --replay 300` adds
  both.
- **The correction's large gains are untested live.** They need an agent far from the training
  agents (in the replays, a much weaker one) and its full runs to compare with.

## Reproduce

```bash
export SSL_CERT_FILE=$(python -c 'import certifi; print(certifi.where())')
for s in 1 2 3; do   # plan each batch and build its images, with the GPU server off
  python openhands_plugin/swebench/run_modal.py --mode stop --slice 100:300 -w 16 --seed $s --design balanced \
      --floor 0.05 --kappa 0.5696 --model-floor 0.61 --out data/openhands_live/recipe200_s$s --build-images
done
SHORTSTOP_GPU=H100 SHORTSTOP_MAX_MODEL_LEN=131072 SHORTSTOP_DISABLE_CASCADE=1 modal deploy tool_ab/serving/serve_qwen.py
for s in 1 2 3; do
  python openhands_plugin/swebench/run_modal.py --mode stop --slice 100:300 -w 4 --seed $s --design balanced \
      --floor 0.05 --kappa 0.5696 --model-floor 0.61 --out data/openhands_live/recipe200_s$s &
done; wait
modal app stop shortstop-qwen
# grade the runs that reached their end into <out>/eval/ (predictor/README.md, "Scoring a stop run"), then
python -I predictor/live_balanced.py data/openhands_live/recipe200_s{1,2,3} --truth 0.4774 --name live_recipe_200
```

The run folders (`data/openhands_live/recipe200_s*`) are not committed. `live_recipe_200.csv` holds
the three batches under each scoring.
