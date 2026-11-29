# Live OpenHands runs on SWE-bench Verified (Nov 29, 2026)

The first live runs of the OpenHands plug-in with the stopping rule in the loop. Setup:
- **Agent:** Qwen3-Coder-30B-A3B (FP8), served by vLLM 0.11.0 on one H100 with a 128K context window (`tool_ab/serving/serve_qwen.py`, with `SHORTSTOP_GPU=H100 SHORTSTOP_MAX_MODEL_LEN=131072 SHORTSTOP_DISABLE_CASCADE=1`).
- **Harness:** OpenHands SDK 1.64.1 through `openhands_plugin/swebench/run_modal.py`, 12 workers.
- **Tasks:** 0–100 of `tool_ab/configs/tasks.txt`, in two batches of 50.

The runs themselves are in `data/openhands_live/`, which isn't committed. To repeat them, follow "Live runs on SWE-bench Verified" in `predictor/README.md`: the models and the server, full runs, the replay through both runtimes, stop runs, and scoring a stop run.

## Full runs (the truth)

| Batch | Resolved | Endings | Steps (median, max) | Peak prompt (median, max) |
| --- | --- | --- | --- | --- |
| Tasks 0–50 | 28 / 50 (56%) | all 50 with the finish tool | 26, 70 | 27K, 65.6K tokens |
| Tasks 50–100 | 26 / 50 (52%) | all 50 with the finish tool | 26, 73 | 30K, 70.4K tokens |

- No run hit the 100-step cap or the 128K window.
- Two runs went past the old 64K default.
- Grading had 0 errors.

## Choosing the models (replay of the full runs)

The replay uses the README's guidelines, reading the `standard` design under cross-fit calibration. Values are compute for the reported width, relative to full runs (coverage).

| Full runs replayed | Verified-trained (`runtime/all`) | OpenHands-trained (`runtime/openhands`) |
| --- | --- | --- |
| Tasks 0–50 | 46% (95%) | 82% (97%) |
| All 100, as two batches of 50 | 50% (92%), 44% (93%) | 73% (96%), 74% (96%) |
| First-guess AUC, as trained | 0.92 (tasks 0–50); 0.88, 0.93 | 0.79; 0.82, 0.70 |

**Decision: the defaults, the Verified-trained models.** The guidelines switch to the OpenHands-trained models only if they need at least 5 points less compute; they needed 23–36 points more, in all three replays. The Verified-trained models know each task's solve rate among the 37 training agents, and their first guess is better than the OpenHands-trained models' guess three quarters of the way through a run. Brier scores (lower is better; 0.25 knows nothing), cross-fit, for the two batches of the 100-task replay:

| | Before step 1 | 75% of the way through |
| --- | --- | --- |
| Verified-trained | 0.148, 0.116 | 0.146, 0.109 |
| OpenHands-trained | 0.197, 0.225 | 0.164, 0.201 |

- **The Verified-trained models' guesses stay level during these runs.** On Nebius's OpenHands runs they got worse (0.25 before step 1, 0.29–0.34 at 75%), so the scaffold mismatch cost little here.
- **The OpenHands-trained models' guesses improve during a run**, but they start much weaker and don't catch up.
- **On SWE-rebench tasks**, where the solve rate is missing, the Verified-trained models cost 111–126% and the OpenHands-trained ones 88–90%, so the choice there goes the other way.
- **One check came in a point short.** The guidelines ask for coverage of at least 93% on the chosen line. The 50-task replay that made the decision passed (95%), but one batch of the 100-task replay gave 92%: the Verified-trained models' error bars run slightly narrow on batches of 50. The OpenHands-trained models' coverage was 96–97%.

The replay results are in `live_verified{,100}_{all,openhands}_{signal,designs}.csv`.

## Stop runs (early stopping in the loop)

| Batch | Models | Calibrated on | Estimate (95% interval) | Full-run rate | Runs started | Tokens vs full runs |
| --- | --- | --- | --- | --- | --- | --- |
| Tasks 0–50 | Verified-trained | the same tasks' full runs | 0.647 (0.506 to 0.788) | 0.560, covered | 8 of 50 | 7.6% |
| Tasks 50–100 | Verified-trained | tasks 0–50 only | 0.192 (−0.259 to 0.643) | 0.520, covered | 8 of 50 | 7.9% |
| Tasks 50–100 | OpenHands-trained | tasks 0–50 only | 0.552 (−0.011 to 1.114) | 0.520, covered | 5 of 50 | 4.0% |

- **Coverage:** all three intervals contain the full-run rate, and every stop record passes the estimator's checks.
- **Each stop run is a new run with its own luck.** The model samples at temperature 0.7, so a task's outcome can differ from its full run.
- **Calibrating on the same tasks' earlier runs** (the first row) is allowed, because the shift is fixed before the batch, but it isn't an independent test of coverage. The shift sets the batch's mean first guess equal to those tasks' full-run rate (0.560), so the estimate can move away from it only through the 8 runs that started. It also helps keep that interval narrow.
- **Calibrating on other tasks** (the last two rows) is the honest setting. At these budgets, about 5–8 runs start out of 50, so the intervals are wide.
- **One live draw can't separate the two models.** The replay above is the better guide to which one is cheaper.

## Problems found and fixed during the runs

1. **A text-only reply ended a run early.** `django__django-13344` stopped at step 8 with an empty patch. The runner now answers such a reply with OpenHands' continue message, as OpenHands' own SWE-bench evaluation does: up to 3 times, within the 100-step budget.
2. **The vLLM engine died under 20 concurrent runs** with "CUDA error: an illegal memory access", and 11 runs ended at step 0. The fix has three parts:
   - `--disable-cascade-attn`, since every run shares one long prompt prefix, which is the case cascade attention handles;
   - model-call retries that outlast a server restart;
   - 12 workers instead of 20.
   There were no further server errors.
3. **A diff that wasn't valid UTF-8 crashed the driver** for `sphinx-doc__sphinx-7454`. Patches are now decoded with replacement, and the rerun finished normally.
4. **One image build failed** because Docker Hub didn't answer. The task was retried.

## Cost

$11.05 of Modal compute on Nov 29: $6.97 for the H100 server, $3.93 for task sandboxes and $0.16 for grading.
