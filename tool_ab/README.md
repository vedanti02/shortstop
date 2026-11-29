# tool_ab (Rishi)

Tool A/B agent runs and the mini-swe-agent plug-in.

- Data: new paired runs for 3 tool changes
- Stand-in: plug-in with a placeholder stop policy (never stop)
- Done when: full-run verdicts are computed and the plug-in runs end to end

## What is here

| Path | What it does |
| --- | --- |
| `shortstop_plugin/` | The plug-in: `StoppingAgent` (continue-or-stop hook), tool variants, policies |
| `configs/base.yaml` | Baseline arm: mini-swe-agent's SWE-bench config with Qwen on Modal |
| `configs/{descriptions,search,compressed}.yaml` | One overlay per tool change |
| `configs/tasks.txt` | All 500 SWE-bench Verified tasks in a fixed shuffled order (seed 0) |
| `serving/serve_qwen.py` | Qwen3-Coder-30B-A3B (FP8) on vLLM on a Modal GPU, behind an API key |
| `serving/check_endpoint.py` | One request to confirm the endpoint returns parsed bash tool calls |
| `run_arm.py` | Runs one arm on a slice of `tasks.txt` with Modal sandboxes |
| `evaluate.py` | Scores predictions on SWE-bench Verified in Modal sandboxes |
| `convert.py` | Runs plus evaluation report to the shared JSONL format |
| `analyze.py` | Paired full-run verdict per tool change, written to `results/` |
| `tasks.py` | Regenerates `configs/tasks.txt` |
| `remote/full_run.py` | Runs every arm, scoring and analysis on Modal, so the laptop can be closed |
| `remote/watchdog.py` | Spending backstop: stops the run, its sandboxes and the GPU server at a deadline |
| `results/` | Verdicts from the full run (below) |

## Results

Full run, 2026-11-21: the first 100 tasks of `configs/tasks.txt`, Qwen3-Coder-30B-A3B (FP8), all
four arms, every patch scored. 10 of the 400 runs lost their sandbox connection partway
("Cannot connect to host", "Connection reset by peer"; 1 baseline, 2 descriptions, 4 search,
3 compressed). The run code at the time showed those failures to the agent instead of ending
the run, so they were classed as infrastructure errors and rerun on 2026-11-23 with the fixed
code (run `full-100-v2`). 9 of the 10 finished; `search/sphinx-doc__sphinx-7454` lost its
connection again late in the run (both times during a Sphinx build), so it stays excluded
and the search comparison uses the 99 tasks both arms have.

| Change | Tasks | Baseline | With change | Difference (95% CI) | Wins / losses | McNemar p | Tokens | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| descriptions | 100 | 39.0% | 26.0% | -13.0 (-22.0 to -4.0) | 5 / 18 | 0.011 | 1.26x | worse |
| search | 99 | 39.4% | 34.3% | -5.1 (-13.1 to +3.0) | 6 / 11 | 0.332 | 1.11x | no detectable difference |
| compressed | 100 | 39.0% | 32.0% | -7.0 (-15.0 to +0.0) | 4 / 11 | 0.118 | 0.94x | no detectable difference |

Resolved out of 100: baseline 39, descriptions 26, search 34, compressed 32. A verdict is firm
when the bootstrap interval excludes zero and McNemar p < 0.05, and borderline when only one
of them does. Before the rerun, compressed was borderline worse (p = 0.057, 96 tasks); with all
100 tasks neither test excludes zero. None of the three tool changes helps this model; longer
tool descriptions clearly hurt it. Tokens include failed model calls (see
`shortstop_plugin/steps.py`). The whole run cost about $44 of Modal compute (about 15 h; the
GPU server is two thirds of it). Trajectories in the shared format (`qwen-*.jsonl`) stay out
of git, like all run data.

## The three tool changes

Every arm runs the same Qwen model, sampling settings, step limit and tasks. Each arm changes one
thing; `tests/test_configs.py` checks that no other setting differs from the baseline.

| Arm | Change | Where |
| --- | --- | --- |
| `baseline` | mini-swe-agent's SWE-bench prompt and bash tool, unchanged | `base.yaml` |
| `descriptions` | Detailed bash tool description: subshell semantics, timeout, output limits, how to view and edit files | `descriptions.yaml`, `shortstop_plugin/model.py` |
| `search` | A `search` command installed in the sandbox (grouped, capped matches; file-name search), documented in the prompt | `search.yaml`, `shortstop_plugin/scripts/search` |
| `compressed` | Every output rewritten, short ones too: ANSI codes stripped, progress bars kept at their final state, CRLF endings dropped, lines over 300 characters cut, runs of blank lines collapsed, repeated lines replaced with a marker; then anything still over 4,000 characters keeps its head and tail | `compressed.yaml`, `shortstop_plugin/compress.py` |

One baseline arm serves all three comparisons, so the experiment is 4 arms, not 6.

## The plug-in

`shortstop_plugin.agent.StoppingAgent` is a mini-swe-agent agent. Before step k it calls the
predictor on the steps so far to get f_{k-1} and the stop policy to get p_k. It draws one
uniform number u per task and runs step k while u < p_1 * ... * p_k, so each step still runs
with probability p_k given the earlier ones, and arms with the same seed stop at matching
points as often as possible. Each step is decided once, even if the model's reply fails to
parse and is retried. Policies and predictors are named by dotted path in the config:

```yaml
agent:
  stop_policy: shortstop_plugin.policies.never_stop    # the stand-in; also constant, tracking
  stop_policy_kwargs: {}
  predictor: shortstop.predictor.constant_predictor    # swap in Deepika's predictor here
  predictor_kwargs: {p: 0.5}
  seed: 0                                              # draws depend only on (seed, task)
```

Each trajectory saves `info.shortstop` with `predictions` (f_0, f_1, ...), `continue_probs`
(p_1, p_2, ...), `s`, `steps_run`, `stopped_early`, and the seed, agent name, policy and
predictor settings. For `rr_estimate(f, p, s)`:

```python
s = rec["s"]                                   # = len(continue_probs) - stopped_early
f = rec["predictions"][: s + 1] if rec["stopped_early"] else rec["predictions"][:s] + [Y]
```

`s` can be one more than `steps_run`: a run that ends inside a step after its draw (context
overflow, repeated format errors, a format error on the last allowed call) counts that
attempted step as the one that reveals Y.

- A predictor or policy that takes a `task_id` keyword gets the task ID; before step 1 the prefix
  is empty, so that is all the first prediction can go on. (Provisional until the shared
  `Predictor` type in `src/shortstop` takes it.)
- A policy gets `(prefix, predictions)` and returns p_k in (0, 1]; a predictor returns f in [0, 1].
  Anything else, or an exception, raises `PredictorError`: `run_arm.py` starts no new tasks and
  exits with an error, and the run is not retried as an infrastructure error.
- No draw is made for a step that cannot happen. When the step or cost limit is about to end the
  run, the agent ends it without drawing, so a full run of T steps has exactly T entries in
  `continue_probs`.
- Predictors and policies are built once per config and shared by all worker threads, so a learned
  predictor is loaded once, by `run_arm.py` before any sandbox starts. It must be safe to call from
  several threads.
- With `save_diffs: true` (on in `base.yaml`) the agent saves the repository diff after each step
  under `info.step_diffs`, built in a throwaway git index so neither the repository nor the model
  sees it. `convert.py` writes them to `qwen-<arm>.diffs.jsonl`. A diff equal to the previous one
  is saved as `"unchanged": true`, diffs are cut at 50,000 characters, and the submission step has
  no row (its diff is the submitted patch in `preds.json`).

## Running it

All commands from the repo root with the environment active. Install the extras once:

```bash
pip install "mini-swe-agent[modal]==2.4.6" "swe-rex==1.4.0" python-dotenv  # pinned: environment.py overrides mini-swe-agent internals
```

1. **Serve the model** (uses Modal GPU credits while running):

   ```bash
   modal secret create shortstop-vllm-key VLLM_API_KEY=$(python -c "import secrets; print(secrets.token_urlsafe(32))")
   modal deploy tool_ab/serving/serve_qwen.py
   cp tool_ab/.env.example tool_ab/.env    # paste the URL + /v1 and the same key
   python tool_ab/serving/check_endpoint.py
   ```

2. **Pilot: 5 tasks, baseline only.** Checks image builds, tool calls and timing before spending more.

   ```bash
   python tool_ab/run_arm.py --arm baseline --slice 0:5 -w 5
   ```

3. **Early batch for Deepika: 20 tasks.** Convert after evaluation (step 5) and send her
   `data/tool_ab/qwen-baseline.jsonl`.

   ```bash
   python tool_ab/run_arm.py --arm baseline --slice 0:20 -w 10
   ```

4. **All arms on the same tasks.** Raise the slice as the budget allows; finished tasks are skipped.

   ```bash
   for arm in baseline descriptions search compressed; do
     python tool_ab/run_arm.py --arm $arm --slice 0:100 -w 16
   done
   modal app stop shortstop-qwen
   ```

5. **Evaluate, convert, analyze.** `evaluate.py` scores predictions in Modal sandboxes (CPU only)
   with swebench's eval scripts and grading. swebench's own `--modal true` path is broken with
   modal 1.x in both 4.1.0 and 5.0.2, so use this instead (needs `pip install "swebench==4.1.0"`):

   ```bash
   python tool_ab/evaluate.py --preds data/tool_ab/runs/baseline/preds.json --run-id baseline -w 8
   python tool_ab/convert.py --arm baseline --report data/tool_ab/eval/baseline.json
   python tool_ab/analyze.py
   ```

   `convert.py` accepts evaluate.py's report, the SWE-bench harness report, or
   `{task: {"resolved": bool}}`. A task the report did not score (a grading error, or missing) is
   left out as `NotScored`, not counted as unresolved; `evaluate.py` exits with an error when that
   happens.

6. **Rerun infrastructure failures.** A run that ended because a sandbox failed to start, lost its
   connection, or the model server dropped says nothing about the tool change. A sandbox that never
   started leaves an entry in `preds.json` but no trajectory (`NoTrajectory`); a lost sandbox
   connection ends the run with `SandboxConnectionError`, and older runs in which any command lost
   the connection count the same way. `convert.py` leaves these out (listed in
   `qwen-<arm>.errors.json`) instead of scoring them as failures. Rerun those tasks with
   `python tool_ab/run_arm.py --arm <arm> --slice 0:100 --retry-errors`. Agent endings (submitted, step
   limit, repeated format errors, context overflow) are real results; see `shortstop_plugin/status.py`.

## Running it with early stopping

The same pipeline with the learned predictor in place of the never-stop placeholder
(`predictor/plugin_adapter.py`, the runtime's `standard` design). Every arm gets the same tasks,
the same seed (`base.yaml`) and the same calibration, so the arms share step-0 predictions and
stop draws.

1. **Get what the predictor loads** (once): `python predictor/fetch_models.py --models all`
   downloads `data/predictor/runtime/all/` from Hugging Face and builds
   `data/meta/swebench_verified.parquet` (or build both yourself, "Run it" in
   `predictor/README.md`). The environment also needs `scipy`, `lightgbm`, `pyarrow` and
   `huggingface_hub`.

2. **Save the baseline's full-run outcomes for calibration** as `{task_id: 0 or 1}` inside
   `tool_ab/`, which is the folder the Modal image carries:

   ```bash
   mkdir -p tool_ab/calibration && python - <<'EOF'
   import json
   rows = map(json.loads, open("data/tool_ab/qwen-baseline.jsonl"))
   outcomes = {r["task_id"]: r["outcome"] for r in rows if r["outcome"] in (0, 1)}
   json.dump(outcomes, open("tool_ab/calibration/qwen-baseline.json", "w"), indent=1, sort_keys=True)
   EOF
   ```

3. **Pilot locally, then run every arm on Modal.**

   ```bash
   python tool_ab/run_arm.py --arm baseline --slice 0:5 -w 5 --stop \
       --calibrate-from tool_ab/calibration/qwen-baseline.json -o data/tool_ab/stop-pilot/runs/baseline
   modal deploy tool_ab/remote/full_run.py           # rebuilds the image with the predictor
   python tool_ab/remote/full_run.py launch --run-name stop-100 --slice 0:100 --stop \
       --calibrate-from tool_ab/calibration/qwen-baseline.json
   ```

   Use a new output folder or run name: finished tasks are skipped on a rerun, so reusing the
   full runs' folder would run nothing.

4. **Watch and read the result.** `run_arm.py --stop` writes the settings to
   `<runs>/<arm>/stopping.yaml` and every decision to `<root>/live/<arm>.decisions.jsonl`.
   `predictor/live_monitor.py status` follows a batch; the remote run ends with
   `live_monitor.py report`, written to `logs/stop_report.log`: each arm's score and 95% interval
   and each arm minus the baseline, with every stop record checked. Add
   `--truth <folder with the full runs' JSONL>` to compare with the full-run rates.

   Runs the plug-in stops submit nothing, so `evaluate.py` starts no sandbox for them, and
   `analyze.py` is skipped because it needs full runs.

### Live result (run `stop-100`, 2026-11-29)

All four arms on the same 100 tasks as the full run, with the Verified-trained models
(`runtime/all`, fetched with `predictor/fetch_models.py --models all`) and calibrated on the
v2 full run's baseline outcomes (`calibration/qwen-baseline.json`: 100 tasks, 39 resolved).
A 10-task baseline pilot on Modal came first. Every run ended as an agent outcome: no
infrastructure errors, no grading errors, and every stop record passes the monitor's checks.
The run took about an hour; the pilot and the run together cost $3.32 of Modal compute, against
about $44 for the full run. Full report: `results/stop_run_report.md` (and `.json`).

| Arm | Live estimate (95% interval) | Full-run rate | Ran past step 1 | Share of full-run tokens |
| --- | --- | --- | --- | --- |
| baseline | 0.347 (0.194 to 0.500) | 0.390 | 16 / 100 | 9.4% |
| descriptions | 0.218 (0.038 to 0.397) | 0.260 | 16 / 100 | 7.1% |
| search | 0.404 (0.221 to 0.586) | 0.343 | 16 / 100 | 6.8% |
| compressed | 0.327 (0.170 to 0.483) | 0.320 | 16 / 100 | 9.6% |

| Change | Live difference (95% interval) | Full-run difference | Verdict |
| --- | --- | --- | --- |
| descriptions | -0.130 (-0.297 to +0.038) | -0.130 | no detectable difference |
| search | +0.056 (-0.091 to +0.203) | -0.051 | no detectable difference |
| compressed | -0.020 (-0.050 to +0.009) | -0.070 | no detectable difference |

- **Every arm's interval contains its full-run rate, for 7-10% of the full run's tokens.**
  About 88% of runs stop, nearly all before step 1 (the mean step-1 reach probability is 0.18),
  so most of the saving comes from the decision before the first step.
- **No tool change is detectable at this precision.** Descriptions' live difference equals the
  full run's (-0.130), but its interval crosses zero; the full run, which finished every run,
  called it worse.
- **The paired intervals rest on few tasks.** The arms share stop draws, so the same 16 tasks run
  past step 1 in every arm, and 85 of the 100 paired differences are exactly zero. Compressed's
  interval (-0.050 to +0.009) misses its full-run difference (-0.070): a normal interval from 15
  nonzero values is unreliable, and the full run's outcomes are themselves one draw of a
  stochastic agent (the baseline's sympy__sympy-23950 resolved in one run and not the other).
- **The calibration saw these tasks.** The one calibration shift was fitted on the baseline's
  full-run outcomes for the same 100 tasks. The estimates stay unbiased whatever the shift is,
  but a real evaluation would fit it on a pilot or an earlier agent, and its intervals could be
  a little wider than these.
- **The offline rehearsal predicted this.** `predictor/plugin_rehearsal.py` on the logged v2
  runs with the same settings gave the same pattern: 88% stopped, 7-10% of tokens, every
  arm covered, no detectable difference.
- `search/sphinx-doc__sphinx-7454`, excluded from the full run after losing its sandbox twice,
  was stopped before step 1 here, so all 100 tasks count in every arm. Run data (trajectories,
  stop records, decision logs) stays out of git, in `data/tool_ab/remote/stop-100/`.

## Implementation notes

- **Sandbox commands run in bash with conda `testbed` active.** mini-swe-agent's `swerex_modal`
  environment runs commands under `/bin/sh` and replaces the sandbox's environment, so `BASH_ENV` is
  ignored and `python` is the system interpreter. `shortstop_plugin/environment.py` fixes this, and
  `run_arm.py` uses it for `environment_class: swerex_modal`. Plain `mini-extra swebench` with
  our configs does not get the fix.
- **Sandboxes are terminated after each run.** Upstream, neither the batch runner nor swe-rex 1.4.0
  terminates a live Modal sandbox, so each one would keep billing until `deployment_timeout` (the
  sandbox lifetime, 2 h; `runtime_timeout` is only the HTTP timeout of each call).
  `run_arm.py` and `environment.py` handle this. To check for leftovers after a crash:
  `python -c "import modal; a = modal.App.lookup('swe-rex'); print(list(modal.Sandbox.list(app_id=a.app_id)))"`.
- **Stop records live beside the trajectories.** The shared format has no field for predictions or
  p_k, so `qwen-<arm>.stops.json` next to each JSONL is the agreed place for them.
- **Outcome -1 means "stopped early, not evaluated".** A run the plug-in stopped early has no final
  result; `convert.py` writes its outcome as -1. Infrastructure errors are not -1: they are left out
  of the JSONL and listed in `qwen-<arm>.errors.json`. Full runs are always 0 or 1.
- **Same step code as `coverage/`, different logs.** `shortstop_plugin/steps.py` counts steps like
  `to_steps` in `coverage/download_swebench.py`: one model call plus its observations. But
  mini-swe-agent 1.17.5 (the downloaded runs) logged a reply that failed to parse as a step, and
  2.4.6 logs it only as an error message. Here such a call is not a step, and its tokens go to the
  next step, so per-step counts are not directly comparable between the two.
- **Departures from upstream mini-swe-agent:** step limit 100 instead of 250 (bounds compute), cost
  and wall-time limits off (a self-hosted model has no price, and run speed depends on server load,
  not on the tool change), and the runner swaps in the plug-in agent because mini-swe-agent's batch
  runner ignores `agent_class`.
- **`search` is checked on both platforms.** The tests run it with the macOS tools, and the same
  cases give identical output in `ubuntu:22.04` (GNU grep, mawk), which is what the SWE-bench
  images use.

## Tests

```bash
pytest tool_ab/tests        # no network or API calls
```

The agent tests run the plug-in end to end with mini-swe-agent's scripted test model in a local
shell, and `test_cli.py` drives `run_arm.py` with the SWE-bench runner mocked.
