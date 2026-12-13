# shortstop plug-in for OpenHands

Stops OpenHands agent runs early at random, before a model call, and records what the
shortstop estimator needs so that the benchmark score stays exactly unbiased. It is the
OpenHands counterpart of the mini-swe-agent plug-in in `tool_ab/shortstop_plugin`, with the
same decision rule, the same random draw and the same record format.

Status: the decision logic and the OpenHands hook are tested offline with a scripted model,
and the learned predictor is checked through the hook against `runtime.py`. It has also run
live: Qwen3-Coder-30B on SWE-bench Verified tasks in Modal sandboxes (`swebench/run_modal.py`),
with full runs and eight early-stopped runs whose 95% intervals all contained the full-run
resolve rate; see [What is and is not tested](#what-is-and-is-not-tested).

## Install

Built and tested against **`openhands-sdk==1.64.1`** (the OpenHands agent SDK,
"software-agent-sdk"), with `openhands-tools==1.64.1`, on Python 3.12. The SDK needs
Python 3.12 or later; the parts of this package that do not import OpenHands also run on 3.9.

```bash
pip install -e .                                   # the shortstop package, from the repo root
pip install -e "openhands_plugin[openhands]"       # this plug-in and the pinned SDK
```

Importing the hook with any other SDK version raises an `ImportError` that names both
versions. The hook overrides `Agent.step` and reads the conversation's events, and a model
call that slipped past it would bias the score, so a new SDK release has to be checked
first: set `SHORTSTOP_ALLOW_UNTESTED_OPENHANDS=1`, run the tests below, and update
`SUPPORTED_SDK` in `shortstop_openhands/__init__.py` if they pass.

The legacy `openhands-ai` package (`AgentController`) is not supported.

## The one-line change

Wrap the agent before you make the conversation. Everything else is your usual OpenHands
code.

```python
from openhands.sdk import LLM, Agent, Conversation
from shortstop_openhands import with_shortstop, save_run

agent = Agent(llm=LLM(model=..., api_key=...), tools=[...])
agent = with_shortstop(agent, instance_id=task_id, seed=0,            # <- the change
                       stop_policy="shortstop_openhands.policies.constant",
                       stop_policy_kwargs={"p": 0.95})

conversation = Conversation(agent=agent, workspace=workspace)
conversation.send_message(task_text)
try:
    conversation.run()
finally:
    save_run(conversation, "runs/")    # runs/<task_id>.shortstop.json
```

`with_shortstop` returns a copy of the agent with the same model, tools and settings (a test
checks that the model is sent the same prompt and tools). Use one copy per task run: it holds
that run's random draw and record.

| Argument | Default | Meaning |
| --- | --- | --- |
| `instance_id` | required | The task ID. Passed to predictors and policies that take `task_id` |
| `seed` | `None` | With a seed, the draw depends only on `(seed, instance_id)`. Use the same seed in every arm of an A/B test |
| `uniform` | `None` | The task's number from a balanced plan (`predictor/plugin_adapter.py`, `make_plan`), used instead of the draw and saved in the record. `swebench/run_modal.py --design balanced` passes it |
| `predictor`, `predictor_kwargs` | `shortstop.predictor.constant_predictor`, `{"p": 0.5}` | Dotted path to a factory, and its keyword arguments |
| `stop_policy`, `stop_policy_kwargs` | `shortstop_openhands.policies.never_stop`, `{}` | Same. `never_stop`, `constant(p)` and `tracking(kappa, floor)` are included |
| `agent_name` | `"openhands"` | The `agent` field of the steps handed to the predictor |
| `predictor_tokens` | `"logged"` | Token counts in the steps the predictor sees: the SDK's (`"logged"`) or characters / 4 (`"estimated"`), as the OpenHands training data counts them. Saved steps always keep the logged counts |

With the defaults nothing is ever stopped, so you can add the wrapper first and check that
your runs are unchanged.

A complete example that needs no API key, network or sandbox (it uses the SDK's scripted
test model):

```bash
python openhands_plugin/examples/scripted_run.py
```

### What happens when a run is stopped

Before each model call the plug-in asks the predictor for `f_{k-1}` and the policy for
`p_k`, and compares one uniform number per task with `p_1 * ... * p_k`. If the run is to
stop, the SDK's step is not called at all: no request is sent and no tokens are spent on
the stopped step. The conversation's status is set to `PAUSED`, which ends
`conversation.run()` normally and does not trigger the SDK's stop hooks. So a stopped run is
not `FINISHED` and not `ERROR`, and:

```python
from shortstop_openhands import exit_status, shortstop_record, run_steps

exit_status(conversation)       # "EarlyStopped", "Finished", "MaxIterationsReached", "Stuck", ...
shortstop_record(conversation)  # predictions, continue_probs, s, stopped_early, settings
run_steps(conversation)         # the steps in the shared format
```

Do not grade a stopped run. Its patch is unfinished, and the estimator does not use its
outcome.

A predictor or policy that raises, or returns a value outside `[0, 1]` (prediction) or
`(0, 1]` (continue probability), raises `PredictorError` before the model call.
`conversation.run()` re-raises it as the SDK's `ConversationRunError` with the
`PredictorError` as its cause; nothing is retried. Stop the batch and fix the predictor.

## What is recorded, and how to score it

`save_run` writes one JSON file per run with the steps, the exit status and the record. The
record has the same keys as the mini-swe-agent plug-in's:

```json
{"s": 3, "steps_run": 3, "stopped_early": true,
 "predictions": [0.5, 0.5, 0.5, 0.5], "continue_probs": [0.9, 0.9, 0.9, 0.9],
 "seed": 0, "agent_name": "openhands", "stop_policy": "...", "stop_policy_kwargs": {},
 "predictor": "...", "predictor_kwargs": {}}
```

There is one prediction and one continue probability per decision, including the decision
that said stop. `s = len(continue_probs) - stopped_early` is the number of steps to give the
estimator.

After grading the runs that were not stopped, convert the folder to the shared files:

```bash
python -m shortstop_openhands.convert --runs runs/ --report eval_report.json \
    --agent openhands-baseline --out data/openhands_live
```

The saved file also has `steps_estimated`: the same steps with token counts of characters / 4,
which is what a predictor given `predictor_tokens="estimated"` sees. `--tokens estimated`
converts those instead, for a replay through the OpenHands-trained models (runs saved before
this field existed are refused rather than silently converted with the wrong counts).

This writes `<agent>.jsonl` (one line per step, loadable with
`shortstop.load_trajectories`), `<agent>.stops.json` (each run's record plus its exit status)
and `<agent>.errors.json`, with the conventions of `tool_ab/convert.py`:

- A stopped run has `outcome` -1 on every line: not evaluated.
- The report is the SWE-bench harness report (`resolved_ids` and `unresolved_ids`) or a
  mapping `{task_id: {"resolved": bool}}`. A task the report did not score is left out, not
  counted as failed.
- A run that ended with anything other than the agent's own outcomes (`Finished`,
  `MaxIterationsReached`, `MaxBudgetReached`, `Stuck`, `LLMContextWindowExceedError`,
  `EarlyStopped`) is an infrastructure error: left out, listed in the errors file, and to be
  rerun. With a seed, the rerun draws the same number.

Then, for each task in `stops.json`:

```python
from shortstop import rr_estimate

s, f, p = record["s"], record["predictions"], record["continue_probs"]
values = f[: s + 1] if record["stopped_early"] else [*f[:s], outcome]   # outcome is 0 or 1
estimate = rr_estimate(values, p, s)
```

The mean of the estimates over tasks is the unbiased score.

## How steps are counted

One step is one model call whose reply reached the conversation, plus everything said back
before the next call. This matches the shared contract in the root README, with these
OpenHands details:

- A reply with several tool calls is one step. Its tool results are one observation.
- A reply with no tool call (a plain message, or an empty reply that the SDK answers with a
  nudge) is a step.
- A tool call the SDK rejects (unknown tool, invalid arguments) is still a step. The reply
  is in the history and the error is its observation.
- A call whose reply never reaches the history is not a step: a malformed function call
  (`FunctionCallValidationError`), a reply blocked by a content filter, or a call that
  raises. Step `k` is then asked for again and is **not** drawn again. The tokens of such a
  call are added to the step that follows, or to the last step if the run ended there.
- Retries inside the SDK's model client (rate limits, timeouts) happen inside one call and
  are invisible here: one decision, one step.
- A context condensation is not a step and is not drawn for. If the SDK decides to condense
  where step `k` would have been, the decision for step `k` is made just before the
  condensation and reused for the model call after it.
- In confirmation mode, the SDK's step that runs the approved tool calls makes no model call
  and no decision is taken for it.
- If the run ends during a step after its decision (the model call fails for good, for
  example the context window is exceeded with no condenser), the run has one more decision
  than steps and `s` counts it, as in the mini-swe-agent plug-in. A test shows the estimate
  would be biased otherwise.
- The SDK checks its iteration and budget limits after each step and ends the run there, so
  no decision is taken for a step the limits rule out. Note that
  `max_iteration_per_run` counts the SDK's iterations (condensations and malformed replies
  included), not steps.

`tokens_in` and `tokens_out` are the prompt and completion tokens the SDK logged for the
call (`TokenUsage`, matched to the step by response ID), read from the ledger the
conversation keeps for the agent's model. A call with no logged usage is estimated as
characters / 4.

### Step text

The learned predictor's features (`predictor/step_features.py`) read the action for a
` ```bash ` block and the observation for a `<returncode>` tag. Live steps are rendered the
way `predictor/convert_openhands.py` rendered the OpenHands training data:

| Tool call | Command in the ` ```bash ` block |
| --- | --- |
| `terminal` (`execute_bash`) `{command}` | the command |
| `file_editor` (`str_replace_editor`) `view` | `cat <path>` |
| `file_editor` `create` | `cat > <path> <<'EOF' ... EOF` |
| `file_editor` `str_replace`, `insert`, `undo_edit` | `str_replace <path>` |
| `finish` | `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` |
| anything else (`think`, task tracker, MCP tools, ...) | no command |

The action is the model's own text followed by the block. The observation is the text the
model was shown for each result. If it reports `exit code N`, it is prefixed with
`<returncode>N</returncode>`. Each result is cut to its first and last 3,000 characters.

## Using the learned predictor

`predictor/plugin_adapter.py` provides the learned predictor and the cost-aware policy as
the two callables this plug-in loads. Put `predictor/` on the import path and pass the same
settings you would give the mini-swe-agent plug-in (see "With Rishi's plug-in" in
`predictor/README.md`):

```python
agent = with_shortstop(
    agent, instance_id=task_id, seed=0, agent_name="openhands-baseline",
    predictor="plugin_adapter.predictor",
    predictor_kwargs={
        "runtime": "data/predictor/runtime/all",
        "tasks": task_ids,                      # every task of the batch, in run order
        "arm": "baseline",
        "log": "data/predictor/live/openhands-baseline.decisions.jsonl",
    },
    stop_policy="plugin_adapter.policy",        # no settings: it uses the predictor's session
)
```

```bash
PYTHONPATH=predictor python your_runner.py
```

For OpenHands runs, use the models trained on OpenHands runs ("An OpenHands-trained predictor"
in `predictor/README.md`): on logged OpenHands runs they cost 88 to 90% of full runs, where
the models above cost 111 to 126%. They were trained on token counts estimated as characters /
4, so let the predictor see the same:

```python
agent = with_shortstop(
    agent, instance_id=task_id, seed=0, agent_name="openhands-baseline",
    predictor="plugin_adapter.predictor",
    predictor_kwargs={"runtime": "data/predictor/runtime/openhands", "tasks": task_ids, ...},
    stop_policy="plugin_adapter.policy",
    predictor_tokens="estimated",               # characters / 4, as in the training data
)
```

It needs numpy, pandas, scipy, lightgbm and pyarrow, the model folder made by
`predictor/export.py runtime`, and the gold patch tables its `meta.json` lists
(`data/meta/swebench_verified.parquet`, plus `data/meta/swerebench_gold.parquet` for the
OpenHands-trained models). The factories are
called once per process for each distinct `(path, kwargs)`, so every task in the batch must
pass identical `predictor_kwargs`, and the callables are shared across threads.

Read these before relying on it:

- **The learned predictor was trained on mini-swe-agent runs on SWE-bench Verified.** On
  OpenHands runs the score is still exactly unbiased, because that holds for any predictor,
  good or bad. How many tokens it saves, and how much variance it adds, is unverified until
  the predictor is calibrated on OpenHands runs (`calibrate_from`) or retrained. A badly
  calibrated predictor costs variance, not correctness.
- **Designs.** By default each task's stop is drawn independently from its own uniform number
  (the `standard` design). The balanced design (the final recipe) deals the numbers across the
  batch: `swebench/run_modal.py --design balanced` plans the batch first and passes each run its
  number (`uniform=`), and the adapter answers from the same plan. Runs whose number is above
  their step-1 chance never start, so they get no sandbox. For tasks never run on the Modal
  account, `--build-images` first builds the sandbox images of the runs that start (minutes per
  task), without a sandbox or a model call, so the GPU server can stay off until they are ready.
- The adapter has not been run through this plug-in. The tests use a stand-in with the same
  call signatures and the same refusals (missing task ID, policy before predictor, repeated
  step).

## Known limits

- **Local conversations only.** The hook runs where the agent loop runs. With a remote
  workspace or agent server (`RemoteConversation`), the loop runs in the server process and
  this plug-in does not reach it. A benchmark setup that runs the loop inside the sandbox
  that way would need the plug-in installed in that image and a way to get the record out;
  neither is built.
- **A stopped run is marked by its status and the saved record, not by an event.** The
  status `PAUSED` is the SDK's status for a pause; nothing in the event log says that
  shortstop caused it. Use `exit_status()` or the saved file.
- **Resuming is not supported.** The draw and the record live in memory on the wrapped
  agent. A conversation restored from `persistence_dir` with a newly wrapped agent is
  refused at its next step ("N steps but 0 draws") instead of being scored wrongly. Rerun
  the task. Rewinding or forking a conversation is not supported either.
- **Only the main agent's model calls are gated and counted.** Calls made by a condenser, a
  critic, a security analyzer, `ask_agent`, title generation, or sub-agents started by a
  tool are not decisions and their tokens are not in `tokens_in`/`tokens_out`. If one of
  them uses the agent's own model object under the same usage ID, its tokens are added to
  the next step. Model fallbacks and `switch_llm` during a run are untested, and the token
  counts may fall back to the estimate.
- **`ACPAgent` is not supported.** `with_shortstop` takes `openhands.sdk.Agent`.
- **Sending a user message to a stopped conversation and running it again does nothing**:
  a stopped run stays stopped.
- The SDK imports litellm, which downloads its price list on import unless
  `LITELLM_LOCAL_MODEL_COST_MAP=True` is set. The tests set it and block all connections.

## What is and is not tested

```bash
python -m pytest openhands_plugin/tests -q
```

Tested offline (74 tests with the pinned SDK, lightgbm and the runtime models; 50 run and the
rest are skipped without the SDK):

- The controller alone: full runs under never-stop, stops at exactly the step the seeded
  uniform gives, one draw per step when asked repeatedly, the limit rule, a run that ends
  during a step, error handling, the record's keys, and a Monte Carlo check that the mean
  estimate over 6,000 seeds is within 4 standard errors of the true outcome for runs that
  finish and runs that end during a step.
- Through the SDK's real `Conversation.run()` and `arun()` loops with the SDK's scripted
  `TestLLM`: the same properties, that no model call is made for a stopped step, malformed
  replies, a model error mid-run, the iteration limit, confirmation mode, saving and
  converting, and one run with the real terminal and file editor tools on the local machine
  to check the step text.
- That `predictor/step_features.py` computes the expected features from rendered steps.
- The real `predictor/plugin_adapter.py` with its trained models
  (`tests/test_oh_learned_predictor.py`; needs `predictor/export.py runtime`). A six-step run
  with the real terminal and file editor tools on a SWE-bench Verified task ID gets, at every
  step, the same prediction and reach probability as `runtime.py`'s `standard` design computes
  for the same steps and draw, and the same estimate. The prediction moves during the run
  (0.90 before step 1, 0.70 before step 6 in this script), and a run stopped by the learned
  rule stops at the step where the runtime stops it, with no model call for that step.

Checked once by hand with a real model (`examples/local_model_check.py`, a local
`llama3.2` through Ollama, toy one-file tasks): a full run, a run stopped by the learned rule
before its first step and a run under a constant continue probability all passed the
script's checks (one model call per step, none for a stopped run, token counts from the
model's own usage: 2,048 prompt and 447 completion tokens, and records equal to the adapter's
decision log). That run had a single step, because Ollama's default 2,048-token context cut
the prompt; with a 16,384-token context the first call did not return within 19 minutes on
an 8 GB laptop, so multi-step runs with a real model were left to a hosted endpoint (below).

Run live with a hosted model: Qwen3-Coder-30B served by vLLM, on SWE-bench Verified tasks 0–300
of `tool_ab/configs/tasks.txt`, through `swebench/run_modal.py`, which runs the agent loop inside
each task's Modal sandbox. Full runs and eight early-stopped runs with the learned predictor
(three on tasks 0–100 on Nov 29, five on tasks 100–300 in PR #10); every early-stopped run's 95%
interval contained the full-run resolve rate. Details: `predictor/results/live_openhands_verified.md`
and section G of `predictor/EXPERIMENTS.md`. `predictor/live_monitor.py report` scores these
runs ("Live runs on SWE-bench Verified" in `predictor/README.md`). The runner also takes
SWE-rebench tasks (`--dataset nebius/SWE-rebench`), each in its own image.

Not tested:

- A Docker sandbox or the OpenHands benchmarks harness; our runner uses Modal sandboxes.
- Live early stopping on tasks outside SWE-bench Verified. An offline replay of logged
  OpenHands runs of other tasks (`predictor/openhands_check.py`; see "A third check" in
  `predictor/README.md`) found that the predictor trained on mini-swe-agent runs does not
  transfer there: early stopping needs 111 to 126% of full-run compute, with valid intervals.
  The OpenHands-trained models (`predictor/fetch_models.py --models openhands`) need 88 to 90%.
- Condensers, critics, MCP tools, sub-agents, model fallbacks, several conversations in
  parallel threads.

## Layout

| Path | What |
| --- | --- |
| `shortstop_openhands/controller.py` | `StopController`: the draw, the decision, the record. No OpenHands import |
| `shortstop_openhands/policies.py` | `never_stop`, `constant`, `tracking`; loading by dotted path |
| `shortstop_openhands/steps.py` | Model calls and results to shared-format steps |
| `shortstop_openhands/status.py` | Which endings are the agent's own |
| `shortstop_openhands/agent.py` | The OpenHands hook: `StoppingAgent`, `with_shortstop`, `save_run` |
| `shortstop_openhands/convert.py` | Saved runs to `<agent>.jsonl`, `.stops.json`, `.errors.json` |
| `swebench/run_modal.py`, `swebench/run_task.py` | Live runs on SWE-bench Verified or SWE-rebench tasks in Modal sandboxes, in full or with early stopping |

`controller.py`, `policies.py` and the conventions in `steps.py` and `convert.py` repeat
small pieces of `tool_ab/shortstop_plugin` and `tool_ab/convert.py` instead of importing
them, because importing that package imports mini-swe-agent. If the decision rule changes
there, change it here too; `tests/test_oh_controller.py` pins the shared behaviour (the
draw `random.Random(f"{seed}:{instance_id}").random()`, the record keys, the `s` rule).

To use the controller with another harness, call `StopController.decide(steps)` before every
model call and stop the run when it returns `False`; `record(steps_run)` gives the record.
