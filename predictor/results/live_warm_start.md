# Live warm-started runs on new tasks (Dec 4, 2026)

Four more live runs with early stopping in the loop, on the same 100 tasks as the first seeded
run ([live_seeded_search.md](live_seeded_search.md)). The predictor never trained on these tasks.
Everything it knows about them is a warm start: how earlier runs did on each task.

- **Two more seeds of the scout-seeded run.** The same runtime as Dec 3 (`seeded_scouts3`: three
  scout agents' results on each task), with new stop draws. This shows how much one live result
  moves from draw to draw.
- **Two A/B runs warm-started by the agent's own earlier run.** The runtime
  `seeded_baseline` (`predictor/seeded_baseline_runtime.py`) knows only the baseline arm's result
  on each task from its full run of Nov 23. This is Vedanti's warm start with one earlier run of the
  same agent (NEW_TASKS.md section 15), the situation of an A/B test once its baseline arm has run.
  Two variant arms were run against it: search and compressed output.

## Setup

- **Agent:** Qwen3-Coder-30B-A3B (FP8, vLLM on one L40S on Modal) with mini-swe-agent 2.4.6, Rishi's
  harness (`tool_ab/run_arm.py --stop`, standard design, 16 workers), tasks 0–100 of
  `tool_ab/configs/tasks.txt`.
- **Calibration:** one logit shift from the baseline arm's earlier full runs
  (`--calibrate-from tool_ab/calibration/qwen-baseline.json`), as on Dec 3.
- **Truth:** each arm's full runs of Nov 23 (`data/tool_ab/qwen-<arm>.jsonl`). Search resolved 0.343
  and compressed 0.320. A new run of an arm is a new draw of its luck, so the truth is that arm's
  earlier resolve rate.
- **Stop draws:** `agent.seed` 1 and 2 for the scout seeds. The A/B arms share seed 0, so they draw
  the same uniform for each task, as an A/B test should.

## Results (`predictor/live_monitor.py report`)

| Run | Runtime (warm start) | Score (95% interval) | Started | Stopped early | Tokens | True rate | Share of full-run tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| scouts, seed 0 (Dec 3) | 3 scouts | 0.344 (0.139 to 0.549) | 15 | 91 | 4.58M | 0.343 (covered) | 6.1% |
| scouts, seed 1 | 3 scouts | 0.333 (0.057 to 0.609) | 23 | 84 | 8.96M | 0.343 (covered) | 11.9% |
| scouts, seed 2 | 3 scouts | 0.608 (0.189 to 1.028) | 13 | 91 | 4.73M | 0.343 (covered) | 6.3% |
| **A/B: search** | the baseline arm's earlier run | **0.364 (0.141 to 0.588)** | 16 | 89 | 8.76M | 0.343 (covered) | 11.6% |
| **A/B: compressed** | the baseline arm's earlier run | **0.260 (0.065 to 0.456)** | 16 | 90 | 5.11M | 0.320 (covered) | 7.8% |

"Started" counts runs that went past the first stopping decision. "Stopped early" counts runs the
stopping rule ended.

- **Every interval covers the arm's earlier resolve rate.** All five runs used 6–12% of the full
  runs' tokens. Every stop record passes the monitor's checks.
- **Endings.**
  - Scouts, seed 1: 84 stopped early and 16 submitted. Seed 2: 91 and 9.
  - A/B search: 89 stopped early, 10 submitted, and 1 hit the context window (an ordinary failed
    run).
  - A/B compressed: 90 stopped early, 9 submitted, and 1 hit the context window.
- **Why seed 2 is high: one surprise.** The predictor gave `sympy__sympy-23950` a 2% chance,
  because all three scouts failed it. The run continued at the 5% floor and then resolved, so its
  increment counts about 20 times (estimate +19.6). That one task adds 0.20 to the score; without
  the two largest contributions the score is 0.48. Seed 1's largest terms are the opposite case:
  runs predicted at 0.65 that continued at about 10% and failed (−7.5 and −6.1). This is how an
  unbiased estimator pays for being cheap. A weight cap, a higher floor or the balanced design would
  make single runs steadier (README, "Most promising methods to adopt").
- **The A/B intervals are tighter.** Their half-widths are 0.22 and 0.20, against 0.21, 0.28 and
  0.42 for the scout seeds, at similar token use. The offline replay predicts this.
  - Replayed through `seeded_baseline`, the Qwen variant runs need 59.7% of full-run compute, with
    search at 52.4% and compressed at 55.0%. Coverage is 94.7% and the step-0 AUC is 0.86.
  - The scout-seeded runtime needs 67.3%, and runtime/all with all 37 agents' rates needs 63.0%
    (`results/seeded_baseline_runtime_summary.csv`).
- **100 tasks cannot rank the two arms.** The true gap between search and compressed (0.343 against
  0.320) is a tenth of the interval width. A ranking needs more tasks or a paired comparison of the
  two arms on each task.

## The Modal outage on Dec 4, and the fix

The compressed run first started at 12:38 local time. Every one of its sandboxes failed with
`Runtime did not start within 600 s`: 48 of 48 tasks attempted, before the agent's first step.

- **Cause.** Inside each sandbox the swe-rex server is installed fresh with `pipx run swe-rex`.
  opentelemetry-api 1.46.0 was released on PyPI at 17:20 UTC that day and made `get_logger`'s
  arguments keyword-only. fastapi 0.162.5, the newest fastapi pip installs on the Python 3.10 task
  images, calls it positionally, so the server answered every request with HTTP 500.
- **What still worked.** A trivial sandbox started in 2 s. A task image without swe-rex started
  in 2 s, and swe-rex itself installed in 8 s.
- **Fix.** `predictor/run_arm_pinned.py` runs `tool_ab/run_arm.py` unchanged, with
  `opentelemetry-api<1.46` pinned for that install. The compressed run was rerun with it at 14:00.
  All 100 tasks ran, with no more timeouts.
- **Unaffected runs.** The runs before 12:38 had no start-up failures: both scout seeds and the
  search run.
- **Lasting fix.** It belongs in the harness (tool_ab). Anyone launching the harness on Modal before
  fastapi or opentelemetry ship a compatible release will see the same timeouts.

The four runs, the model server, grading and the failed sandboxes cost a few dollars of Modal
credits.

## Reproduce

```bash
python -I predictor/seeded_baseline_runtime.py build && python -I predictor/seeded_baseline_runtime.py check
# scout seeds 1 and 2 (seed 0 is results/live_seeded_search.md)
python predictor/run_arm_pinned.py --arm search --slice 0:100 -w 16 --stop \
    --runtime data/predictor/runtime/seeded_scouts3 --calibrate-from tool_ab/calibration/qwen-baseline.json \
    -c agent.seed=1 -o data/live_warm/scouts_s1/runs/search
# A/B arms warm-started by the baseline arm's run (seed 0, shared)
python predictor/run_arm_pinned.py --arm search --slice 0:100 -w 16 --stop \
    --runtime data/predictor/runtime/seeded_baseline --calibrate-from tool_ab/calibration/qwen-baseline.json \
    -c agent.seed=0 -o data/live_warm/ab_search/runs/search
# then, for each run: rerun infrastructure errors, grade, convert and report
python predictor/run_arm_pinned.py <same arguments> --retry-errors
python -I tool_ab/evaluate.py --preds data/live_warm/<run>/runs/<arm>/preds.json --run-id <run> \
    --out data/live_warm/<run>/eval -w 9
python tool_ab/convert.py --arm <arm> --report data/live_warm/<run>/eval/<run>.json \
    --runs data/live_warm/<run>/runs/<arm> --out data/live_warm/<run>
python -I predictor/live_monitor.py report --data data/live_warm/<run> --arms <arm> --truth data/tool_ab \
    --logs data/live_warm/<run>/live
```

The run data (`data/live_warm/`) is not in the repository.
