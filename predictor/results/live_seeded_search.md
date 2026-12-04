# A live seeded evaluation on new tasks (Dec 3, 2026)

The first live run with a predictor that never trained on the tasks it scores: early stopping on a
benchmark seeded only by three scout agents (see [../NEW_TASKS.md](../NEW_TASKS.md)).

## Setup

- **Agent:** Rishi's `search` arm, Qwen3-Coder-30B-A3B (FP8) with mini-swe-agent 2.4.6. It ran
  with the stopping rule in the loop (`tool_ab/run_arm.py --stop`, standard design, 16 workers).
  The model was served by vLLM on one L40S on Modal (`tool_ab/serving/serve_qwen.py`).
- **Tasks:** 0–100 of `tool_ab/configs/tasks.txt`.
- **Predictor:** `data/predictor/runtime/seeded_scouts3`, built by `predictor/seeded_runtime.py`:
  - It trained on the 37 Verified agents' runs of the other 400 tasks only. The scouts' own runs
    were left out.
  - The only thing it knows about the 100 tasks is how often three scouts solved each one: gpt-5,
    gpt-5-mini and gpt-5.2, the cheapest competent agents in tokens.
  - It was calibrated with one logit shift (−1.27) from the baseline arm's earlier full runs
    (`--calibrate-from tool_ab/calibration/qwen-baseline.json`). That shift is the only thing it
    learned about this agent.
- **Truth:** the search arm's full runs of Nov 23 (`data/tool_ab/qwen-search.jsonl`), 0.343
  resolved.

## Result (`predictor/live_monitor.py report`)

| Arm | Tasks | Score (95% interval) | Started | Stopped early | Tokens | True rate | Share of full-run tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| search | 100 | 0.344 (0.139 to 0.549) | 15 | 91 | 4.58M | 0.343 (covered) | 6.1% |

- **Endings:** 91 runs were stopped early and 8 submitted.
  - One run hit the model's context window; that counts as an ordinary failed run.
  - One run lost its sandbox connection and was rerun with `--retry-errors`.
  - The 9 finished runs were graded by `tool_ab/evaluate.py`, and 4 resolved.
- **Checks:** every stop record passes the monitor's checks. Decisions took 3.7 ms (median).
- **For comparison,** the same arm with the known-task runtime (`runtime/all`, in the README's live
  tool A/B table) gave 0.214 (0.022 to 0.406) with 6.6% of the full-run tokens. That run also
  covered the truth.
- **Offline replay:** replaying the five Qwen full runs through this runtime (calibrated) costs
  62.5% of full-run compute, against 58.2% for `runtime/all` (`results/seeded_runtime_summary.csv`).

One live run is one draw. It shows that the seeded pipeline runs end to end and that its interval
behaves like the known-task one; it does not measure compute on its own.

## Repeat

```bash
python -I predictor/seeded_runtime.py build      # -> data/predictor/runtime/seeded_scouts3
python tool_ab/run_arm.py --arm search --slice 0:100 -w 16 --stop \
    --runtime data/predictor/runtime/seeded_scouts3 --calibrate-from tool_ab/calibration/qwen-baseline.json \
    -o data/seeded_demo/runs/search
python -I tool_ab/evaluate.py --preds data/seeded_demo/runs/search/preds.json --run-id seeded_search \
    --out data/seeded_demo/eval -w 9
python tool_ab/convert.py --arm search --report data/seeded_demo/eval/seeded_search.json \
    --runs data/seeded_demo/runs/search --out data/seeded_demo
python -I predictor/live_monitor.py report --data data/seeded_demo --arms search --truth data/tool_ab \
    --logs data/seeded_demo/live
```

The live run, the model server and grading cost under $5 on Modal.
