# shortstop

Unbiased randomized truncation for cost-efficient agent evaluation and tool A/B testing.

Early-stopped agent evaluations give wrong confidence intervals. This project stops runs early with a randomized ("Russian roulette") rule and reweights what was observed, so the score estimate stays exactly unbiased whatever the quality of the step predictor.

## Setup

```bash
git clone https://github.com/vedanti02/shortstop.git && cd shortstop
python3 -m venv .venv && source .venv/bin/activate
pip install -U pip
pip install -e ".[dev]"
pytest
```

Extras: `pip install -e ".[dev,predictor]"` adds what the learned predictor needs (LightGBM, SciPy, PyArrow, `huggingface_hub`; on macOS, run `brew install libomp` first). The plug-ins have their own setup in `tool_ab/README.md` and `openhands_plugin/README.md`.

## Results

All numbers are for SWE-bench Verified; each folder's README has the commands and the caveats.

- **Deterministic early stopping gives wrong intervals.** Stopping at a prediction below 0.05 or
  above 0.95 uses 60% of the compute, and its 95% interval covers the true rate 88.2% of the
  time on average and 0.3% for the worst agent. It also puts 18 of 109 close agent pairs in
  the wrong order ([coverage/README.md](coverage/README.md)).
- **Randomized stopping keeps the interval valid.** Coverage is 94.8 to 95.2%, and an interval
  as narrow as full runs give costs 43.4% (`balanced` design) or 48.9% (`standard`) of
  full-run compute. Task subsampling costs 100%.
- **Against methods from the literature**, `balanced` is the cheapest valid method and
  `standard` ties with stratified PPI++ (49.7%); PPI++ is safer for an agent the predictor
  misjudges ([comparison](coverage/README.md#comparison-with-methods-from-the-literature)).
- **Live tool A/B test** (mini-swe-agent, Qwen3-Coder-30B, 100 tasks, four arms): every arm's
  interval contains its full-run rate for 7 to 10% of the tokens, but no tool change is
  detectable at that precision; the full runs found one change worse by 13 points
  ([tool_ab/README.md](tool_ab/README.md)).
- **OpenHands**: on Verified tasks the same predictor needs 44 to 50% of full-run compute; on
  other tasks it does not transfer (111 to 126%) and a predictor trained on OpenHands runs
  needs 88 to 90% ([predictor/README.md](predictor/README.md)).
- **The final recipe** (Dec 12): the `balanced` design with a scaled floor on its variance, and
  from 200 tasks a shift fitted after the batch. On Verified its interval covers 95.8% on
  average and at least 94.7% for every agent, at 43.4% of full-run compute (500 tasks), and no
  agent needs more than 0.59 times its full runs. Coverage holds on a temporal split and on
  SWE-rebench ([predictor/results/final_recipe.md](predictor/results/final_recipe.md)).
- **Against the strongest fair baselines**, calibrated the same way, stopping inside a run is
  2.5 to 6% cheaper than stratified active PPI; PPI++ looks as cheap only because its interval
  is too narrow. On Terminal-Bench 2.0 our estimator ties the best step-0 design and is more
  accurate than IRT fill-in across scaffolds from about 10% of the tokens
  ([terminal_bench/RESULTS.md](terminal_bench/RESULTS.md)).
- **The final recipe live**: OpenHands with Qwen3-Coder on 100 and 200 Verified tasks, three
  plans each. All six intervals contain the full-run rate, at about 60% of full-run compute for
  equal precision ([live_recipe.md](predictor/results/live_recipe.md),
  [live_recipe_200.md](predictor/results/live_recipe_200.md)).

A plain-language guide to every experiment, with its question, result and write-up, is
[predictor/EXPERIMENTS.md](predictor/EXPERIMENTS.md).

![Coverage and compute for a fixed interval width](coverage/results/headline_loao_lgbm.png)

## Layout

| Path | Owner | What is here |
| --- | --- | --- |
| `src/shortstop/` | shared | Trajectory format, predictor interface, reference estimator |
| `coverage/` | Vedanti | The finding, the stopping policy and its proofs ([THEORY.md](coverage/THEORY.md)), baselines and the literature comparison |
| `predictor/` | Deepika | The LightGBM step predictor, the runtime designs, the `balanced` proof ([THEORY_BALANCED.md](predictor/THEORY_BALANCED.md)), live monitoring |
| `tool_ab/` | Rishi | The mini-swe-agent plug-in, the Modal pipeline and the tool A/B runs |
| `openhands_plugin/` | Vedanti | The same continue-or-stop hook for the OpenHands agent SDK |
| `data/` | everyone | Local trajectories and outputs. Not committed |
| `tests/` | shared | Tests for the estimator, policies, runtime and baselines |

## Shared contract

**Trajectory format.** One JSON line per step:

```json
{"task_id": "django__django-11099", "agent": "mini-swe-agent", "step": 1, "tokens_in": 1840, "tokens_out": 212, "action": "...", "observation": "...", "outcome": 1}
```

`step` starts at 1. `outcome` is the run's final result (0 or 1), repeated on every line. Load with `shortstop.load_trajectories(path)`.

**Predictor interface.** A function that takes a trajectory prefix (the list of steps so far, empty before step 1) and returns a success probability between 0 and 1. See `shortstop.Predictor`.

**Estimator.** With predictions `f_0 ... f_{T-1}`, final outcome `f_T = Y`, and continue probability `p_k > 0` before step `k`, a run stopped after step `s` is scored as

```
Y_hat = f_0 + sum_{k=1..s} (f_k - f_{k-1}) / (p_1 * ... * p_k)
```

A reference implementation is in `src/shortstop/estimator.py`.

## Licence

MIT. See [LICENSE](LICENSE).
