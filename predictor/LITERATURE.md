# Let IRT Guess, Let Randomization Certify

> A literature review compiled on 4 December 2026 for this project, from about 65 sources found by
> AI-assisted search: papers, preprints, OpenReview pages and technical blogs. Most 2026 sources are
> preprints, and their numbers are as the authors report them. Statements marked "not from a source"
> are our own arithmetic. "The project" means this repository's randomized-truncation estimator.
>
> Two notes since it was written. First, the two-stage design proposed near the end (sample tasks with
> known probabilities, then truncate the runs) is already the project's design: the chance that a run
> starts at all is its step-0 stopping probability, and Vedanti's `predictor/baselines.py` (PR #10) measures
> what stopping inside the run adds to that (about 5%). Second, sections 16 and 17 of
> [NEW_TASKS.md](NEW_TASKS.md) test two of its suggestions: the agent's ability learned during the
> batch, and IRT against the plain solve rate. [EXPERIMENTS.md](EXPERIMENTS.md) is a plain-language
> guide to all the experiments.

IRT-based difficulty estimation takes a table of which past test-takers passed which items and turns it into a difficulty score for every item and an ability score for every test-taker, all on one shared scale. tinyBenchmarks uses this to run a new LLM on about 100 curated items and let the IRT model guess the rest. It gets within roughly 2 points of the full score but gives no confidence intervals ([Polo et al. 2024](https://arxiv.org/html/2402.14992)). The 2024–2026 literature splits that recipe into two halves. The difficulty half holds up: IRT fitted on other agents' outcomes predicts coding-agent results at AUC 0.92–0.95, against 0.76–0.84 for task features ([Ge et al. 2026](https://arxiv.org/html/2604.00594v2)). The fill-in half does not. Model-based estimates add variance and gain little over random sampling once a few hundred items are run. When the new model is stronger than every calibration model, they do worse than random sampling ([Zhang, Dorner & Hardt 2025](https://arxiv.org/html/2506.07673v1)). TITRATE, the closest ICLR 2027 submission, combines a regularized 2PL with adaptive task selection and a calibrated stopping rule, and it gets within ±4 points using about a fifth of SWE-bench's tasks. But its coverage drops to 82–88% for later or stronger agents, its randomized fix roughly doubles the number of tasks, and it never cuts a run short ([TITRATE](https://openreview.net/pdf?id=omnX6mksBA)). The project's estimator is the design-based twin of tinyBenchmarks. The same kind of prediction becomes the first guess f0, and random truncation with 1/P_k weights corrects it, so a wrong IRT model costs variance, never bias. Each project finding has a published counterpart, and the estimator's variance formula explains the pattern. On coding agents, signals from inside a run stay near chance until late, so the step-0 guess has to carry the savings, and only other agents' results make that guess sharp. The Spearman of 0.999 between Rasch difficulty and solve rate follows mathematically from a complete response matrix. IRT's remaining value is therefore in three places: calibrated per-agent probabilities, starting estimates for new tasks and agents, and choosing truncation probabilities. Ranking tasks better is not one of them. No paper or ICLR 2027 submission reviewed here combines random within-run truncation with inverse-probability reweighting for agents.

## IRT reads difficulty and skill off a pass/fail table

Item response theory (IRT) comes from educational testing. Its core idea: put every test-taker and every question on one ruler, so the chance of a correct answer depends only on how far the test-taker's ability sits above or below the question's difficulty. Think of a chess rating system that rates puzzles as well as players. The simplest version is the **Rasch, or one-parameter (1PL), model**. A test-taker whose ability θ equals an item's difficulty b succeeds half the time, and each step of ability above b multiplies the odds of success by the same factor. The **2PL** gives each item a discrimination a, the steepness of that curve. It measures how sharply the item separates test-takers just above its difficulty from those just below. The **3PL and 4PL** add a guessing floor and a success ceiling ([Wikipedia](https://en.wikipedia.org/wiki/Item_response_theory)). NLP researchers call the ceiling "feasibility" and link it to annotation errors that cap everyone's success ([Rodriguez et al. 2021](https://aclanthology.org/2021.acl-long.346.pdf)). On a coding benchmark, θ is an agent's skill and b is the skill level at which an agent solves the task half the time. A broken test shows up as a low ceiling.

The parameters are learned from a matrix of past responses; this step is called calibration. In AI evaluation, models stand in for students as an "artificial crowd". Item parameters learned from neural models correlate "medium to large" with those learned from humans ([Lalor, Wu & Yu 2019](https://aclanthology.org/D19-1434/)). Once the items are calibrated, a new test-taker's ability can be estimated from any subset of them, with a standard error of 1/√(summed item information) ([ATLAS](https://arxiv.org/html/2511.04689v3)). Under the 2PL an item's information is a²·p(1−p). It peaks on items the test-taker passes about half the time, so adaptive tests pick items with "high discrimination" and "difficulty close to the current ability estimate" ([Zhuang et al. 2023](https://arxiv.org/abs/2306.10512v1)). Averaging the predicted pass probabilities over every item turns the ability back into an expected full-benchmark score. That is how IRT turns a partial evaluation into a benchmark estimate.

How many test-takers there are limits how rich a model the data can support. Human-testing rules of thumb call for several hundred respondents to fit a 1PL or 2PL, and several thousand for a 3PL or 4PL ([Feuerstahler 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6023095)). Pools of LLMs rarely clear that bar. With 172 LMs on 22 HELM datasets, 2PL and 3PL "do not outperform the Rasch model" ([Truong et al. 2025](https://arxiv.org/pdf/2503.13335)). With 134 models on eight safety benchmarks, BIC "never prefers a model richer than the 2PL" ([Fonseca Rivera et al. 2026](https://arxiv.org/abs/2608.05086)). Truong et al. also report a telling comparison. Knowing only each question's mean score gives a test AUC of **0.79**, while knowing only each model's average gives **0.60**. They credit difficulty with most of IRT's predictive power because questions outnumber test-takers by about three orders of magnitude ([Truong et al. 2025](https://arxiv.org/abs/2503.13335)). IRT is also useful for finding bad items. Negative discrimination flags mislabeled items ([Rodriguez et al. 2021](https://aclanthology.org/2021.acl-long.346.pdf)), and an IRT-based indicator finds mislabels at 95% precision among its 200 top-flagged examples across seven benchmarks ([Land & Bikel 2026](https://arxiv.org/abs/2605.30504)).

Coding agents got their own IRT literature in 2026, mostly as preprints.

- **Bulut** fit 166 public SWE-bench Verified runs on all 500 tasks ([Bulut 2026](https://arxiv.org/html/2611.41619v1)). He found:
  - **27 tasks that no run solved**;
  - a 2PL that beats Rasch on AIC (50,663 vs 53,181), with median discrimination 2.3;
  - ability variance split **53% model, 38% scaffold and 9% the particular model–scaffold pairing**;
  - an adaptive test whose 25-task ability estimate correlates at r = .98 with the full-benchmark one.
- **Agent Psychometrics** (COLM 2026) predicts held-out outcomes on Verified at AUC **0.945 with IRT fitted on responses, 0.841 with task features and 0.718 with agent ability alone** ([Ge et al. 2026](https://proceedings.colm.cc/paper_files/paper/2026/file/3b36fee06b8c4d66314122998a2f8ac0-Paper-Conference.pdf)). By adding an LLM ability to a scaffold ability, it predicts LLM–scaffold pairings it has never seen at 0.930.
- **PTA-IRT** is a 4PL informed by LLM summaries of past trajectories. It recovers SWE-bench rankings from 10% of tasks at Kendall τ 0.84–0.96 ([Duan et al. 2026](https://arxiv.org/html/2609.01603)).
- **BRIDGE** finds that a learned 2PL difficulty is linear in log human completion time, which makes human time a usable stand-in for difficulty ([Liu et al. 2026](https://arxiv.org/abs/2602.07267)).
- **The simplest signal works almost as well.** The share of 16 other models that fail an issue predicts a run's failure at pooled AUROC **0.924**, and trajectory features add nothing on top (−0.001) ([Shi & Assunção 2026](https://arxiv.org/html/2611.08285v1)).

One caution applies to all of these numbers: many of Verified's hardest tasks are broken rather than hard.

- **OpenAI's audit.** OpenAI audited the 138 tasks o3 did not reliably solve and found material test or specification flaws in **59.4%** of them. It stopped reporting the benchmark, also citing contamination ([OpenAI 2026](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/)).
- **Epoch's review.** Epoch looked at the 85 tasks that no top-five system solved, reviewed 40 of them, and judged 14 invalid ([Epoch AI 2025](https://epoch.ai/blog/what-skills-does-swe-bench-verified-evaluate)).

In IRT terms these are low-ceiling items, and any difficulty estimate borrowed from other agents inherits them.

## tinyBenchmarks runs 100 items and lets IRT guess the rest

tinyBenchmarks (Maia Polo et al., ICML 2024) turns IRT into a short-form exam. It fits a multidimensional 2PL on roughly 300 previously evaluated LLMs (75% of 395 Open LLM Leaderboard models) and describes each item by its fitted parameters. It then clusters the items and keeps the one nearest each cluster centre as an "anchor", weighted by its cluster's size. That gives about **100 anchors per scenario**. A new model answers only the anchors, and its score is reported three ways ([Polo et al. 2024](https://arxiv.org/html/2402.14992)):

- **Weighted anchor average:** the cluster-weighted mean of the anchor results.
- **p-IRT:** observed anchors count as observed, and every unseen item is filled in with its IRT-predicted pass probability at the new model's fitted ability.
- **gp-IRT:** a blend of the two, weighted by an estimate of the IRT model's bias.

The paper reports error "within about 2% on average" and a **140× cost cut on MMLU** (14,000 items down to 100). The authors released seven 100-item datasets and a Python package ([tinyBenchmarks GitHub](https://github.com/felipemaiapolo/tinyBenchmarks)). The IRT step itself adds only a modest gain that depends on the benchmark. In the README it lowers MMLU error from 2.4 to 1.6 points, leaves GSM8K about where it was, and makes HellaSwag and AlpacaEval slightly worse ([tinyBenchmarks GitHub](https://github.com/felipemaiapolo/tinyBenchmarks)).

The authors are open about what the method lacks ([Polo et al. 2024](https://arxiv.org/html/2402.14992)):

- It reports **no confidence intervals**.
- Its only theory is a consistency result that requires a correctly specified IRT model. Under misspecification, the bias "does not vanish with sample size".
- They name severe distribution shift as the main limitation and advise refreshing the anchors and parameters periodically.

The p-IRT formula shows what is at stake. Its weight on observed outcomes equals the fraction of items observed. A run of 50 out of 500 SWE-bench Verified tasks would therefore take nine-tenths of its estimate from model predictions (arithmetic on the paper's formula).

Follow-up methods use the same recipe and do better mainly by adding resources agents lack:

- **metabench** used more than 5,000 LLMs to distill 858 of 28,632 items at 1.24% RMSE per benchmark ([Kipnis et al. 2024](https://arxiv.org/html/2407.12844v2)).
- **DISCO** used the models' output probabilities to reach 1.07 points of MMLU error at 100 items. The best tinyBenchmarks variant scored 2.08 and random items 3.45 ([Rubinstein et al. 2025](https://arxiv.org/html/2510.07959v2)).
- **Fluid Benchmarking** separated the two ingredients cleanly. Mapping results into IRT ability "increases validity, while dynamic item selection reduces variance" ([Hofmann et al. 2025](https://arxiv.org/html/2509.11106)).

Independent evaluations are less flattering.

- **Madaan et al.** found that tinyBenchmarks' IRT estimators raised seed variance on every benchmark tested, for example from 0.21 to 2.06–2.42 on HellaSwag. On ARC-C they flipped about 12% of model pairs and overestimated the mean by about seven points ([Madaan et al. 2024](https://arxiv.org/html/2406.10229)).
- **Yauney et al.** (ICLR 2026 oral) found random sampling competitive with every micro-benchmarking method at about 250 examples. They concluded that "more examples help more than more source models" ([Yauney et al. 2025](https://arxiv.org/html/2510.08730v2)).
- **Zhang, Dorner and Hardt** ran the most systematic test, comparing 11 methods on 19 benchmarks. It isolates the failure mode that matters most for new agents: targets stronger than every calibration ("source") model.

| Estimator, 50 items observed | Error vs random sampling, targets similar to the source models | Error vs random sampling, targets stronger than all source models |
|---|---|---|
| P-IRT (tinyBenchmarks) | −25.0% | **+16.1%** |
| GP-IRT (tinyBenchmarks) | −29.9% | **+5.1%** |
| Anchor-Points-Weighted | +4.4% | +22.4% |
| AIPW (random sample plus a correction built from other models' scores) | −30.4% | **−12.6%** |

Only AIPW, the estimator that corrects model predictions with a random sample, beat random sampling against the stronger targets, and it did so on 18 of 19 benchmarks. Given twice the data, plain random sampling beat every method. The authors conclude that benchmark prediction "fails just when it is most needed: at the evaluation frontier" ([Zhang, Dorner & Hardt 2025](https://arxiv.org/html/2506.07673v1)).

Agent benchmarks borrowed these ideas in 2026. Again, rankings carried over much better than absolute scores did.

- **Mid-range subsets.** Keeping only tasks with a 30–70% historical pass rate cut 44–70% of tasks. The subset's ranking matched the full ranking at Spearman 0.91, versus 0.82 for random subsets (worst case 0.54) and 0.64 for the hardest tasks. Yet absolute-score R² fell to 0.50–0.65 when whole scaffolds were held out ([Ndzomga 2026](https://arxiv.org/html/2603.23749v1)).
- **2PL on SWE-bench Verified.** At five random tasks, a 2PL roughly halves a raw mean's error, from 17.5 to 8.8 points ([Johnson, Helm et al. 2026](https://arxiv.org/html/2611.06803v1)).
- **Model-based estimators at a 10% budget.** These reach about 1.9 points of error, against 5.5 for a uniform random mean and 3.3 for difficulty-stratified selection ([HSPR, Chen et al. 2026](https://arxiv.org/html/2610.24611v2)).

Those 2-point figures come from random cross-validation over public submissions, so the test agents resemble the calibration agents, and none comes with validated intervals. Under strict decision targets, one replay study found that SWE-bench Verified needed 90% of its tasks ([Huang 2026](https://arxiv.org/abs/2607.12338)).

## TITRATE reaches ±4 points on a fifth of SWE-bench, in distribution

TITRATE (ICLR 2027 submission 15900, anonymous, posted 13 September and revised 18 November 2026) is the most complete attempt to make IRT compression work for agents ([OpenReview forum](https://openreview.net/forum?id=omnX6mksBA)). It works in five steps ([TITRATE PDF](https://openreview.net/pdf?id=omnX6mksBA)):

1. **Fit a 2PL on historical agents, but pull every discrimination toward 1.** It penalizes (a−1)² and clips a to [0.4, 2.5]. The reason: with few agents, a task can separate them by chance. Fisher-information selection grows with a², so it would chase these poorly estimated tasks.
2. **Calibrate by replay.** It replays itself on internal splits of the historical agents to calibrate a stopping multiplier and a stopping bias.
3. **Pick tasks adaptively.** It runs whichever unused task carries the most Fisher information at the current ability estimate.
4. **Fill in the rest.** It reports **observed outcomes plus IRT-predicted probabilities for unrun tasks**, the same fill-in as p-IRT, minus the bias measured in replay.
5. **Stop.** It stops when the calibrated error bound falls below the requested tolerance ε.

Its "coverage" is the share of test agents within ±ε, which the authors say is no guarantee for any single agent. Over 30 random 75/25 splits of 22–174 agents per benchmark, where test agents resemble the history, the results are strong:

| Benchmark (tasks) | Tasks run at ε = 4 | Share of agents within ±4 | MAE at a 20% budget, points: TITRATE / ATLAS / tinyBenchmarks |
|---|---|---|---|
| SWE-bench Verified (500) | 112 | 0.94 | 1.77 / 1.89 / 3.13 |
| SWE-bench Lite (300) | 63 | 0.94 | 1.56 / 2.23 / 3.09 |
| CORE-bench Hard (45) | 30 | 0.95 | 5.09 / 5.43 / 8.89 |
| τ-bench airline (50) | 41 | 0.97 | 6.13 / 7.91 / 9.55 |
| Terminal-Bench 2.0 (89, 5 attempts each) | 64 | 0.91 | 3.01 / 3.04 / 5.33 |
| Toolathlon (108, 3 attempts each) | 49 | 0.94 | 2.89 / 4.01 / 6.83 |

At the same 20% budget, a random subset of Verified puts only 67% of agents within four points, against 91% for TITRATE. On benchmarks with repeated attempts, TITRATE's rerun allocation needs about 20% fewer runs than uniform rerunning ([TITRATE PDF](https://openreview.net/pdf?id=omnX6mksBA)). An ablation shows where the gain comes from. Swapping in FLUID's task parameters lowers Kendall τ by up to 0.101, while swapping the ability estimator moves it by at most 0.006. So **the regularized task parameters, not the adaptive machinery, do the work**. More historical agents help, but returns fall off quickly: Verified error at a 10% budget falls from 4.76 points with 5 historical agents to 2.54 with 15 and 2.34 with 30 ([response to reviewer m7aL](https://openreview.net/forum?id=omnX6mksBA&noteId=3T6sghTHo4)).

TITRATE's weaknesses sit exactly where model-based estimation is weak.

- **Shift.** On chronological and strongest-quarter splits, the default rule puts only **85% (Verified, later submissions), 88% (Lite, later) and 82% (Lite, strongest quarter)** of agents within four points, against a 95% target.
- **The randomized variant**, added in the rebuttal, samples tasks with known positive probabilities and corrects the model's predictions with inverse-probability weights. It restores 95.0–96.5% coverage, but runs 108–129 tasks instead of about 60, and the authors call its intervals "approximate". With no history at all, it needs 250 of 500 Verified tasks, against 138 with full history ([TITRATE PDF](https://openreview.net/pdf?id=omnX6mksBA); [response to reviewer UJRV](https://openreview.net/forum?id=omnX6mksBA&noteId=86BOT1qgO6)).
- **The conformal variant** gives a finite-sample guarantee, but only on average over agents exchangeable with the calibration agents, and it needs 179 Verified tasks.
- **Small benchmarks** leave little room for any task-subsetting scheme. An oracle IRT model that knows the agent's true ability still needs 25 of 45 CORE-bench tasks and 36 of 50 τ-bench tasks ([response to reviewer fPnd](https://openreview.net/forum?id=omnX6mksBA&noteId=ycx5D3xB84)).
- **Dollar savings trail execution savings.** On 35 Verified submissions, the selected 18% of tasks cost **22% of the full evaluation**, so the most informative tasks are the expensive ones.

TITRATE never shortens a run. It cites prediction-powered inference, active inference and betting confidence intervals, but none of these appears among its six baselines.

All three public reviews now read "3: weak acceptance", with reviewer confidence of 2, 2 and 4. No decision had been posted as of 4 December 2026. One reviewer called the stopping rule "a narrow improvement to previous IRT efficient evaluation works" ([fPnd follow-up](https://openreview.net/forum?id=omnX6mksBA&noteId=OfMiQ3oxoa)). Another flagged the coverage drop for later, stronger agents and the noisy discriminations that come from small histories ([m7aL review](https://openreview.net/forum?id=omnX6mksBA&noteId=TuEZ4yrb6q)).

The other ICLR 2027 submissions in this space mostly reuse task subsets and predictors trained on historical results:

- process-aware minisets ([DualViewEval](https://openreview.net/forum?id=wdpAGK0l6b));
- trace embeddings that cut the error from a single executed task on Verified from 0.13 to 0.08 ([cached traces](https://openreview.net/forum?id=eyoOGAYjGE));
- IRT-adaptive task selection and task synthesis for security agents ([SecProbe](https://openreview.net/forum?id=T2LjlcdfvD));
- single-step proxies posed from fixed mid-trajectory states. These track full agent rankings at Spearman ≈ 0.9 and use 8.5–11.6× fewer tokens than uniform subsets with the same rank correlation ([Atoms to Agents](https://openreview.net/forum?id=smdNDdHjnO)).

Two submissions stand out:

- **CollabEval** is the only one that claims unbiased estimates with valid intervals. It uses a low-rank completion of the model-by-prompt score matrix as a PPI control variate, and it works on prompts, not agent runs ([CollabEval](https://openreview.net/forum?id=aWvACclbOp)).
- **STEP** predicts success from partial trajectories. For early prediction it improves within-task AUROC over the strongest baseline by 11.6% on ScienceWorld, WebShop and InterCode ([STEP](https://openreview.net/forum?id=fU8sbiSSpE)). That makes it a candidate source of intermediate predictions f_k.

None of these submissions stops individual runs at random and reweights.

| | tinyBenchmarks | TITRATE, default | TITRATE, randomized | The project (as described) |
|---|---|---|---|---|
| What is saved | items outside a fixed 100-item anchor set | whole tasks, chosen adaptively; reruns | whole tasks, sampled with known probabilities | steps within runs |
| Role of the IRT prediction | final answer for unseen items | final answer for unrun tasks, minus the bias measured in replay | first guess, corrected by inverse-probability weights | first guess f0, corrected by increments weighted by 1/P_k |
| Unbiased by design | no | no | correction is design-based; intervals called approximate | yes, by telescoping |
| Uncertainty reported | none | share of agents within ±ε; conformal option averaged over agents | approximate interval | per-agent interval from the random truncation |
| When the new agent is unlike the history | bias that does not shrink with more items | coverage 82–88% | coverage 95–96.5% at about twice the tasks | wider interval, no bias |

## The project's estimator is tinyBenchmarks plus a correction term

### Unbiasedness comes from the coin, not the model

Putting p-IRT and TITRATE's estimator next to the project's makes the relationship plain. The first two take the observed outcomes and fill in everything unobserved with model predictions. Survey statisticians call this model-dependent estimation. Model-assisted estimation keeps the predictions but adds a correction: an inverse-probability-weighted average of the residuals (observed minus predicted) over a randomly chosen sample. The sampling design fixes that correction's expected value. So the result is unbiased for any prediction fixed in advance, and a poor prediction only adds variance ([Fogliato et al. 2024](https://arxiv.org/html/2406.07320v2)). For a mean, prediction-powered inference (PPI) is algebraically the classical difference estimator, and PPI++ is the generalized regression estimator ([Mozer 2026](https://arxiv.org/abs/2603.19160)). Survey sampling learned the cost of skipping the correction long ago. Hansen, Madow and Tepping showed model-dependent estimators going wrong even when the model looked consistent with the sample ([Hansen, Madow & Tepping 1983](https://scilit.com/publications/8e2d87040582632b19148d95030596ce)). Zhang et al.'s table is the same lesson replayed on LLM benchmarks.

The project's Ŷ = f0 + Σ_k (f_k − f_{k−1})/P_k applies that logic along a trajectory. It is exactly the Rhee–Glynn coupled-sum estimator, also known as McLeish's randomized telescoping sum or "Russian roulette". The step-k prediction plays the role of the level-k approximation, and the probabilities of surviving truncation are the weights ([Vihola 2018](https://ar5iv.labs.arxiv.org/html/1512.01022); [McLeish 2011](https://ideas.repec.org/a/bpj/mcmeap/v17y2011i4p301-315n1.html); [Beatson & Adams 2019](https://proceedings.mlr.press/v97/beatson19a.html)). Unbiasedness follows purely from telescoping and needs four conditions:

1. the truncation coin is independent of the run's future;
2. P_k > 0 wherever an increment can be non-zero;
3. the final level equals the true outcome;
4. every f_k is computed on the same run.

With a single level it reduces to the active-inference estimator f0 + (Y − f0)·ξ/π ([Zrnic & Candès 2024](https://arxiv.org/html/2403.03208)). If you condition on a run's full trajectory, the coin is the only randomness left, so Ŷ averages to that run's actual outcome. The quantity being estimated is therefore the realized benchmark score, which is also what TITRATE targets.

In this framing, **an IRT model is one candidate for f0, and it can be wrong without biasing anything**. Learned early-termination systems make the opposite trade. EarlyEval cuts 13–26% of agent steps but shifts each agent's resolve rate by 1–2 points on average ([EarlyEval](https://arxiv.org/abs/2609.02783)). One caution carries over from survey practice. An uncalibrated proxy can make a difference estimator "substantially worse" than ignoring the proxy altogether ([Fogliato et al. 2024](https://arxiv.org/html/2406.07320v2)). Power tuning, which scales the predictions by a fitted coefficient, prevents that without breaking unbiasedness.

### Signals that arrive late in a run push the savings onto f0

The variance of the coupled sum has a closed form. Let MSE_k be the mean squared error of the step-k prediction. Then **Var(Ŷ) = Var(Y) + Σ_k (MSE_{k−1} − MSE_k)·(1/P_k − 1)** (derived from [Vihola 2018](https://ar5iv.labs.arxiv.org/html/1512.01022)). Read it this way. The price of truncation is the step-0 error E(Y − f0)², split into pieces by the step at which each piece gets resolved. Each piece is multiplied by a weight that grows as fewer runs survive. If predictions sharpen early in the run, truncation is cheap. If they resolve only at the end, the extra variance approaches E(Y − f0)²·(1/P_K − 1), which is no better than fully running a P_K fraction of runs.

Coding agents are firmly in the second case. The "within-task" numbers below compare runs of the same agent on the same task.

- **Token-based monitors.** Early-failure predictors score AUC **0.50 at 5,000 tokens and 0.56 at 60,000**. By 60,000 tokens only 23% of runs are still going ([Srinivasan et al. 2026](https://arxiv.org/html/2610.35971)).
- **Trajectory predictors and probes.** On SWE-agent data, trajectory predictors reach 0.517 after two turns and 0.653 after twenty, and on SWE-rebench they stay at 0.49–0.50. Hidden-state probes reach 0.509–0.513. Aborting early would only pay off at 0.84–0.93 ([EsfandyariDoulabi et al. 2026](https://arxiv.org/html/2610.05572v1)).

The same papers show where the value of monitoring actually comes from:

- **Learned restarts.** When a learned restart policy beats a random one, up to +1.75 points of the gain come from which tasks get stopped. Only −0.11 to +0.24 points come from telling runs of the same task apart ([Srinivasan et al. 2026](https://arxiv.org/html/2610.35971)).
- **Compute allocation.** At an equal token budget, allocating by task difficulty solves 162 tasks, against 53 for round-robin and 172.9 for an oracle ([EsfandyariDoulabi et al. 2026](https://arxiv.org/html/2610.05572v1)).

Through the variance formula, these observations produce the project's headline result. Little gets resolved mid-run, so the step-0 error is the only large term left to shrink, and other agents' results are what shrink it.

The step-0 error has two parts, and f0 can only remove the first:

- the gap between f0 and the agent's true success probability on each task;
- run-to-run noise around that probability.

How much noise remains depends on the agent. Run-to-run variation was 42% of outcome variance in one pilot with two Llama models ([Shi & Assunção 2026](https://arxiv.org/html/2611.08285v1)). For Qwen3-Coder-480B in OpenHands, only 17.7% of tasks had mixed outcomes across about five runs ([Al-Haque & Johnson 2026](https://arxiv.org/html/2608.18280)).

For an optimally weighted predictor with correlation ρ to the outcome, the effective sample size grows by at most a factor of 1/(1 − ρ²). That is about 1.33× at ρ = 0.5, 2× at 0.7 and 5.3× at 0.9 ([Dorner, Nastl & Hardt 2025](https://arxiv.org/html/2410.13341v3)), and the extra variance from truncation above scales with the same 1 − ρ². Converting AUC into this currency explains why the text readers disappoint. Take a calibrated predictor at a 50% base rate whose predicted probabilities follow a symmetric Beta distribution. Within-agent AUCs of 0.72, 0.83 and 0.90 then correspond to ρ² of about 0.14, 0.33 and 0.50, or multipliers of roughly 1.2×, 1.5× and 2× (back-of-envelope, not from a source). A text reader at 0.70–0.75 therefore buys on the order of 10–25% more effective sample. Difficulty learned from other agents' responses, at 0.92–0.95, sits at 2× and up.

A second illustration ties this to TITRATE's budget. Consider a single-stage version of the design that fully runs a uniform random 22% of 500 tasks, which is TITRATE's share at ε = 4. It yields a 95% interval of about ±4 points only if the mean squared step-0 error is near 0.06; at 0.10 the interval widens to ±5.2 points (from SE² = MSE_0·(1/π − 1)/N; not from a source). A predictor with no information scores near 0.25, so an error of 0.06 means f0 explains about three-quarters of the outcome variance. Difficulty learned from other agents' responses can plausibly get there; text cannot. That squared error, measured on held-out and stronger agents, decides whether the project matches TITRATE at TITRATE's own budget. Steering full runs toward uncertain tasks, instead of sampling uniformly, makes the target easier to hit.

### Every project finding has a published counterpart

| Project finding | Closest published evidence | Reading |
|---|---|---|
| Savings come mostly from task difficulty known from other agents' results | Difficulty-only AUC 0.79 vs ability-only 0.60 on HELM ([Truong et al.](https://arxiv.org/abs/2503.13335)); share of other models failing gives AUROC 0.924, and trajectories add −0.001 ([Shi & Assunção](https://arxiv.org/html/2611.08285v1)); TITRATE's randomized variant needs 250 Verified tasks without history vs 138 with it | The bank of difficulties learned from other agents is the main asset |
| Text-only readers reach AUC 0.70–0.75 within each agent | Problem-statement-only features score 0.755–0.786 on Verified, apparently pooled across agents ([Ge et al.](https://arxiv.org/html/2604.00594v2)); a predictor with no task information scores 0.715 pooled, and predicted difficulty tracks fitted difficulty at ρ 0.40 ([Krsteski & Meyer](https://arxiv.org/html/2608.05797v3)); prompt-only features give 0.599 for one agent ([Al-Haque & Johnson](https://arxiv.org/html/2608.18280)) | Compared like for like, the project's number is at or above published text-only results |
| Text barely helps on brand-new tasks | Leave-one-benchmark-out ρ falls to 0.225 ([Krsteski & Meyer](https://arxiv.org/html/2608.05797v3)); AUC on a held-out benchmark is 0.70–0.74 vs an oracle near 0.91 ([Ge et al.](https://arxiv.org/html/2604.00594v2)); embedding-based predictors fall to 0.48 on new benchmarks ([ADeLe, Zhou et al.](https://arxiv.org/html/2503.06378v2)); in BEA 2024 the best of 17 teams beat a predict-the-mean baseline by only 4% RMSE ([Yaneva et al.](https://aclanthology.org/2024.bea-1.39.pdf)) | Text gives a weak starting guess, not an estimate |
| A few cheap scouts, or one earlier run of the same agent, help most | About 10 ratings of a new movie beat all its metadata ([Pilászy & Tikk](https://doi.org/10.1145/1639714.1639731)); about 100 reference instances match a predictor trained for one specific model ([Pacchiardi et al.](https://arxiv.org/abs/2409.03563)); LLMs answering the items were BEA 2024's most useful feature ([Yaneva et al.](https://aclanthology.org/2024.bea-1.39.pdf)); 82.3% of tasks give the same outcome on every run of one agent ([Al-Haque & Johnson](https://arxiv.org/html/2608.18280)) | Spend budget on collecting a few real responses, not on better text features |
| Rasch ranks tasks like the raw solve rate (ρ 0.999); 2PL adds about 0.001 AUC | Pools of 100–200 models support Rasch or 2PL at most ([Truong et al.](https://arxiv.org/pdf/2503.13335); [Fonseca Rivera et al.](https://arxiv.org/abs/2608.05086)); TITRATE has to shrink discriminations because few agents inflate them | On a complete matrix, IRT has nothing left to add to the ranking |

The text-reader comparison needs care, because three different AUCs circulate in this literature:

- **Pooled AUC** mixes agents. It rewards a predictor merely for knowing that strong agents pass more often.
- **Within-agent AUC** ranks one agent's tasks. The project uses this one, and it matches the project's per-agent target.
- **Within-task AUC** compares runs of the same agent on the same task. It is exactly 0.50 for any step-0 prediction.

Published text-only figures are mostly pooled or unclear about which they are. A predictor with no task information at all already reaches 0.715 pooled ([Krsteski & Meyer 2026](https://arxiv.org/html/2608.05797v3)). So the project's within-agent 0.70–0.75 is not a weak result; it just buys little variance reduction.

Psychometrics reached the same verdict on brand-new items long ago.

- **Seeding.** Testing programs calibrate new items by mixing them into live tests.
- **Expert priors.** Priors from expert judgment give the most accurate parameters when samples are small; they supplement real responses rather than replace them ([Swaminathan et al. 2003](https://ets.org/research/policy_research_reports/publications/article/2003/hnmc.html)).
- **Duolingo.** It gives new items starting estimates from text features, then refines them with as few as 500 test-takers and about six exposures per item ([McCarthy et al. 2021](https://aclanthology.org/2021.emnlp-main.67)).

A scout agent plays the role of such a seeded response. An earlier run of the same agent is the extreme case of a calibration model that closely resembles the target. Benchmark-prediction error grows as targets become less similar to the source models ([Zhang, Dorner & Hardt 2025](https://arxiv.org/html/2506.07673v1)).

The Rasch result is best read as a sanity check, not a discovery.

- **Why Rasch matches the solve rate.** When every agent attempts every task, the number of agents solving a task carries all the information the Rasch model uses about that task's difficulty. So fitted difficulties are a monotone function of the solve rate, and Spearman can fall short of 1 only through ties and numerical noise (standard Rasch theory, not from the sources above).
- **Why knowing ability can't help ranking.** For a fixed agent, the Rasch success probability σ(θ − b) is monotone in b whatever θ is. So knowing the agent's ability cannot change a within-agent AUC at all.
- **Why 2PL adds so little.** Only the 2PL's item-specific slopes can reorder one agent's tasks, and only where their curves cross. The 37-agent data say that rarely happens.

Bulut's AIC preference for the 2PL on 166 runs ([Bulut 2026](https://arxiv.org/html/2611.41619v1)) does not contradict this. Likelihood rewards sharper, better-calibrated probabilities even when rankings stay put. The estimator's variance depends on squared error, which rewards calibration too.

## IRT's remaining value lies in calibration, starting estimates for new tasks, and allocation

**The first practical change is to judge f0 by squared error, not AUC.** Raw solve rates from other agents average over the whole pool, which hurts in two ways. They understate a strong new agent's pass probability on nearly every task, and they are less extreme than any one agent's actual probabilities. Both effects inflate E(Y − f0)² without changing a single ranking. A per-agent Rasch ability is exactly the logit shift that fixes them. That ability can come from several sources:

- scout agents;
- an earlier run of the same agent;
- the agent's LLM and scaffold identity. Agent Psychometrics' identity-based prior is worth about ten randomly chosen tasks ([Ge et al. 2026](https://arxiv.org/html/2604.00594v2));
- the agent's own completed runs.

Updating f0 that way is safe. Each run's f0 and P_k must be fixed before the run starts and stay bounded away from zero. Then the increments remain martingale differences, the estimate stays unbiased, and martingale-CLT intervals apply once the update policy settles ([Zrnic & Candès 2024](https://arxiv.org/html/2403.03208); [Kossen et al. 2021](https://ar5iv.labs.arxiv.org/html/2103.05331)). With only 37 agents, any 2PL should shrink discriminations toward a common value, as TITRATE does. Small or non-normal pools of models make item-level IRT inferences unreliable ([Jiang et al. 2026](https://arxiv.org/abs/2607.15190)).

**For brand-new tasks, explanatory IRT formalizes the project's scout finding.** Text features set a prior on difficulty, and each scout outcome updates it. In a 3PL simulation, priors from item-difficulty models let 400 respondents match a 2,000-respondent calibration in six of 27 prior configurations ([Liu & Tan 2026](https://aclanthology.org/2026.aimecon-main.5.pdf)). Cost-optimal active evaluation corrects a cheap rater with occasional expensive ones, and it gives a rule for how many scouts to pay for ([Angelopoulos et al. 2025](https://arxiv.org/html/2506.07949v1)). The same machinery also screens task quality:

- Tasks that no agent solves (27 of 500 in Bulut's data), or that have negative discrimination, get f0 near zero and a tiny residual. They can be truncated aggressively, though never with P = 0.
- A large gap between the text-predicted difficulty and the difficulty learned from responses flags broken or contaminated tasks ([Krsteski & Meyer 2026](https://arxiv.org/html/2608.05797v3)).

**IRT probabilities also say where to spend full runs.** The variance-optimal rule sets each task's full-run probability in proportion to the square root of its expected squared residual. For a calibrated binary prediction that is √(p(1 − p)), divided by cost when costs differ ([Zrnic & Candès 2024](https://arxiv.org/html/2403.03208); [Angelopoulos et al. 2025](https://arxiv.org/html/2506.07949v1)). Fisher information, Neyman allocation and the 30–70% mid-range rule all point at the same mid-difficulty tasks. Speculative Evaluation measures the value of knowing p in advance. Neyman allocation with the true p reaches 39–41% of the variance of uniform repetition, while estimating p from a pilot reaches only 66–87% ([Shen et al. 2026](https://arxiv.org/html/2609.28560v1)). A prior learned from other agents is well placed to close that gap. TITRATE's informative tasks cost disproportionately more, and only about a quarter of coding runs pass 60,000 tokens. That expensive tail is where within-run truncation pays off most.

**The two ways of saving also combine.** First sample tasks with known probabilities π_i, as TITRATE's randomized variant does. Then truncate the selected runs with probabilities P_k. The increments of this two-stage design carry weights 1/(π_i·P_k) and remain unbiased. It saves both on which tasks run and on how long each runs. It also keeps working on 45- and 50-task benchmarks, where task subsetting has almost no room.

**Validation should follow the literature's hardest tests, not its easiest:**

- Test on chronological, strongest-quarter and held-out-scaffold splits. These are where f0 learned from other agents degrades, and scaffolds carry up to 38% of ability variance ([Bulut 2026](https://arxiv.org/html/2611.41619v1)).
- Report effective-sample multipliers and interval coverage alongside error.
- Use random sampling with twice the budget as the yardstick ([Zhang, Dorner & Hardt 2025](https://arxiv.org/html/2506.07673v1)).
- Replicate on fresher task sets, given Verified's flaws and contamination.
- State the target explicitly. The realized score on a particular set of runs, which the random truncation covers, differs from an agent's expected success rate. The latter also absorbs run-to-run and infrastructure noise, of the kind that moved Terminal-Bench 2.0 by six points ([Anthropic 2026](https://www.anthropic.com/engineering/infrastructure-noise)).
- A TITRATE-style "stop once precise enough" rule would need anytime-valid confidence sequences instead of fixed-sample intervals ([Waudby-Smith & Ramdas 2024](https://par.nsf.gov/servlets/purl/10379214); [Hsu & Shekhar 2026](https://arxiv.org/abs/2607.17409)). Those in turn need a floor on P_K, because the range of each Ŷ grows roughly like 1/P_K.

## Conclusion

The field has converged, mostly without saying so, on a division of labour that the project already embodies. What lasts from IRT is a difficulty estimate learned from other agents' responses. What breaks is the model-based fill-in that tinyBenchmarks, its successors and TITRATE use as a final answer. Among the agent-specific methods reviewed, from mid-range subsets and failure monitors to TITRATE, none pairs that cross-agent difficulty with an exactly unbiased estimate and a per-agent interval. Each spends the difficulty knowledge on choosing tasks or stopping runs, and accepts bias, approximate intervals or guarantees averaged over agents. The project spends the same knowledge as a control variate, where its quality affects cost but not validity. That reframes the comparison with TITRATE. The two save along independent axes. TITRATE's randomized variant shows that restoring coverage under shift roughly doubles its task count. And the reviewers' remaining doubts concern exactly the shifted and thin-history cases that a guarantee based on random truncation is built for.

Two consequences follow for the work ahead. First, the headline metric should be the step-0 squared error on held-out, later and stronger agents, converted into an effective-sample multiplier and an interval width at TITRATE's budget. AUC cannot see the calibration gains, and calibration is where IRT still has something to add. Second, the most obvious unclaimed contribution in the literature follows directly from the project's design: a single unbiased estimator that samples tasks with known probabilities and truncates runs at random.

## Update, Dec 12: our own head-to-head

We reimplemented tinyBenchmarks' IRT estimators and a TITRATE-style method and compared them with our estimator at equal tokens ([results/irt_baselines.md](results/irt_baselines.md), [../terminal_bench/RESULTS.md](../terminal_bench/RESULTS.md)). On SWE-bench Verified, where all 37 agents use one scaffold (mini-swe-agent), IRT fill-in was not biased for the newer agents. There the TITRATE-style method was more accurate below about 25–30% of the tokens, while ours had the better worst case and the only valid intervals. On Terminal-Bench 2.0, whose submissions mix many scaffolds, the shift these papers warn about appeared. The TITRATE-style method ran 0.6–1.9 points high on the 10 test agents, and ours was more accurate from about 10% of the tokens. So in our data, the "fails at the frontier" finding shows up across scaffolds, not across model generations within one scaffold. With 10 test agents, the size of that gap is uncertain.
