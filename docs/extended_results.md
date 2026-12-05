# Competitive baselines, generalization and informative survival

## Research question and design

How much value comes from acquiring information at all, versus choosing information and stopping adaptively over multiple steps? The original experiments deliberately included two illustrative untuned heuristics. They remain available in [the original experimental report](results.md), but they are not the strongest comparison. This extension separates best-case policy performance under a known model from performance when a policy is deployed under a different model.

All results are in arbitrary payoff units. All designs are synthetic and the parameter grid is an explicitly chosen sensitivity design, not a population sample of trading opportunities. The full data and code are published rather than selecting favorable regimes.

## 1. Competitive policy classes

- **Immediate:** trade only if expected immediate payoff is positive.
- **Predetermined source schedule:** exhaust all finite sequences of sources of lengths zero through the horizon; execute optimally or abstain after the scheduled acquisitions. Expiration can stop it earlier. With three sources and horizon five there are 364 schedules, including the empty schedule. This is stronger than tuning only a repeated-source waiting duration.
- **Fixed-source confidence rule:** choose one source and two belief cutoffs; acquire only while the belief is strictly between the cutoffs, otherwise stop and choose trade or abstention by expected payoff. Lower cutoffs 0 through 0.50, upper cutoffs 0.50 through 1, step 0.05, strictly ordered; 360 candidates for three sources. This is SPRT-inspired, not a claim of classical SPRT optimality for this payoff objective.
- **Myopic adaptive rule:** at each alive state, choose the best acquisition followed by optimal terminal action after that observation, or stop now. Recompute the rule after each observation. It is not a fixed schedule, but does not price the option of future information acquisition.
- **Exact DP:** optimize all subsequent actions jointly by backward induction.

Each candidate is evaluated by exact finite-state recursion, not a noisy simulation search. For each model in the sensitivity grid, the predetermined and threshold strategies are retuned to that model, intentionally giving them a strong comparator. This is a within-model policy-class comparison, not a held-out test. The held-out section freezes the nominal parameters before evaluating any test scenario.

### Nominal result

| Policy | Exact expected net payoff |
|---|---:|
| Immediate | 19.000000 |
| Best predetermined schedule | 29.160320 |
| Best fixed-source threshold | 29.160320 |
| Myopic adaptive | 29.160320 |
| Full DP | 29.323478 |

One premium observation is optimal in the predetermined class. One of the maximizing threshold rules uses the premium source with lower and upper cutoffs 0.20 and 0.65. The nominal one-step acquisition value is 29.16032: the positive observation contributes joint payoff 43.364 before expiration; multiplying by survival 0.88 and subtracting cost 9 gives 29.16032. Relative to the best simple policy, the DP improvement is 0.163158 units, or 0.56%. Relative to immediate execution, the simple policy captures 98.42% of the available improvement.

The important result is not that DP universally outperforms heuristics by a large amount. It is that the nominal opportunity is valuable to investigate, while the incremental option value of planning beyond one observation is small.

## 2. When is planning worth it?

The full factorial grid varies:

| Factor | Values |
|---|---|
| Initial belief | 0.35, 0.50, 0.60, 0.75 |
| Premium accuracy | 0.75, 0.86, 0.95 |
| Premium cost | 4, 9, 15 |
| Hazard multiplier on all sources | 0.5, 1, 1.5 |
| Horizon | 2, 3, 5 |

Other inputs are as in the original nominal configuration. The margin is exact DP minus the maximum of immediate, tuned schedules, tuned thresholds and myopic lookahead; tiny negative floating-point noise is clipped to zero. The full grid consists of 324 designs.

| Measure | Result |
|---|---:|
| Median margin | 0.000000 |
| Mean margin | 0.034908 |
| Maximum margin | 1.427461 |
| Margin at most 0.1 | 298 / 324 (92.0%) |
| Margin greater than 1 | 2 |
| Margin greater than 5 | 0 |

![Distribution of margins](../results/competitive_margin.png)

![Margins by horizon](../results/margin_horizon.png)

The largest margin on this grid occurs at prior 0.35, premium accuracy 0.86, premium cost 15, hazard multiplier 0.5 and horizon 3. The best predetermined schedule has value 3.2398, the best fixed-source threshold rule 4.1226, myopic lookahead 3.2398, and DP 5.5501. In this example the initial belief is unfavorable to trading, the expensive high-quality source is not an obvious universal choice, and relatively low hazards make additional observations feasible. The margin is 1.4275 units (34.6% of the best simple value). This is a selected maximum from the reported grid, not a general effect size. The same grid contains many essentially zero margins.

[All 324 comparisons, including winning schedules and thresholds](../results/competitive_sweep.csv). Source indices are zero-based: 0 wait, 1 cheap, 2 premium. The best threshold is stored as [source, lower, upper].

## 3. Out-of-set robustness

The original minimax policy and equal-weight Bayesian ensemble are fitted to the same five original scenarios. The nominal optimal policy and all simpler policies are tuned only to the original nominal model. Freeze every policy, then evaluate its exact expected payoff under the Cartesian product of three new priors (0.42, 0.55, 0.68), three new signal-quality vectors ((0.53, 0.62, 0.74), (0.56, 0.69, 0.86), (0.59, 0.76, 0.93)), and copying weights 0.2, 0.5, 0.8. None of the 27 scenarios belongs to the original ambiguity set. The oracle, used only to calculate regret, knows the test scenario.

| Frozen policy | Mean payoff | Worst payoff | Mean oracle regret |
|---|---:|---:|---:|
| Immediate | 9.0000 | -17.0000 | 13.9790 |
| Tuned schedule | 19.4982 | 3.7531 | 3.4808 |
| Tuned confidence rule | 19.4982 | 3.7531 | 3.4808 |
| Myopic lookahead | 19.4982 | 3.7531 | 3.4808 |
| Nominal DP | 19.3477 | 3.4846 | 3.6313 |
| Bayesian ensemble | 19.3477 | 3.4846 | 3.6313 |
| Minimax DP | 19.0961 | 2.9582 | 3.8829 |

The three simpler information policies coincide in their observed payoffs on this grid, as do nominal DP and the ensemble. The original ambiguity-set guarantee remains valid for the original five scenarios, but does not generalize to this grid: the simpler policies beat both DP variants on mean and worst-case values. No probability distribution over real markets is implied by equally weighting these 27 designs. This negative result is part of the central finding, not a failed experiment to omit.

[All held-out comparisons](../results/heldout_stress.csv).

### Does the column-generation algorithm actually generate columns?

The original five-scenario problem converges in one master LP iteration because its seed policies already contain an optimum. To exercise the algorithm beyond that special case, a fixed-seed generator draws 24 three-scenario sets: each scenario has prior uniform on [0.25, 0.80], three sorted accuracies uniform on [0.50, 0.98], and a shared-bit copying weight uniform on [0, 0.80]. Horizon is three, other source and contract parameters are nominal. All trials, including those requiring no new columns, are retained.

2 of 24 trials require more than one master LP iteration; the maximum is 3 iterations. All final numerical gaps are at most 8.88e-15. The [full trial table](../results/column_generation_trials.csv) stores each scenario set, iteration count and bounds. This validates that the implementation can price additional policies; it is not evidence that minimax is universally valuable.

## 4. Market-inspired extension: quote survival is informative

The original independent-expiration assumption ignores evidence conveyed by the fact that a quote remains available. Consider a stylized quote-event tape with a hidden profitable/unprofitable outcome, a binary signed-imbalance proxy and cancellation. The prior is 0.55, positive-signal probabilities conditional on failure/success are 0.32/0.68, and per-interval cancellation probabilities are 0.22/0.04. A single information observation costs 3. The contract is otherwise nominal. Conditional on the outcome, the signal and cancellation are independent across time. These are deliberately specified synthetic assumptions, not estimated market parameters.

The posterior multiplies each outcome's likelihood by its survival probability every surviving interval; the [derivation](model.md#8-informative-opportunity-survival) gives the formula and continuation logic. The aware policy estimates separate cancellation rates, while the pooled baseline estimates a common rate and hence ignores informative survival. Both estimate prior and signal probabilities from the same 20,000 fully labeled synthetic calibration episodes, with add-one smoothing; only at-risk intervals and surviving signals enter estimates. Evaluation uses 40,000 independently generated episodes (seed incremented by one), with shared event tapes for paired comparison. The policies observe only the available signals and survival, not the latent outcome.

| Parameter | Estimated |
|---|---:|
| Prior success probability | 0.54640 |
| Failure-state positive signal | 0.31773 |
| Success-state positive signal | 0.68200 |
| Failure-state expiration | 0.22053 |
| Success-state expiration | 0.04050 |
| Pooled expiration | 0.10665 |

| Held-out policy | Mean net payoff |
|---|---:|
| Pooled-hazard DP | 23.1752 |
| Survival-aware DP | 23.7333 |
| True-model oracle | 23.7333 |

Paired gain: 0.5580 units; normal-approximation 95% Monte Carlo interval [0.3316, 0.7845]. The estimated survival-aware policy happens to coincide with the oracle on these test tapes. The interval quantifies test simulation sampling error conditional on the fitted policies, not training uncertainty or real-market generalization. The experiment demonstrates the consequences of relaxing one economically consequential assumption with a genuine synthetic train/test split. It is not a limit-order-book simulator, historical calibration, or live PnL backtest.

## 5. Validation and scope

The original 13 tests are augmented by four checks: the tuned nominal comparison; an independent exhaustive deterministic action-tree enumeration for a two-source, two-step latent model; equality between the survival extension and the original recursion when hazards are outcome-independent; and reproducibility of the independent train/test simulation. Exhaustive enumeration computes conditional payoff vectors without using Bayes updates or count-state compression, providing a structurally independent small-instance check.

Run `python -m sequential_trading.extended` to recreate the six new result files. [Machine-readable summary](../results/extended_summary.json). The original grid convergence experiment tests five priors and is not a uniform error bound; a piecewise-linear value function can be interpolated exactly in locally affine regions, so machine-precision errors at those points do not establish global convergence accuracy.

The project remains a stylized finite-horizon decision model. It does not model a limit order book, market impact, inventory, real spread dynamics or production latency. The economic interpretation is opportunity selection, not market making. The findings demonstrate that optimal planning, robustness and informative survival matter in particular specified regimes, and that simpler policies often suffice. This is the intended conclusion.
