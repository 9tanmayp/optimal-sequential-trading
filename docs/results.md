# Original experimental report

> **Updated benchmark comparison:** the two illustrative heuristics in this report are intentionally untuned. See [competitive baselines and held-out stress tests](extended_results.md) for the stronger comparisons and revised research conclusions.

## Research design

All quantities are expressed in arbitrary payoff units. The nominal configuration is deliberately specified rather than fitted to real trading data. Results are conditional on this choice; the point of the experiment is to test how decision policies respond to model parameters.

| Contract parameter | Value |
|---|---:|
| Initial success probability | 0.60 |
| Maximum information acquisitions | 5 |
| Success gain / failure loss | 100 / 100 |
| Execution fee | 1 |
| Multiplicative gain decay per step | 0.96 |

| Information source | Accuracy | Cost | Expiration probability |
|---|---:|---:|---:|
| Passive wait | 0.56 | 0 | 0.08 |
| Cheap signal | 0.69 | 2.5 | 0.10 |
| Premium signal | 0.86 | 9 | 0.12 |

The nominal policy assumes known independent signal likelihoods. The fixed baseline always buys two cheap signals unless the opportunity expires, then trades if expected payoff is positive. The confidence baseline buys the cheap signal while the posterior lies strictly between 0.20 and 0.80; otherwise it stops (and trades only if the expected payoff is positive), with mandatory stop at the horizon. Neither heuristic is tuned after observing simulated performance; they illustrate particular alternatives, not the best possible heuristics. The immediate policy uses its nominal prior and the fee. The optimal policy maximizes nominal expected payoff. The robust policy is fitted to the predefined five-scenario ambiguity set; the equal-weight Bayesian ensemble is a further control.

### Scenario definitions

| Scenario | True prior | Private accuracies (wait, cheap, premium) | Shared-bit copying weight |
|---|---:|---|---:|
| Nominal | 0.60 | 0.56, 0.69, 0.86 | 0 |
| Weak signals | 0.60 | 0.52, 0.60, 0.72 | 0 |
| Correlated | 0.60 | 0.56, 0.69, 0.86 | 0.65 |
| Lower prior | 0.47 | 0.56, 0.69, 0.86 | 0 |
| Higher prior | 0.70 | 0.56, 0.69, 0.86 | 0 |

The common bit has accuracy 0.75. In the correlated stress scenario, both marginal signal accuracies and dependence change; the dedicated correlation experiment below holds marginal accuracy fixed to isolate dependence. Nominal policies retain their assumed model under stress. The oracle, by contrast, knows the true scenario and is used only as an upper benchmark. There is no train/test data leakage because this is a known-distribution synthetic decision problem; the scenario set is part of the robust objective, not an independent held-out test of generalization.

## 1. Baseline comparison

![Strategy comparison](../results/strategy_comparison.png)

Exact expected payoffs (net of information and execution costs):

| Scenario | Immediate | Fixed wait | Confidence | Optimal (nominal) | Robust | Bayes ensemble |
|---|---:|---:|---:|---:|---:|---:|
| Nominal | 19.00 | 18.15 | 18.69 | 29.32 | 28.77 | 29.32 |
| Weak signals | 19.00 | 11.52 | 8.52 | 17.12 | 17.23 | 17.12 |
| Correlated | 19.00 | 20.05 | 18.17 | 22.79 | 22.88 | 22.79 |
| Lower prior | -7.00 | 3.90 | 9.58 | 18.10 | 17.23 | 18.10 |
| Higher prior | 39.00 | 29.11 | 25.69 | 37.96 | 37.65 | 37.96 |

The negative immediate payoff in the lower-prior scenario is not a contradiction: the trader acts on its nominal prior 0.60, while the actual probability is 0.47. An oracle that knows the lower prior would abstain rather than execute immediately. Likewise, the nominal optimal policy can lose to immediate execution when its assumptions are false (weak signals or higher prior). In the nominal scenario, the optimal policy cannot be worse than any feasible baseline by construction.

The optimal nominal policy trades in about 51.0% of episodes; it abstains or loses the opportunity in the others. Roughly 17.6% expire, and 23.2% of latent profitable opportunities are missed. That last statistic includes deliberately rejected winning trades, not just expired opportunities, and is not in itself a loss metric: reducing bad trades can more than compensate. This is the trade-off the value objective captures.

## 2. Decision boundaries

![Policy map](../results/policy_map.png)

At elapsed step 0, the approximate boundaries on the 4,001-point belief grid are:

| Belief interval (approximate) | Selected action |
|---|---|
| 0 to 0.121 | Abstain |
| 0.121 to 0.230 | Passive wait |
| 0.230 to 0.318 | Cheap signal |
| 0.318 to 0.696 | Premium signal |
| 0.696 to 1 | Trade |

By step 5, no more information may be acquired, so the trade threshold is approximately 0.5565. The analytical terminal threshold is $(100+1)/(100\cdot .96^5+100)$. At step 3 the premium region is followed by a narrow cheap-signal region around 0.702–0.709 before execution. This is consistent with the convexity proof for the stopping sets in [the mathematical model](model.md#4-stopping-boundaries-a-sufficient-condition-result), but refutes an assumption that the *source* must always be ordered by accuracy as posterior confidence increases. Grid thresholds are approximate, tie-breaking matters at boundaries, and they are not universal constants.

![Value function](../results/value_function.png)

At five off-grid priors, the maximum absolute value error between the grid method and exact recursion was about 0.00867 at 101 points and 0.000414 at 501 points. At 2,001 and 8,001 points the observed errors for those five test cases were at floating-point precision. This is a pointwise empirical check, not a uniform global error bound. A piecewise-linear value function can be interpolated exactly within an affine segment, so the machine-precision errors at these selected priors do not establish global convergence. See `grid_convergence.csv`.

## 3. Premium versus cheap information

![Premium phase diagram](../results/premium_phase.png)

With all other nominal parameters fixed, sweep premium cost from 0 to 20 in 0.5-unit increments and premium accuracy from 0.50 to 0.99 in 0.01 increments. At prior 0.60, a premium signal of accuracy 0.86 is selected at the initial decision for costs through 13.5; at 14 and above the cheap source is selected. This is a grid-bracketed switching cost, not a precisely estimated universal willingness to pay. Cheap and premium acquisition may both occur later even when only one is selected at the initial step.

![Accuracy and timing](../results/accuracy_timing.png)

At a fixed premium cost of 9, the initial action switches from cheap to premium between accuracies 0.79 and 0.80. Expected payoff is 24.15 when the premium signal is uninformative (accuracy 0.50), 29.32 at 0.86, and 40.30 at 0.99. Exact mean elapsed time is approximately 1.69, 1.63 and 1.00 steps, respectively. Stronger evidence can shorten the optimal decision process; intermediate changes need not be monotone because the source and subsequent stopping choices can switch. Free information with no delay can be ignored; here each acquisition advances time and risks expiration.

## 4. Correlation with fixed signal accuracy

![Correlation sensitivity](../results/correlation.png)

To isolate correlation, use one information source with cost 2, hazard 0.08, prior 0.55 and both private and common-bit accuracy 0.75. Vary copying probability from 0 to 1. Conditional pairwise correlation increases as the square of that probability, while single-signal marginal accuracy remains fixed at 0.75.

| Conditional correlation | Correlation-aware optimum | IID-assuming policy |
|---:|---:|---:|
| 0.00 | 26.33 | 26.33 |
| 0.25 | 24.34 | 24.29 |
| 1.00 | 23.60 | 22.73 |

At perfect correlation, every repeated observation is the same common bit. The first observation retains its information value, but repeating it cannot update the posterior further. This is the mechanism through which repeated highly correlated information becomes redundant. The IID policy incorrectly compounds evidence and can incur avoidable cost and expiration risk. These results concern this particular persistent-bit dependence construction; correlation alone is not a complete description of arbitrary information structures.

## 5. Expiration, delay and costly information

![Delay costs](../results/delay_cost.png)

In a one-source five-step experiment, vary expiration from 0 to 0.60 and accuracy over 0.55, 0.70, 0.85 and 0.95. The cost is 5, prior 0.60, and other contract parameters match nominal. Compare optimal stopping with forced acquisition of one signal followed by stopping. With accuracy 0.85, optimal initial behavior switches from acquiring at hazard 0.425 to trading at 0.45 in the tested grid. At hazard 0.60, forced acquisition yields 11.956 versus 19 for immediate execution. Thus even a highly informative signal may have negative *net* value once expiration and cost are included. Optional acquisition does not lower optimal expected utility because immediate stopping remains feasible.

## 6. Misspecification and robustness

![Misspecification regret](../results/misspecification.png)

Hold the nominal optimal policy fixed while varying the actual initial success probability over 19 values from 0.35 to 0.80 and the actual premium accuracy over 17 values from 0.55 to 0.95. For each of the 323 combinations, compute the exact value of the nominal policy and the exact scenario-specific optimum. Regret is the difference. The largest observed regret on this grid is 38.12 at actual prior 0.80 and premium accuracy 0.55: the nominal policy yields 20.88 instead of an oracle's 59.00. This is a model sensitivity finding, not a live estimate of financial risk.

The static-scenario minimax solver gives a worst-case expected payoff of 17.2311 with a numerical upper bound of 17.2311 (gap about $7.1\times10^{-15}$). The two binding scenarios are weak signals and lower prior. The least-favorable mixture assigns approximately 93.20% to weak signals and 6.80% to lower prior. The optimal randomized trader policy mixes the weak-signal Bayesian policy (3.83%) with the lower-prior Bayesian policy (96.17%). The initial seed set already contains these policies, so the restricted LP closes its gap in one iteration for this experiment; the general column-generation algorithm can add policies when that is not sufficient. The robust worst-case gain over nominal DP is 0.1136 payoff units, and its nominal sacrifice is 0.5523. The robustness advantage is modest, and the equal-weight Bayesian ensemble happens to behave identically to the nominal policy on these scenarios from the initial state. The bounds apply only to the five modeled scenarios and expected value, not to individual episodes or arbitrary adversarial market changes.

## 7. Monte Carlo validation and uncertainty

The primary benchmark is exact finite-state recursion, so simulation noise is not used to select an optimal policy. We independently simulate the process with a latent-state draw, source-dependent Bernoulli observations, and independent opportunity expiration. The pipeline generates 40,000 episodes per strategy/scenario combination (six policies × five scenarios = 1.2 million policy episodes), using common random numbers within each scenario to reduce variance when comparing policies. Each marginal policy simulation uses the correct distribution, but results across policies within a scenario are correlated by design. Robust-policy randomization is sampled once per episode, independently of latent state. The generator is deterministic for the supplied seed.

`strategy_metrics.csv` contains the exact expected payoff, simulated mean, sample standard deviation, standard error, pointwise normal-approximation 95% confidence interval for the mean, probability of strictly positive net payoff, trade and expiration rates, missed-success rate conditional on latent success, mean elapsed time, information expenditure and source-use frequencies. The intervals quantify Monte Carlo uncertainty only, not uncertainty about the assumptions, market calibration, or multiplicity across comparisons. `paired_differences.csv` contains paired Monte Carlo differences and intervals. The largest absolute standardized Monte Carlo deviation from an exact mean was about 1.64 standard errors across the 30 policy/scenario combinations. This is a useful implementation check, not a formal proof of correctness; the analytical tests provide complementary checks.

## Limitations and extensions

- **No empirical claim:** prices, news data, and fills are not calibrated from actual markets. All numerical results are synthetic and parameter-dependent.
- **Risk-neutral, single opportunity:** payoff utility is linear and trading ends the episode. Position sizing, inventory, overlapping opportunities, capital constraints and risk aversion are outside scope. A risk-averse objective would generally require accounting for sunk costs/wealth in the state.
- **Latent static outcome and reliability:** information dependence is one persistent common-bit construction; dynamic hidden regimes, nonstationary likelihoods or latent-state-dependent expiration require a richer model.
- **Discrete time:** each source takes one step; different information latency distributions would motivate a semi-Markov model.
- **Finite ambiguity set:** robustness is with respect to the explicitly defined scenarios, not a statistically calibrated or continuous uncertainty set. The certificate is numerical and model-specific.
- **Computation:** the count-state solver grows combinatorially with horizon and source count. Posterior multiplication can underflow for very large horizons. Use a log-space implementation, pruning, or approximate POMDP algorithms before scaling.
- **Baseline design:** fixed wait and confidence levels are illustrative rather than optimized. A further experiment could tune these policies on a prespecified design scenario and evaluate on separate stress scenarios.

A useful next extension is to estimate signal likelihoods and opportunity hazard from a clearly defined real or simulated event stream, hold out calibration and evaluation periods, and investigate whether the model's policy improves economically meaningful execution decisions after realistic costs. That is not claimed to have been performed here.
