# Optimal Sequential Trading under Costly Information Acquisition

**A finite-horizon Bayesian decision problem with optimal stopping, competing information sources and model uncertainty.**

> When should a trader execute an opportunity on imperfect information, and when is it worth paying or waiting for more evidence?

This project studies that question in a controlled mathematical environment. Rather than fitting a price predictor or optimizing a historical backtest, it constructs an explicit decision model, derives a Bellman recursion, computes optimal policies, and evaluates their sensitivity to information costs, expiration, and model misspecification. All data are synthetic; the results are model-conditional, not evidence of live trading profitability.

## Principal findings

Under the nominal five-step model (initial success probability 0.60, gross gain/loss 100, transaction fee 1), optimal information acquisition produces an expected net payoff of **29.32**, compared with **19.00** from immediate execution. The advantage comes from selectively acquiring information and rejecting sufficiently unfavorable trades, not from predicting market prices.

| Strategy | Exact expected payoff | Monte Carlo mean | Mean elapsed steps | Mean information spend |
|---|---:|---:|---:|---:|
| Immediate execution | 19.00 | 19.10 | 0.00 | 0.00 |
| Fixed two-signal waiting | 18.15 | 18.25 | 1.90 | 4.75 |
| Confidence threshold | 18.69 | 18.68 | 3.08 | 7.69 |
| Bayesian optimal stopping | **29.32** | 29.35 | 1.64 | 9.42 |
| Minimax robust stopping | 28.77 | 28.74 | 0.96 | 8.65 |
| Equal-weight Bayesian ensemble | 29.32 | 29.35 | 1.64 | 9.42 |

Monte Carlo: 40,000 independent episodes per strategy and scenario, seed 20261205 (common random numbers across strategies within each scenario). Expected payoffs are exact recursive evaluations; the timing and spend columns above are simulated means. See [all metrics](results/strategy_metrics.csv) and [paired differences](results/paired_differences.csv) for uncertainty intervals, expiration, trade rates and missed profitable outcomes.

![Optimal action by belief and time](results/policy_map.png)

The five-step nominal policy begins with abstention at very low confidence, then waiting, a cheap signal, a premium signal, and finally trading. At elapsed time 3, cheap information reappears near the upper trading boundary. Thus, the stopping regions have a simple structure under the stated assumptions, but **the optimal choice among sources need not be monotone in confidence**.

## Mathematical model

Let the unknown trade outcome be binary ($Y=0$ or $Y=1$) with posterior probability $p=\Pr(Y=1\mid\mathcal{F}_t)$. A successful trade yields $Gd^t-f$ and an unsuccessful one yields $-L-f$, where $d\in[0,1]$ is opportunity decay and $f$ is a transaction fee. Trading immediately has expected payoff

```math
g_t(p)=p(Gd^t-f)-(1-p)(L+f).
```

At each nonterminal time the trader can trade, abstain, wait for a free but noisy signal, or purchase a signal from a menu of sources. Source $j$ has cost $c_j$, expiration probability $h_j$ and binary observation likelihoods. Costs are paid before expiration; if the opportunity expires, the decision ends with no trade and no refund.

For conditionally independent symmetric signals with accuracy $a_j$,

```math
q_j(p)=pa_j+(1-p)(1-a_j),\quad p_j^+=\frac{pa_j}{q_j(p)},\quad p_j^-=\frac{p(1-a_j)}{1-q_j(p)}.
```

At the deadline, $V_H(p)=\max(0,g_H(p))$. At earlier steps:

Define the continuation value for source $j$ as

```math
C_{t,j}(p)=-c_j+(1-h_j)[q_j(p)V_{t+1}(p_j^+)+(1-q_j(p))V_{t+1}(p_j^-)].
```

The optimal value is then

```math
V_t(p)=\max(0,g_t(p),C_{t,1}(p),\ldots,C_{t,J}(p)).
```

Zero-probability branches are omitted. The implementation also generalizes the belief from a scalar to a probability vector over a latent outcome, a persistent shared information bit and an uncertain signal regime. The posterior over these variables is updated jointly rather than treating correlated signals as independent.

See [the full derivation and threshold proof](docs/model.md), including the exact state representation, the grid approximation, the value-of-information argument, and the robust minimax formulation.

### One-step sanity check

With payoff +100/−100, prior 0.60, signal accuracy 0.80, cost 5 and expiration probability 0.19:

- Act now: **20.00**.
- Acquire, then act optimally: **27.40**.
- Optimal decision: acquire information.

The closed form, exhaustive one-step policy enumeration and dynamic program agree in automated tests. Open [`docs/interactive.html`](docs/interactive.html) locally in a browser to change the four inputs and see the decision switch; the Python equivalent is `sequential_trading.one_step.one_step`.

## Experiments

| Research question | Method | Output |
|---|---|---|
| When should a trader stop? | 4,001-point belief grid and exact DP checks | [policy map](results/policy_map.png), [thresholds](results/thresholds.csv) |
| When is premium information worth buying? | 2,050 cost/accuracy combinations | [phase diagram](results/premium_phase.png), [data](results/premium_sweep.csv) |
| Does greater accuracy imply faster decisions? | Exact recursion for 50 accuracies | [timing curve](results/accuracy_timing.png), [data](results/accuracy_timing.csv) |
| How does dependence reduce information value? | Fixed marginal accuracy, variable conditional correlation | [correlation experiment](results/correlation.png), [data](results/correlation.csv) |
| How do costs and expiration affect forced waiting? | 100 combinations of accuracy and hazard | [delay experiment](results/delay_cost.png), [data](results/delay_cost.csv) |
| What happens when the assumed model is wrong? | 323 prior/accuracy combinations; oracle regret | [regret heatmap](results/misspecification.png), [data](results/misspecification.csv) |
| Can robust stopping protect against model uncertainty? | Static five-scenario minimax game and LP bounds | [comparison](results/strategy_comparison.png), [certificate](results/robust_certificate.json) |

![Premium source choice](results/premium_phase.png)

### Robust stopping

A static adversary selects one of five possible data-generating scenarios before the episode. The trader may randomize over stopping policies at the start. A policy-generation algorithm solves a linear program over candidate policies, then uses a Bayesian dynamic program under the dual scenario weights to compute a best response. This gives a lower and an upper bound on the minimax value.

For the stated scenario set, the robust policy guarantees **17.2311** in expectation, versus **17.1175** for the nominal optimal policy, at a nominal-value cost of **0.5523**. The reported numerical optimality gap is below $10^{-8}$. This is a finite-scenario guarantee, not a guarantee under arbitrary misspecification. The modest improvement is reported rather than exaggerated.

![Comparison under different scenarios](results/strategy_comparison.png)

Read [the experimental report](docs/results.md) for precise assumptions, additional findings, and limitations.

## Reproduce the results

Python 3.10+ is supported. The checked-in results were generated with Python 3.13.5; the exact dependency versions are in `requirements-repro.txt`.

```bash
python -m venv .venv
# macOS / Linux:
source .venv/bin/activate
# Windows PowerShell (instead): .venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
pytest -q
python -m sequential_trading.experiments --episodes 40000 --seed 20261205 --output results
```

For the original experiment environment, install `requirements-repro.txt` before installing the project on Python 3.13. GitHub Actions runs the unit tests on push and pull request. See the [GitHub Actions test history](https://github.com/9tanmayp/optimal-sequential-trading/actions/workflows/tests.yml) for the latest results.

To inspect the research interactively, open [`notebooks/research_walkthrough.ipynb`](notebooks/research_walkthrough.ipynb) after installing the package in the notebook's Python environment. The notebook includes precomputed outputs and is also runnable from top to bottom.

Minimal example:

```python
from sequential_trading import Contract, Source, binary_model, ExactSolver

contract = Contract(horizon=5)
sources = (Source("wait", 0, .08), Source("cheap", 2.5, .10), Source("premium", 9, .12))
model = binary_model(contract, sources, p=.60, accuracy=[.56, .69, .86])
solver = ExactSolver(model)
print(solver.value())                         # 29.323478...
print(model.action_name(solver.action(model.root)))  # premium
```

## Repository structure

```text
src/sequential_trading/
  model.py          # contract, likelihoods, latent-state Bayes updates
  one_step.py       # analytical one-step value of information
  solver.py         # exact and belief-grid DP, benchmark policies, evaluation
  robust.py         # finite-scenario minimax LP and policy generation
  simulation.py     # Monte Carlo with common random numbers
  experiments.py    # reproducible research pipeline and plotting
notebooks/          # executed research walkthrough
results/            # numerical outputs, figures and optimality certificate
docs/               # theory, findings, limitations and standalone calculator
tests/              # analytical identities and numerical correctness checks
.github/workflows/  # continuous integration configuration
```

## Scope and limitations

The model is deliberately stylized: binary payoffs, one trade per opportunity, risk-neutral expected net utility, known contract terms, independent expiration, and finite-horizon decisions. Signal likelihoods are assumed within each scenario; real-market calibration, market impact, execution latency, inventory and risk aversion are not estimated. The exact solver is practical for short horizons and a small source menu, and is not a production execution engine. The grid policy is used only for scalar independent-signal beliefs. See [limitations and future work](docs/results.md#limitations-and-extensions).

**Background:** [Blackwell (1953), Equivalent Comparisons of Experiments](https://doi.org/10.1214/aoms/1177729032); [Smallwood & Sondik (1973), The Optimal Control of Partially Observable Markov Processes over a Finite Horizon](https://doi.org/10.1287/opre.21.5.1071). This repository applies standard decision theory to a synthetic sequential trading setting; it does not claim a new general theorem in optimal stopping.
