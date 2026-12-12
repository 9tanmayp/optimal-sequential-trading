# Optimal Sequential Trading under Costly Information Acquisition

**When does another observation justify its cost, and when is a simple trading rule almost as good as optimal planning?**

This project solves a finite-horizon Bayesian stopping problem with competing information sources, execution fees, decay and expiration. It compares exact dynamic programming with deliberately competitive simpler policies, then tests robustness and informative quote survival. The original experiments are synthetic; their results are expected net payoff units, not real-market returns. A separate empirical pilot uses real historical prediction-market quotes.

## Empirical extension — historical Polymarket pilot

The project now includes a reproducible **one-day historical quote-replay study** using all 288 non-overlapping five-minute BTC prediction contracts from the public Marketlens archive (2026-06-15 UTC). It tests the value of waiting when the execution price changes with public information. Chronological training/validation/test splits, settlement-label embargoes, timestamp-safe quote selection, calibration benchmarks, hypothetical friction sensitivity and paired block resampling are implemented. The result is a pilot, not evidence of executable alpha; quotes can be stale and no actual fills are modeled.

[Empirical methodology and actual results](docs/empirical.md) · [machine-readable results](results/empirical/pilot.json) · [reproducible code](scripts/empirical.mjs) · [derived dataset](data/empirical/polymarket_5m_20260615.json).

At a hypothetical 1¢ charge and zero wait cost, the test mean is -0.04694 USD per contract for DP versus -0.06139 for the validation-selected simpler baseline (myopic). The paired difference is 0.01444; one day is not enough to establish generalization. Reproduce offline with `node scripts/empirical.mjs --check` (Node 20+).

### Independent historical validation

The June model was frozen before an additional out-of-sample evaluation of **862 contracts** from an independently captured PolyOrderbooks archive (3–6 October 2026). Across both archives, the empirical study covers **1,150 contracts**. The second sample's market-midpoint forecasts outperformed the fitted model at all three observation stages; the learned DP policy had negative hypothetical mean payoff in every tested friction setting. At the primary one-cent setting, its mean was −2.02¢ per eligible contract versus −1.75¢ for the validation-selected myopic comparator. This is a negative result, not a trading signal.

![Independent validation comparison](results/empirical/holdout.svg)

[Locked holdout protocol and executed results](docs/external_holdout.md) · [machine-readable external results](results/empirical/external_holdout.json) · [successful independent CI run](https://github.com/9tanmayp/optimal-sequential-trading/actions/runs/48971850454).

## Synthetic key findings

| Nominal policy | Expected net payoff |
|---|---:|
| Execute immediately | 19.0000 |
| Best predetermined source schedule | 29.1603 |
| Best fixed-source confidence rule | 29.1603 |
| Adaptive one-step lookahead | 29.1603 |
| Exact dynamic programming | **29.3235** |

- **Strong baselines matter:** buying one premium signal captures 98.4% of the attainable improvement over immediate execution. Full DP adds only 0.1632 units (approximately 0.56%).
- **Planning is often unnecessary:** in 298 of 324 parameter combinations the best simpler policy is within 0.1 units of DP. The largest observed margin is 1.427 units, when premium information is costly and expiration risk is relatively low.
- **Robustness is conditional:** on 27 synthetic scenarios outside the five-model ambiguity set, the nominally tuned simpler policies outperform both nominal and minimax DP on mean and worst-case payoff.
- **Survival can be information:** in a separate simulated quote-event experiment, modeling outcome-dependent cancellation improves held-out mean payoff by 0.558 units (paired 95% Monte Carlo interval 0.332 to 0.784).

![Distribution of the value of multi-step planning](results/competitive_margin.png)

## Research and reproducibility

- [Competitive benchmarks, stress tests and new results](docs/extended_results.md)
- [Mathematical formulation: Bayesian recursion, stopping-region proof, minimax LP and informative survival](docs/model.md)
- [Original sensitivity and Monte Carlo experiments](docs/results.md) · [policy map](results/policy_map.png) · [interactive one-step calculator](docs/interactive.html) (download and open locally)
- [Executed notebook for the original experiments](notebooks/research_walkthrough.ipynb) · [test suite](tests) · [CI](https://github.com/9tanmayp/optimal-sequential-trading/actions)

```bash
python -m pip install -e ".[dev]"
pytest -q
python -m sequential_trading.experiments --episodes 40000 --seed 20261205
python -m sequential_trading.extended
```

Python 3.10+; pinned original numerical dependencies in [requirements-repro.txt](requirements-repro.txt). For interactive notebooks install the optional `notebook` extra.

The exact count-state solver, belief-grid solver, simulation, minimax policy generation and new benchmark experiments are in [src/sequential_trading](src/sequential_trading). The research is grounded in Wald's sequential testing, Arrow–Blackwell–Girshick's decision theory, and finite-horizon POMDPs; it claims no new general theorem or empirical trading edge.
