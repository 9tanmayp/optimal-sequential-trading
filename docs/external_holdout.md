# Independent historical holdout — locked protocol

This protocol was committed **before accessing the October results**. The June pilot, its empirical state space, probability shrinkage, fee and waiting-cost grid, and validation selection rule remain frozen. No October data enter parameter estimates or comparator selection. The purpose is to test generalization across dates and an independent quote recorder, not to maximize a backtest.

Data: [PolyOrderbooks, Polymarket BTC 5-Minute Up/Down Order Books: 250 ms L2 Depth](https://huggingface.co/datasets/polyorderbooks/polymarket-crypto-btc-5min-250ms-l2), CC BY 4.0, pinned revision `da05a396d41d8065dd3712ef9d6c18f1cf03e7dd`. Public archive claims 862 resolved markets, 2026-10-03 to 2026-10-06. Input SHA256 verified by the adapter. Only Up-token rows are used, so outcome orientation is explicit. Scheduled contract end is not a timestamp of public settlement availability; no October outcomes are ever used to train. Use the same 60/120/180-second anchors and 45-second freshness limit. Since recorded timestamps are floored to 250ms, a bucket must finish before the decision. Crossed/locked/empty books and ambiguous duplicate timestamps are invalid; never replace the latest invalid observation with a prior convenient one. The different recorder and stricter quote validity may change availability and are part of the transfer problem.

Primary friction scenario: 1 cent hypothetical entry charge, no waiting charge. Also report the entire June friction grid and daily breakdowns, with paired 30-minute block resampling as a descriptive uncertainty estimate. Compare frozen DP to the strongest June-validation-selected simple policy and abstention. Report the same Brier score benchmark as June. The external sample is still one asset and approximately three days, and cannot establish durable performance. Quotes are not fills. No real-money trading.

## Reproduction

```bash
pip install pandas==2.2.3 pyarrow==19.0.1 numpy==2.2.4
python scripts/external_panel.py --download --parquet /tmp/btc.parquet --output /tmp/external_panel.json
node scripts/empirical.mjs --holdout /tmp/external_panel.json
```

The raw input is about 207 MB and is not redistributed in this repository. An independent GitHub Actions workflow runs the pinned evaluation and publishes JSON output. Report results irrespective of sign.

## Executed independent holdout: results

The [independent GitHub Actions run](https://github.com/9tanmayp/optimal-sequential-trading/actions/runs/48971850454) successfully downloaded and verified the pinned file, constructed the as-of panel, ran the unchanged June-trained model and published the output. The full machine-readable output from that run is committed at [external_holdout.json](../results/empirical/external_holdout.json). No optimization or parameter selection was performed on the October outcomes.

- 862 non-overlapping contracts from 2026-10-03T13:55:00.000Z to 2026-10-06T13:45:00.000Z; 752, 681 and 605 reachable quote paths at the three stages.
- At the prespecified primary friction setting, DP mean hypothetical payoff was -0.02024 USD per eligible contract; the June-validation-selected myopic comparator achieved -0.01749. Paired difference -0.00275; descriptive 30-minute block interval [-0.00659, 0.00116], 145 blocks. Abstaining achieved zero.
- Every DP friction scenario had a negative mean, including the zero-charge/zero-wait setting. All non-abstention policy means in the October grid were negative. The June DP advantage in the primary setting did not transfer to the independent October sample.
- The raw market midpoint was better calibrated than the fitted probability model at every decision stage by held-out Brier score. This is a forecast-accuracy comparison, not a causal information-value result.

### All friction scenarios

| Assumed entry charge | Assumed wait cost | June-validation comparator | October DP | October comparator | Paired difference | 30-min block interval |
|---:|---:|---|---:|---:|---:|---|
| 0.00 | 0.0000 | myopic | -0.00817 | -0.00654 | -0.00162 | [-0.00511, 0.00128] |
| 0.00 | 0.0025 | myopic | -0.00806 | -0.00537 | -0.00269 | [-0.00754, 0.00157] |
| 0.01 | 0.0000 | myopic | -0.02024 | -0.01749 | -0.00275 | [-0.00659, 0.00116] |
| 0.01 | 0.0025 | myopic | -0.01755 | -0.01767 | 0.00012 | [-0.00217, 0.00280] |
| 0.02 | 0.0000 | myopic | -0.02494 | -0.02635 | 0.00140 | [-0.00364, 0.00653] |
| 0.02 | 0.0025 | myopic | -0.02977 | -0.02796 | -0.00182 | [-0.00454, 0.00058] |
| 0.05 | 0.0000 | myopic | -0.04300 | -0.04343 | 0.00043 | [-0.00205, 0.00317] |
| 0.05 | 0.0025 | myopic | -0.04422 | -0.03951 | -0.00471 | [-0.00916, -0.00022] |

### Forecast accuracy (lower Brier score is better)

| Stage | Reachable contracts | Market midpoint | Frozen model |
|---|---:|---:|---:|
| 1 | 752 | 0.19682 | 0.20626 |
| 2 | 681 | 0.15587 | 0.16387 |
| 3 | 605 | 0.11316 | 0.11920 |

### Primary scenario by opening date (UTC)

| Date | Contracts | DP | Myopic |
|---|---:|---:|---:|
| 2026-10-03 | 121 | -0.03512 | -0.02851 |
| 2026-10-04 | 288 | -0.03351 | -0.02753 |
| 2026-10-05 | 288 | 0.00528 | 0.00604 |
| 2026-10-06 | 165 | -0.03073 | -0.03297 |

### Interpretation and limits

The empirical extension changes the original research question from a fixed-payoff, correctly specified Bayesian decision problem to a coarse policy-replay problem with dynamically repriced entry costs. The original theoretical optimality guarantee only holds under its stated model; a learned approximate Bellman rule need not beat a simpler rule out of sample. Price-based probability estimation is particularly limited because the market itself is a strong forecast baseline. The October experiment shows a lack of transfer, not proof that all sequential decision methods fail. The two data sources have different capture granularity and quote validity conventions; therefore recorder effects and regime change cannot be separately identified. Quotes were never proven executable, fees are hypothetical, no top-level depth or latency-adjusted fills are modeled, and only one asset/contract family is tested. With approximately three external days, the 145-block interval must not be interpreted as a confidence interval over independent days or future markets. No statistical or economic trading edge is claimed.
