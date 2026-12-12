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
