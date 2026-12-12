# Empirical prediction-market pilot: value of waiting under repricing

**Research status:** one-day exploratory historical quote replay, not an investment recommendation or an executable trading strategy. The synthetic study remains the mathematical foundation. This extension tests the economics of waiting when the entry price itself changes. It does not claim alpha or fills.

## Dataset and provenance

Data: **Marketlens, https://marketlens.trade**, CC BY 4.0, [public archive](https://github.com/marketlenstrade/polymarket-historical-data/tree/6eb9b8efda545eddafb2a8f75acb4bcbca6db019/bitcoin-5m-15m-hourly-2026-06-15), [license](https://github.com/marketlenstrade/polymarket-historical-data/blob/6eb9b8efda545eddafb2a8f75acb4bcbca6db019/LICENSE). Source commit `6eb9b8efda545eddafb2a8f75acb4bcbca6db019`. Files markets.csv (Git blob bc6e6a54cafa0e9d31b11f3404ed763f6d6b954c) and snapshots.csv (Git blob cb1a9057b330826528aa1bf3b2c1c002ca7c9c75). [Order-book convention](https://marketlens.trade/docs/orderbook): YES-centric quotes; Up is outcome index zero in the selected Up|Down contracts. The committed panel is a derived subset, not raw level-2 data. No exchange accounts, credentials or paid data needed.

Cohort: all 288 non-overlapping BTC five-minute contracts opening on 2026-06-15 UTC. The archive also contains overlapping 15-minute and hourly contracts, intentionally omitted. Labels are actual Up/Down settlements, not inferred from closing prices. No filtering by eventual volume or favorable outcomes. Schedule: 60, 120 and 180 seconds after open; choose latest snapshot at or before each decision, max age 45 seconds. Both sides of the quote must be present, uncrossed, and in range. An invalid or missing latest snapshot ends that replay path; never backfill a more convenient older quote. This is data availability, not physical market expiration. No assumption that the last sampled quote remained executable.

Training / validation / test: 143 / 71 / 72 contracts; 2 boundary contracts embargoed because their outcome was not yet known at the next split. UTC cutoffs 12:00 and 18:00. Train labels must be available before validation starts; validation labels before test starts. All methods freeze on training; validation chooses the strongest simpler comparator separately for each friction scenario. Test results are reported for every predeclared scenario, not selected by test performance.

| Split | Stage 1 observed | Stage 2 reachable | Stage 3 reachable |
|---|---:|---:|---:|
| train | 67 | 46 | 43 |
| validation | 29 | 23 | 21 |
| test | 41 | 29 | 26 |

## Approximate empirical Bellman recursion

The state is (decision stage, midpoint quintile). The mark is (bid+ask)/2. This deliberately small state is a coarse approximation, not an assumption that market prices are exact sufficient statistics. For each stage and bin, estimate outcome probability with 20 pseudo-observations centered on the *training* mean midpoint; unseen bins fall back to the current midpoint, with no learned continuation. The midpoint itself is an explicit probability benchmark.

For an observed ask a and fitted probability p, the expected entry value is p-a-f. The realized hypothetical settlement payoff is Y-a-f. Abstention pays zero. Here f is an assumed per-contract charge, not the exchange's actual fee schedule. Waiting costs c and advances one stage. A missing next observation contributes zero continuation payoff. Estimate the conditional continuation value as the training-cell mean of next-state value, less c. Backward induction maximizes zero, immediate expected value and this continuation estimate. Myopic planning uses next-stage stop value instead of full continuation. Fixed-stage baselines wait until stage 1, 2 or 3, then use the same fitted entry rule. Abstention is a baseline too. The model uses only one side of the contract; no short selling, portfolio optimization, order placement or capital simulation.

The key distinction from the synthetic model is that price moves while information arrives. Price and probability move together; improved forecasts do not guarantee improved economic value.

## Actual pilot output

Units: USD per eligible contract, including abstentions and missing quote paths. These are **hypothetical quote-based settlement values**, not realized returns. Quote sampling, hypothetical charges, one-contract size, unmodeled latency, and lack of executable depth invalidate any claim of fill-adjusted P&L.

| Charge | Wait cost | Validation-selected baseline | Test DP mean | Test baseline mean | Paired difference | 30-min block bootstrap interval |
|---:|---:|---|---:|---:|---:|---|
| 0.00 | 0.0000 | myopic | -0.05875 | -0.05778 | -0.00097 | [-0.02153, 0.02014] |
| 0.00 | 0.0025 | myopic | -0.05958 | -0.05851 | -0.00108 | [-0.02167, 0.02000] |
| 0.01 | 0.0000 | myopic | -0.04694 | -0.06139 | 0.01444 | [0.00000, 0.03611] |
| 0.01 | 0.0025 | myopic | -0.06222 | -0.06222 | 0.00000 | [0.00000, 0.00000] |
| 0.02 | 0.0000 | myopic | -0.02042 | -0.04625 | 0.02583 | [0.00389, 0.05236] |
| 0.02 | 0.0025 | myopic | -0.03250 | -0.04715 | 0.01465 | [0.00000, 0.03663] |
| 0.05 | 0.0000 | myopic | -0.03417 | -0.03125 | -0.00292 | [-0.00875, 0.00000] |
| 0.05 | 0.0025 | myopic | -0.03260 | -0.03361 | 0.00101 | [-0.01927, 0.02229] |

Fixed0/1/2 denote entry decision at the first/second/third scheduled observation respectively. Bootstrap: 2,000 deterministic resamples of 30-minute test blocks, paired on contract ID; very few blocks, so intervals are descriptive, not robust evidence of statistical significance. All costs in the table are hypothetical sensitivity parameters.

Forecast calibration on the same reachable test contracts:

| Stage | n | Market midpoint Brier | Shrunk empirical model Brier |
|---|---:|---:|---:|
| 1 | 41 | 0.21690 | 0.23155 |
| 2 | 29 | 0.24678 | 0.25968 |
| 3 | 26 | 0.17841 | 0.17359 |

Full validation and test metrics, action counts, availability and training-cell counts are in [pilot.json](../results/empirical/pilot.json). The reported sample is a single day; dependence, regime shifts, stale quotes, omitted information sources and approximation error are substantial. Even positive results cannot establish a durable edge. The data are retrospectively selected by a public archive, not a random sample. The study does not infer a causal value for external forecasts, because it observes only public order-book prices. A genuine follow-up needs independent dates, preferably different event families (e.g. weather), point-in-time external forecasts, execution latency and top-level executable depth. Do not select or tune that follow-up based on the test result here.

## Reproduce

Node.js 20+ (dependency-free empirical module; existing synthetic Python package unchanged).

```bash
node scripts/empirical.mjs --check
node scripts/empirical.mjs --refresh
node scripts/empirical.mjs
```

The first command runs six invariant checks and independently recomputes the committed output from the pinned derived panel. The optional refresh fetches the two original public CSV files at their immutable commit and reconstructs the panel. Data rows carry market ID, UTC epoch milliseconds for open/close/resolution, binary settlement label, and three quote triples [source timestamp, bid, ask] or null. The analysis module is also executable without network access.

## What to be able to explain

1. Why the appropriate immediate expected payoff is p-a-f, rather than a fixed reward.
2. Why a later observation can improve forecasts without increasing expected net value.
3. Why the state is an approximation and why small samples motivate shrinkage.
4. Why selecting a strategy on the test set creates selection bias.
5. Why quote-based replay is not a fill simulator and what data would close that gap.
6. What the paired differences mean and why one day cannot establish an edge.

