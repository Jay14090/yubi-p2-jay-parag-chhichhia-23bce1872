Submission Header: Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration
Candidate Name: Jay Parag Chhichhia
Institution & Roll Identifier: VIT Chennai | 23BCE1872
GitHub Repository Link: https://github.com/Jay14090/yubi-challenge-jay-chhichhia
Target Commit Hash: <filled at freeze>

## 1. Problem Definition

Most Indian corporate bonds trade a few times a year. Lantern values every bond daily (clean price, yield, z-spread) with 80/90/95% intervals of measured coverage, a grade, drivers and comparables, using only information known on the valuation date.

## 2. Solution Approach with usecase

- **Valuation desk:** `lantern value --as-of D`; grades C/D and flags (`rating_matrix_fallback`, `post_rating_action`) mark prices needing review.
- **Risk team:** interval width and effective observations quantify model risk; `lantern stress` replays rate, credit, sector and liquidity shocks.
- **Pricing service:** one ISIN in 33 ms (p50).

Trade-offs (`docs/adr`): state-space over pure ML, so a trade updates related bonds the same day with exact variance; maximum likelihood over MCMC for the run-time budget; conformal calibration instead of Gaussian assumptions.

## 3. User Interface Design

`make run` writes a static `report.html` (inline SVG, no server): searchable universe table; bond drill-down (80/90/95% bands, trades sized by notional, rating changes, decomposition, comparables); calibration (reliability, PIT, coverage by staleness, ACI path); baselines; stress; sanity; metadata.

## 4. System Architecture & Technical Approach

- **Curve:** Nelson-Siegel-Svensson (Gauss-Newton); parameter covariance enters valuation variance.
- **Spreads:** y = h'x + b + e, e ~ N(0, a + c/q^β) for trade size q; x = random walks for rating × tenor node (level-scaled volatility), sector, issuer; b = bond effect.
- **Filter:** Kalman, predict-then-update daily; 8σ gate, 3σ Huber. Above 600 issuers a factor covariance (exact systematic, cross and issuer blocks; PSD by construction).
- **ML:** monotone HistGradientBoosting prior for b and scale model.
- **Calibration:** normalised split conformal (quantile ⌈(n+1)α⌉), Mondrian staleness × rating with back-off; ACI per observation (γ = 0.005).
- **Intervals:** spread bounds repriced exactly through cash flows (`docs/model.md`).

## 5. Invariants, Concurrency & Edge Conditions

All 14 invariants (`docs/invariants.md`) have named tests, Hypothesis where applicable: future-data append changes nothing; byte-identical reruns; QuantLib parity; rating monotonicity; bounded outlier influence; truth isolation by import scan; no NaN in outputs. Edge cases: never-traded bonds, cold-start issuers, defaults, amortising and step coupons, holiday maturities, stubs, malformed rows (quarantined). Runs are single-process and deterministic (BLAS capped at 4 threads).

## 6. Empirical Benchmarks & Performance Metrics

i7-12650H, 16 GB, Windows 11, Python 3.12; `bench/results.json`. Synthetic sample: 1,000 bonds, 520 days, 29,277 trades, deliberately misspecified (AR(1) factors, jumps, regimes). Test block 4,576 trades; bps.

| method | MAE | MAE vs truth | cover 90 | width 90 | CRPS |
|---|---|---|---|---|---|
| Lantern, Mondrian | 17.25 | 10.16 | 0.881 | 66.3 | 12.60 |
| Lantern, ACI | 17.25 | 10.16 | 0.901 | 71.5 | – |
| last trade | 25.37 | 20.50 | 0.877 | 97.0 | – |
| rating matrix | 38.66 | 35.34 | 0.844 | 136.0 | – |
| GBM, Gaussian | 28.13 | 23.89 | 0.829 | 97.5 | 20.76 |

ACI 90% coverage: AAA 0.889, AA 0.921, A 0.908, BBB 0.925, HY 0.796; staleness 90d+ 0.952; cold-start issuers 0.94; after each of five stress shocks 0.902–0.903. QuantLib parity: max clean difference 1.0e-9 per 100. Offline Docker run 55 s (warm build 30 s). 100k bonds: fit 17.1 s, valuation 5.1 s (14,743 bonds/s); 20k bonds × 750 days with maximum likelihood: fit 216 s.

## 7. Trade-Off Analysis & Scalability Limits

At 100k bonds the filter costs 565 µs per trade (7.9 s per 250-day pass); maximum likelihood (about 49 passes over 200 days, roughly 5 min) is the bottleneck, then the O(n_s² n_i) daily covariance term. Remediation: issuer-partitioned trade stream (Kafka) into sharded filters; a coordinator owning market and sector factors with periodic reconciliation; weekly batch refits with model registry and shadow evaluation; incremental conformal windows; Numba pricing for 1M+ bonds; Parquet/ClickHouse output.

Limits: HY coverage 0.80 (calibration-to-test drift breaks exchangeability); embedded options flagged but valued to maturity; no ex-coupon periods.

## 8. AI Assistance Audit Log

Claude Code assisted with code, tests and docs; every change was checked against tests, QuantLib and hidden truth. `docs/ai-audit-log.md` records seven real incidents, e.g.:
- **ACI** stepped once per daily batch, cutting the learning rate about 60-fold (about 100-day recovery). Fixed: per-observation steps, with a test.
- **Absolute-error loss** silently broke HGB monotone constraints (scikit-learn re-estimates leaves). Fixed: squared loss on winsorised targets; the config validator rejects the combination.
