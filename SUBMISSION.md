Submission Header: Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration
Candidate Name: Jay Parag Chhichhia
Institution & Roll Identifier: VIT Chennai | 23BCE1872
GitHub Repository Link: https://github.com/Jay14090/yubi-p2-jay-parag-chhichhia-23bce1872
Target Commit Hash: da1b6c83b0c1fa853746b2c341a52f5fc0706c6c

## 1. Problem Definition

Most Indian corporate bonds trade a few times a year. Lantern values every bond daily (clean price, yield, z-spread) with 80/90/95% intervals of measured coverage, a grade, drivers and comparables, using only information known on the valuation date.

## 2. Solution Approach with usecase

- **Valuation desk:** `lantern value --as-of D`; grades C/D and flags (`rating_matrix_fallback`, `post_rating_action`) mark prices needing review.
- **Risk team:** interval width and effective observations quantify model risk; `lantern stress` replays rate, credit, sector and liquidity shocks.
- **Pricing service:** one ISIN in 25 ms (p50).

Trade-offs (`docs/adr`): state-space over pure ML, so a trade updates related bonds the same day with closed-form variance; maximum likelihood over MCMC for the run-time budget; conformal calibration instead of Gaussian assumptions.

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

All 14 invariants (`docs/invariants.md`) have named tests, Hypothesis where applicable: future-data append changes nothing; byte-identical reruns; QuantLib parity; rating monotonicity; bounded outlier influence; truth isolation by import scan; no NaN in outputs. Edge cases: never-traded bonds, cold-start issuers, issuer default, amortising and step coupons, holiday maturities, stubs, malformed rows (quarantined). Runs are single-process and deterministic (BLAS capped at 4 threads).

## 6. Empirical Benchmarks & Performance Metrics

i7-12650H, 16 GB, Windows 11, Python 3.12; `bench/results.json`. Synthetic sample, misspecified (AR(1) factors, jumps, regimes): 1,500 bonds, 250 issuers, 520 days, 29,277 modelled trades. Test block 4,576 trades; bps.

| method | MAE | MAE vs truth | cover 90 | width 90 | CRPS |
|---|---|---|---|---|---|
| Lantern, Mondrian | 17.25 | 10.16 | 0.882 | 65.7 | 12.59 |
| Lantern, ACI | 17.25 | 10.16 | 0.901 | 72.5 | – |
| last trade | 25.37 | 20.50 | 0.877 | 97.0 | – |
| rating matrix | 38.66 | 35.34 | 0.844 | 136.0 | – |
| GBM, Gaussian | 28.13 | 23.89 | 0.927 | 136.0 | 20.89 |

ACI 90% coverage: AAA 0.889, AA 0.923, A 0.907, BBB 0.915, HY 0.810; staleness 90d+ 0.947; cold-start issuers 0.94. That test block informed two design choices, so three untouched markets (seeds first run after the freeze) are the clean check: MAE 15.42 (truth 6.90) vs last trade 22.97 and GBM 23.75; 90% coverage Mondrian 0.913, ACI 0.900; CRPS 11.46 vs 19.47. QuantLib parity: max clean difference 1.0e-9 per 100. Offline Docker run 49 s. 100k bonds: fit 9.4 s, valuation 2.8 s (27,021 bonds/s); 20k bonds × 750 days with maximum likelihood: fit 135 s.

## 7. Trade-Off Analysis & Scalability Limits

At 100k bonds the filter costs 344 µs per trade (4.8 s per 250-day pass); maximum likelihood (49 passes, about 4 min) is the bottleneck, then the O(n_s² n_i) daily covariance term. Remediation: issuer-partitioned trade stream (Kafka) into sharded filters; a coordinator owning market and sector factors with periodic reconciliation; weekly batch refits with model registry and shadow evaluation; incremental conformal windows; Numba pricing for 1M+ bonds; Parquet/ClickHouse output.

Limits: Mondrian HY coverage 0.78 (calibration-to-test drift breaks exchangeability); ACI's bound assumes unclipped levels; Wilson intervals ignore same-day clustering; maximum likelihood is early-stopped; stress coverage averages over unaffected trades; options valued to maturity; no ex-coupon periods; day-count fallback and holiday calendar need verification.

## 8. AI Assistance Audit Log

Claude Code assisted with code, tests and docs; every change was checked against tests, QuantLib and hidden truth. `docs/ai-audit-log.md` records eleven real incidents, e.g.:
- **ACI** stepped once per daily batch, cutting the learning rate about 60-fold (about 100-day recovery). Fixed: per-observation steps, with a test.
- **Absolute-error loss** silently broke HGB monotone constraints (scikit-learn re-estimates leaves). Fixed: squared loss on winsorised targets; the config validator rejects the combination.
