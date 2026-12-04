# Defense notes

Numbers come from `bench/results.json` (sample market, test block). Drills are in
`scripts/drill.sh` (section 2).

## 1. Questions

1. **Why a state-space model and not just gradient boosting?** Illiquid bonds need
   information from related bonds' trades, propagated the day it arrives, with a variance
   that grows with staleness. The Kalman filter does that in closed form; boosting does not
   (ADR 0001). The variance is exact for the factors; the bond effects' cross-covariance with
   them is dropped, which errs wide. GBM baseline MAE 28.1 bps against 17.3 for Lantern.
2. **What exactly does conformal guarantee?** For exchangeable calibration and test points,
   P(y in interval) >= level, marginally, in finite samples, with no distributional
   assumption (`calibration/conformal.py`). Mondrian makes it hold within each staleness x
   rating group.
3. **What does it not guarantee?** Coverage conditional on an individual bond or date, and
   anything under non-exchangeability. Time series break exchangeability, which is why the
   sample's HY bucket covers 0.78 instead of 0.90.
4. **Why does exchangeability fail and what does ACI do?** Regimes shift, so calibration
   errors stop resembling today's. ACI raises the level after misses and lowers it after
   covers; without clipping the average miss rate over T trades is within about
   1 / (gamma T) of the target under any shift (0.04 at T = 4,576), so the evidence is the
   measured coverage (ADR 0005). Test coverage: ACI 0.901, static Mondrian 0.882.
5. **Marginal vs conditional coverage?** Marginal averages over all bonds; conditional would
   hold per bond. Mondrian groups are a practical middle ground; the per-bucket tables in the
   report show where coverage is short.
6. **A bond that has never traded?** Its value is the systematic factors (market, sector,
   issuer) plus the ML prior for its bond effect, with the full prior variance of the bond
   effect: wide intervals, flag `issuer_curve`, `sector_proxy` or `rating_matrix_fallback`
   (`valuation._flags`). Cold-start issuers: MAE vs truth 12.9 against 19-35 bps for the
   baselines.
7. **An issuer default?** It arrives as a rating action to D: the issuer factor's variance
   jumps by notches x `rating_shock`, the bond moves to the HY market factor from the next
   day, and post-default trades update the issuer factor fast. The generator simulates HY
   defaults (2% a year) but none occurred in the sample, so the path is covered by
   `tests/edge/test_pipeline_edges.py::test_issuer_default_is_valued_finite_and_wide`.
8. **How is look-ahead avoided?** Snapshots cut every table at the as-of date; each day is
   predicted before it is used to update; ratings apply from the next day; MLE, the noise
   curve and the HGB models see the training block only. Proven by appending arbitrary
   future data and asserting identical valuations (INV-2,
   `tests/integration/test_full_pipeline.py`).
9. **Isn't the simulator just testing the model on its own assumptions?** No: it uses AR(1)
   factors, concave tenor curves, Student-t jumps, regime switching, a sector episode, a
   nonlinear unobservable liquidity premium and bad prints (ADR 0007). That
   misspecification found the HY volatility problem (incident 7).
10. **How would you validate on real data?** Same backtest on NSE/BSE trade reports: accuracy
    against next trades, coverage per bucket, PIT. Add an out-of-time year and a
    dealer-quote comparison where available.
11. **What breaks at 10x?** The dense covariance (fixed with the factor form: 280 s -> 9.4 s at
    20k bonds), then MLE (about 49 filter passes) and the single-process filter.
    Remediation: SUBMISSION.md section 7.
12. **Why map price intervals exactly?** Price is convex in spread; for a 15-year 8% bond
    the duration map misplaces both ends by more than 3 points. Exact repricing keeps
    coverage in price space (ADR 0006).
13. **Why random walks, not mean-reverting factors?** Mean reversion over a two-year window
    is weakly identified; random walks are conservative (variance grows) and the conformal
    layer corrects width. AR(1) is a config-level extension.
14. **Why size-dependent noise?** Retail-size prints are much noisier. R(q) = a + c/q^beta is
    estimated from same-day pairs; removing it raises MAE by 0.5 bps and MAE vs truth by
    0.9 bps (ablation).
15. **How are outliers handled?** 8-sigma gate (rejected, logged), 3-sigma Huber clip; INV-11
    bounds the effect of a single print. Removing gating widens intervals (81 vs 66 bps).
16. **Why is the ML gain small?** The filter already learns each traded bond's effect; the
    prior only matters for rarely traded bonds. It is reported as measured (ADR 0003).
17. **How are hyperparameters estimated?** Prediction-error likelihood of the filter over the
    last 200 training days, L-BFGS-B in log space (ADR 0002).
18. **What if the curve fit fails?** NSS -> NS -> carry forward, counted in the report;
    curve variance enters each bond's interval.
19. **How do you know the pricing is right?** QuantLib parity on thousands of random bonds and
    every convention, max clean-price difference about 1e-9 per 100 (INV-3).
20. **Why Mondrian back-off to rating first?** Score scale differs most across ratings; the
    scale model already absorbs staleness (ADR 0004).
21. **What does the grade mean?** A first-match rule on 90% width and effective observations
    (`calibration/intervals.py`); it is a ranking of reliability, not a probability.
22. **Is the factor covariance an approximation?** Yes: issuer-issuer covariances are implied
    through the systematic factors; the other blocks are exact and the matrix stays PSD
    (ADR 0009). As in the dense filter, the bond effects' cross-covariance is not carried. It is used only above 600 issuers and matches the dense filter on the sample.
23. **Determinism?** Seeds for generator, splits and HGB; stable sorts; BLAS threads capped;
    byte-identical outputs tested (INV-1).
24. **What is not handled?** Embedded options (flagged, valued to maturity), ex-coupon
    periods, floating-rate resets (flagged), intraday timing within a day.
25. **Why should a desk trust the interval?** Because it is checked: per-bucket coverage with
    binomial intervals on held-out trades, PIT, stress tests, and a live ACI level that
    shows whether recent intervals are covering.

## 2. Live-change drills (`bash scripts/drill.sh`)

Each drill changes only config or data, re-runs, and prints before/after values.

| # | Change | Expected |
|---|---|---|
| 1 | `calibration.headline_level` and levels to target 95% | 90% width about 66 bps -> 95% width about 82 bps; empirical coverage about 0.93-0.95 |
| 2 | Append a two-notch downgrade (AAA to AA) for the most active issuer on the last trade date; value the next day | its 80 bonds: spread 78.8 -> 149.0 bps, 90% width 42.6 -> 128.7 bps, flag `post_rating_action`; same-sector bonds unchanged until trades arrive (the sector factor moves only on evidence). If the issuer's trades that day are still at old levels, the inflated issuer variance lets them pull the factor back: the model follows prices, not labels |
| 3 | `lantern stress --scenario rate_shock` | prices fall about duration x 1%; spread coverage unchanged; static vs ACI weekly coverage printed |
| 4 | `lantern stress --scenario liquidity_drought` | mean 90% width rises and grades move from A/B to C/D over 30 days |
| 5 | One bond switched from semi-annual ACT/ACT to annual 30/360 | accrued and clean price change; checked against QuantLib |
| 6 | A new issuer with no history | wide interval, `sector_proxy` or `rating_matrix_fallback` flag, grade C/D |

## 3. Known limitations (say them before being asked)

- **The sample test block shaped the design.** Level-scaled volatility and the rating-first
  Mondrian back-off were added after looking at HY test coverage (audit log, incident 7).
  The clean out-of-sample check is the untouched-markets table in `bench/results.md`: seeds
  first run after the configuration was frozen.
- **Wilson intervals assume independent trades.** Misses cluster by day and issuer, so the
  true uncertainty of each coverage figure is wider than the printed interval.
- **Maximum likelihood is early-stopped.** `mle_max_iter` = 5 L-BFGS-B iterations (about 49
  filter passes with finite-difference gradients) fits the run budget; the optimiser has not
  converged. Conformal calibration absorbs the resulting
  width error; the point estimate is the cost.
- **The scale model is trained on the training block's one-step-ahead errors.** They are
  causal, but the hyperparameters and the ML prior were fitted on the same block, so the
  errors can understate the scale out of sample; the conformal multipliers, fitted on the calibration block,
  correct the level but not the shape.
- **Stress coverage is diluted.** Post-shock coverage averages over all test trades, most of
  them unaffected by a sector or credit shock; `rate_shock` moves the curve, not z-spreads, so
  spread coverage is unchanged by construction and the scenario tests the pricing path.
- **Benchmark tiers hold the trade count fixed.** Every 250-day tier has about 15k trades
  whatever its size, so the 100k tier measures a much sparser market than the sample and does
  not exercise a real 100k universe's trade volume (the 750-day tier triples it).
- **Conventions to verify.** The day-count fallback is ACT/ACT-ICMA (SEBI prescribes actual/
  actual with 366-day leap years) and the holiday file is a demonstration calendar
  (`docs/conventions.md`).
