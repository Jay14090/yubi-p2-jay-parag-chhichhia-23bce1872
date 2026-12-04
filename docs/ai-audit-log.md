# AI assistance audit log

This project was built with an AI coding assistant (Claude Code). Every time the assistant
produced something wrong that a test, the QuantLib oracle, a type check, a statistical test
or a review caught, the incident is recorded here when it happened: what was generated, the
symptom, the root cause, the fix, and the commit that fixed it. Only real incidents appear.

| # | Phase | Caught by | Summary | Fix commit |
|---|-------|-----------|---------|------------|
| 1 | 2 pricing | QuantLib oracle (`test_end_of_month_parity`) | End-of-month schedule rule written from memory of older QuantLib: intermediate dates snapped to the last business day of the month | 42cffaa |
| 2 | 2 pricing | QuantLib oracle (same test, next Hypothesis example) | Short-stub reference start computed as `adjust(end - tenor)`, ignoring the end-of-month rule | 42cffaa |
| 3 | 5 curve | Measurement against synthetic truth | First curve fitter refitted all six NSS parameters every day: 72 ms/day and decay parameters jumping by ~3 years day to day | 920e93a |
| 4 | 6 state space | Unit test (`test_noise_curve_recovers_size_dependence`) | Noise curve fitted with a variance-matched Student-t likelihood overstated the noise variance by about 37% on Gaussian data | 1808cc4 |
| 5 | 7 ML layer | Hypothesis property test (`test_prior_is_monotone_in_rating`) | Monotone-constrained gradient boosting with absolute-error loss was not monotone in rating | c78b87f |
| 6 | 8 calibration | Statistical test (`test_aci_recovers_coverage_after_shift`) | ACI took one step per daily batch with a per-observation step size, so coverage took ~100 days to recover after a shift | 674ace9 |
| 7 | 10 report | Per-bucket coverage in the first full report | One absolute market variance for every rating bucket: HY 90% coverage 0.55 | f87aea2, 93ea96c |
| 8 | 14 hardening | 20k-bond full run | Live valuation reused the evaluation fit, whose cold-start hold-out withheld 8% of issuers' trades | ef8b7f7 |
| 9 | 15 review | Fresh-eyes review by a separate agent | Bond master rating replayed under every rating action: a current rating leaked into earlier dates | a6e10a8 |
| 10 | 15 review | Fresh-eyes review | GBM baseline intervals from in-sample residuals, too narrow | c51d1c8 |
| 11 | 15 review | Fresh-eyes review | Docs overclaimed: "exact" variance, an unconditional ACI guarantee, defaults in the sample | 7faec8b |

## Incident details

### 1. End-of-month rule snapped to the last business day

- **Generated:** in `generate_schedule`, when the maturity was a business month end, every
  intermediate date was set to the calendar's last business day of its month
  (`calendar.end_of_month(d)`).
- **Symptom:** Hypothesis found a 2027-01-31 (Sunday) maturity, quarterly, `following`. The
  price matched at `y = 0` (times do not matter there) but Macaulay duration differed from
  QuantLib by 0.0085 years. The intermediate date was 2026-01-30 in Lantern and 2026-02-02 in
  QuantLib.
- **Root cause:** QuantLib 1.44 moves intermediate dates to the *calendar* month end and then
  applies the business-day convention (`following` turns 2026-01-31 into 2026-02-02). The
  assistant had reproduced an older rule from memory without checking it.
- **Fix:** probed QuantLib directly across seven maturity/convention combinations to pin down
  the actual rule, then implemented it. A unit test with a hand-checked schedule now
  documents the behaviour. Caught before the schedule module was first committed.

### 2. Stub reference period ignored the end-of-month rule

- **Generated:** the notional start of an irregular first coupon was `adjust(end - tenor)`.
- **Symptom:** after fix 1, the next failing example (maturity 2034-01-31, zero coupon
  disguised as a fixed bond with a stub) had reference start 2032-02-02 in Lantern and
  2032-01-30 in QuantLib, which shifted accrued interest and discount times.
- **Root cause:** QuantLib's fixed-rate leg uses calendar advancement, which honours the
  end-of-month flag: a month-end period end maps to the last business day of the target
  month.
- **Fix:** `stub_reference_start` now takes the end-of-month flag and follows calendar
  advancement semantics.

### 3. Daily full NSS refit: slow and unstable

- **Generated:** `fit_curve` ran bounded nonlinear least squares over all six NSS
  parameters every day with a numerical Jacobian, warm-started from the previous day.
- **Symptom:** fitting 520 sample days took 37.5 s (72 ms/day), a third of the whole run
  budget, and the median day-to-day change in `tau2` was 3.4 years even though zero rates
  matched the truth to about 0.5 bp.
- **Root cause:** NSS decay parameters are weakly identified, so a warm start does not
  stop them wandering along a flat ridge of the objective, and every wander costs many
  function evaluations.
- **Fix:** daily Gauss-Newton on the four betas with an analytic par-yield Jacobian, decay
  parameters held; full refit every 20 business days or when the quick fit is rejected.
  Result: 1.9 s for 520 days, zero-rate error versus truth unchanged or better (max 1.5 bp
  instead of 3.1 bp at 5y), decay parameters piecewise constant. (920e93a)

### 4. Student-t noise likelihood biased the noise curve upward

- **Generated:** the size-dependent noise curve `a + c/q^beta` was fitted to same-day trade
  pairs with a Student-t (4 d.o.f.) likelihood, parameterised so the t density had the
  model variance, on the reasoning that heavy tails make it robust to bad prints.
- **Symptom:** on 32,000 simulated Gaussian pairs with known `a = 9, c = 200, beta = 0.8`
  the fitted variance at a 5 cr trade was 88 bps^2 against a true 64 (+37%), and similar at
  other sizes. The first version of the test used too few pairs to separate the bias from
  sampling noise; a larger sample made it unambiguous.
- **Root cause:** matching the t's variance to the model variance is not the same as
  matching its scale. On Gaussian data the t likelihood fits the core of the distribution
  with a scale close to the Gaussian sd, which forces the variance (scale^2 * nu / (nu-2))
  to be about twice too large; the optimiser compromises at a biased value.
- **Fix:** two-pass Gaussian likelihood, dropping pairs beyond 4 sd under the first pass.
  Fitted variances are now within 3% of truth at 0.5, 5 and 50 cr, and the test asserts 8%.
  (1808cc4)

### 5. Absolute-error loss silently broke the monotone rating constraint

- **Generated:** the structural prior used `HistGradientBoostingRegressor(loss="absolute_error",
  monotonic_cst=...)`, on the assumption that the constraint holds for any loss and that an
  absolute loss would be robust to bad prints.
- **Symptom:** Hypothesis found feature rows where raising the rating from notch 8 to 11
  lowered the prediction by about 1 bp, violating INV-9. scikit-learn raised no warning.
- **Root cause:** for absolute-error (and quantile) losses scikit-learn grows each tree on
  gradients under the constraint, then replaces every leaf value with a median of the
  leaf's residuals. That second step ignores the constraint. A standalone reproduction gave
  worst decreases of -1.35 bp (no categorical features) and -0.57 bp (with), against exactly
  0 for squared error.
- **Fix:** squared-error loss with targets winsorised at the 1%/99% quantiles for
  robustness, and a config validator that rejects monotone constraints with any other loss.
  The property test now passes on 50 random cases per run. (c78b87f)

### 6. ACI stepped once per day with a per-observation step size

- **Generated:** the adaptive conformal update applied
  `alpha += gamma * (alpha_target - mean miss rate of the day)` once per daily batch of
  trades, with `gamma = 0.005` taken from the per-observation setting of Gibbs and Candes.
- **Symptom:** after errors were scaled up 1.7x mid-stream, ACI's coverage at the 90% level
  over the rest of the stream was 84.1% instead of about 90%; static conformal sat near 76%.
  The level moved by about 0.0008 per day, so recovery took on the order of 100 trading days.
- **Root cause:** the step size in ACI is per observation. Averaging a day's misses and
  taking a single step divided the effective learning rate by the number of trades per day
  (about 60 here).
- **Fix:** one step per observation, applied together for the batch:
  `alpha += gamma * sum_i (alpha_target - miss_i)`. Post-shift coverage is now within 3
  points of target in the test. (674ace9)

### 7. One absolute market variance for every rating bucket

- **Generated:** the state-space design gave every market node the same random-walk
  variance `q_market` in bps², whatever its rating bucket.
- **Symptom:** the first full report showed 90% coverage of 0.55 in the HY bucket while
  every other bucket sat between 0.86 and 0.94. HY test MAE was 76 bps against 23 in
  training, with a +60 bps bias against the hidden truth: the filter was lagging a widening
  it could not follow.
- **Root cause:** credit spread volatility scales roughly with the spread level (the
  synthetic market's HY factor moves about 6x as much per day as AAA, and real markets
  behave the same way). Maximum likelihood fitted `q_market` to the investment-grade
  buckets that dominate the trade count, so HY adapted far too slowly. The calibration
  then made it worse: HY Mondrian groups were too small and backed off to staleness
  bands pooled over all ratings, whose scores are smaller.
- **Fix:** each bucket's node variance is `q_market * (level / geometric-mean level)^2`,
  with levels taken from the burn-in (causal, no new hyperparameter), and small Mondrian
  groups back off to their rating bucket before the staleness band. HY MAE 76 -> 46 bps,
  HY coverage 0.55 -> 0.78, overall MAE 18.14 -> 17.25. HY stays under target because its
  errors keep growing from the calibration block into the test block; that is a real
  violation of exchangeability and is reported, not tuned away. (f87aea2, 93ea96c)

### 8. Live valuation withheld the cold-start issuers' trades

- **Generated:** `value_as_of` reused the evaluation fit, which holds out a random 8% of
  issuers until the test block so that cold-start accuracy can be measured.
- **Symptom:** in the 20k-bond run those issuers were valued as never traded on the live
  date, with `rating_matrix_fallback` flags, although their trades were in the data.
- **Fix:** live fits use `hold_out_cold_start=False`; a test checks that a held-out
  issuer's live valuation uses its trades. (ef8b7f7)

### 9. Rating actions replayed on top of the current rating

- **Generated:** ingestion took each bond's starting rating from the bond master and then
  applied every rating action in date order.
- **Symptom:** found by reading, not by a failing test: a master that carries the current
  rating (common in vendor files) would apply a downgrade twice and show the post-action
  rating on dates before the action, which is look-ahead.
- **Fix:** a bond starts at the `old_rating` of its issuer's first action; the master
  rating is used only for issuers without actions; the `current_rating` alias was removed.
  Unit test added. (a6e10a8)

### 10. GBM baseline band from in-sample residuals

- **Generated:** the Gaussian band of the gradient-boosting baseline used the standard
  deviation of its training residuals.
- **Symptom:** in-sample residuals of a boosted model are optimistic: the baseline covered
  0.829 at 90%, making Lantern's calibration look better by comparison than it is.
- **Fix:** calibration-block residuals; the baseline now covers 0.927 with a 136 bps band.
  (c51d1c8)

### 11. Claims stronger than the evidence

- **Generated:** documentation said the filter's variances were exact, that ACI guarantees
  long-run coverage under any shift, and that the sample contained defaults.
- **Symptom:** the filter drops the bond effects' cross-covariance with the factors; the ACI
  bound assumes unclipped levels and is about 0.04 at the test horizon; the sample has no
  defaults.
- **Fix:** reworded with the precise statement, a default edge test added, and a known-
  limitations section in the defense notes. (7faec8b, 8a2ec4a)
