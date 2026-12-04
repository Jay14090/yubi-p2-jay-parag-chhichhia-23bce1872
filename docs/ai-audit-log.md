# AI assistance audit log

Claude was used occasionally for implementation suggestions and debugging. Its suggestions were checked against tests, QuantLib results, simulations and code reviews. The following are the main issues identified and corrected during development.

| # | Phase | Caught by | Issue | Fix commit |
|---|-------|-----------|-------|------------|
| 1 | 2 pricing | QuantLib oracle | End-of-month coupon dates did not follow the current QuantLib convention | `42cffaa` |
| 2 | 2 pricing | QuantLib oracle | Short-stub reference dates did not respect the end-of-month rule | `42cffaa` |
| 3 | 5 curve | Synthetic-truth benchmark | Refitting all six NSS parameters daily was slow and unstable | `920e93a` |
| 4 | 6 state space | Unit test | Student-t likelihood overstated noise variance on Gaussian data | `1808cc4` |
| 5 | 7 ML layer | Hypothesis property test | Absolute-error loss broke the monotone rating constraint | `c78b87f` |
| 6 | 8 calibration | Statistical test | ACI updated once per day instead of once per observation | `674ace9` |
| 7 | 10 report | Coverage check | Shared market variance gave poor coverage for high-yield bonds | `f87aea2`, `93ea96c` |
| 8 | 14 hardening | 20k-bond run | Live valuation reused the cold-start evaluation fit | `ef8b7f7` |
| 9 | 15 review | Code review | Rating history could use the current rating for earlier dates | `a6e10a8` |
| 10 | 15 review | Baseline comparison | GBM prediction intervals used in-sample residuals | `c51d1c8` |
| 11 | 15 review | Documentation review | Some claims about variance, ACI guarantees and defaults were too strong | `7faec8b`, `8a2ec4a` |

## Incident details

### 1. End-of-month schedule dates

- **Issue:** Intermediate coupon dates were moved to the last business day of the month.
- **Found:** A QuantLib comparison showed a mismatch for a January 2027 month-end maturity. Macaulay duration differed by 0.0085 years.
- **Fix:** Applied the calendar month-end rule before the business-day convention and added a regression test. (`42cffaa`)

### 2. Short-stub reference date

- **Issue:** The first stub reference date did not account for the end-of-month setting.
- **Found:** A Hypothesis test produced a different reference date from QuantLib, affecting accrued interest and discount times.
- **Fix:** Updated `stub_reference_start` to use calendar advancement with the end-of-month setting. (`42cffaa`)

### 3. NSS curve fitting

- **Issue:** All six NSS parameters were refitted every day. The 520-day run took 37.5 seconds, and the decay parameters fluctuated considerably.
- **Fix:** Used daily Gauss-Newton updates for the four beta parameters, keeping decay parameters fixed between full refits. Runtime dropped to 1.9 seconds with comparable or better fit error. (`920e93a`)

### 4. Noise-curve likelihood

- **Issue:** The Student-t likelihood overestimated noise variance on simulated Gaussian data by around 37% at a 5 cr trade.
- **Fix:** Replaced it with a two-pass Gaussian fit, removing large outliers after the first pass. (`1808cc4`)

### 5. Monotonic rating constraint

- **Issue:** The gradient-boosting model with absolute-error loss did not consistently preserve the monotonic relationship between rating and predicted spread.
- **Found:** A Hypothesis property test found cases where increasing the rating reduced the prediction.
- **Fix:** Switched to squared-error loss with winsorised targets and added configuration validation. (`c78b87f`)

### 6. Adaptive conformal update

- **Issue:** ACI updated once per daily batch while using a step size intended for individual observations.
- **Found:** After a simulated 1.7x increase in error, 90% coverage remained at 84.1%.
- **Fix:** Applied the update for each observation in the batch. Post-shift coverage improved to within three percentage points of the target. (`674ace9`)

### 7. Market variance by rating bucket

- **Issue:** Every rating bucket used the same market random-walk variance, making the filter too slow to adapt to high-yield bonds.
- **Found:** The first report showed 90% coverage of 0.55 for HY bonds, compared with 0.86–0.94 for other buckets.
- **Fix:** Scaled market variance by each bucket's spread level and adjusted the calibration fallback. HY coverage improved to 0.78 and HY MAE dropped from 76 to 46 bps. (`f87aea2`, `93ea96c`)

### 8. Live valuation and cold-start holdout

- **Issue:** Live valuation reused an evaluation fit that intentionally held out 8% of issuers for cold-start testing.
- **Found:** In the 20k-bond run, some issuers with available trades were treated as if they had never traded.
- **Fix:** Live fits now use `hold_out_cold_start=False`, with a test for previously held-out issuers. (`ef8b7f7`)

### 9. Historical rating replay

- **Issue:** Rating actions were replayed on top of the rating in the bond master, which could already contain the current rating.
- **Found:** Code review identified that this could expose a future rating on earlier dates.
- **Fix:** Started from the `old_rating` in the issuer's first action and used the master rating only when no actions existed. Added a regression test. (`a6e10a8`)

### 10. GBM baseline intervals

- **Issue:** The baseline prediction interval used training residuals, resulting in overly narrow intervals.
- **Found:** The baseline achieved only 0.829 coverage at the 90% level.
- **Fix:** Used calibration-block residuals instead. Coverage increased to 0.927. (`c51d1c8`)

### 11. Documentation claims

- **Issue:** Some documentation described filter variances as exact, suggested an unconditional ACI coverage guarantee, and stated that the sample included defaults.
- **Fix:** Revised the claims to match the actual assumptions and data. Added a default edge-case test and a limitations section. (`7faec8b`, `8a2ec4a`)
