# System invariants

Each invariant has an ID, a statement, where it is enforced, and at least one test whose
docstring names it. `tests/contract/test_invariants_doc.py` checks that every ID below is
named by a test docstring and that every ID a test names is listed here.

| ID | Statement | Enforced in | Tests |
|---|---|---|---|
| INV-1 Determinism | Same data, config and seed give byte-identical valuations. | Seeded generators everywhere (`run.seed`, `ml.random_state`, `splits.cold_start_seed`); stable sorts; no wall-clock or dict-order dependence. | `tests/integration/test_full_pipeline.py::test_runs_are_byte_identical`, `tests/unit/test_synth.py::test_generator_is_deterministic` |
| INV-2 No look-ahead | No valuation as of *t* depends on any record timestamped after *t*. | `valuation.snapshot_ingest` cuts every table at *t*; the filter predicts each day before updating with it; rating actions apply from the next day; `spread_estimates` raises `LookAheadError` for an as-of before the filter's last day. | `tests/integration/test_full_pipeline.py::test_appending_future_records_changes_nothing`, `tests/unit/test_ingest.py::test_future_rows_do_not_change_snapshot`, `tests/unit/test_runner.py::test_predictions_ignore_future_trades` |
| INV-3 Pricing parity | The pricing core matches QuantLib within `PRICE_PARITY` (1e-8 per 100 face) and `YIELD_PARITY` (1e-10) across random bonds and every supported convention. | `lantern.pricing` (scalar and vectorised); tolerances in `lantern.core.tolerances`. | `tests/oracle/test_quantlib_parity.py` (6 tests, Hypothesis plus a 3,000-bond sweep) |
| INV-4 Price-yield monotonicity | Price is strictly decreasing in yield; yield-from-price inverts price-from-yield to tolerance. | Safeguarded Newton inside a bracket (`pricing/bond.py`, `pricing/engine.py`). | `tests/unit/test_pricing.py::test_price_strictly_decreasing_in_yield`, `::test_yield_inverts_price` |
| INV-5 Accounting identities | Dirty = clean + accrued; accrued is zero on coupon dates; a bond priced at its coupon rate on a coupon date prices at par. | `pricing/bond.py`, `pricing/engine.py`. | `tests/unit/test_pricing.py::test_par_bond_on_coupon_date_prices_at_par`, `::test_yield_inverts_price` |
| INV-6 Interval sanity | Intervals are finite, nested across levels, contain the point estimate, and price/yield intervals map exactly from spread intervals through the pricing function. | `Calibrator.tables` (cumulative max over levels), `calibration/intervals.py` (exact repricing of both spread bounds). | `tests/property/test_intervals.py::test_intervals_finite_nested_contain_point_and_map_exactly`, `tests/unit/test_conformal.py::test_tables_nested_across_levels` |
| INV-7 Staleness monotonicity | With no new information, interval width is non-decreasing as the as-of date moves forward. | Random-walk process noise only adds variance; conformal multipliers are non-decreasing in staleness band. | `tests/property/test_model_invariants.py::test_variance_never_falls_without_information` |
| INV-8 Information propagation | A new trade in bond A never increases the posterior variance of a bond B that shares a factor with A. | Kalman update `P - W W'` with `W W'` PSD; the factor covariance keeps exact variances. | `tests/property/test_model_invariants.py::test_trade_never_increases_other_bonds_variance` |
| INV-9 Rating monotonicity | Holding all else equal, a worse rating never yields a lower spread estimate. | Monotone constraints in the HGB prior (squared loss only, validated in config); isotonic ordering of market levels across rating buckets for reported values. | `tests/property/test_rating_monotonicity.py::test_worse_rating_never_lowers_estimate`, `tests/unit/test_ml.py::test_prior_is_monotone_in_rating` |
| INV-10 Invariance | Valuations do not change under row reordering, ISIN relabelling, or face-value scaling. | Stable sorting by parsed keys; content-hash trade ids; everything priced per 100 face. | `tests/integration/test_full_pipeline.py::test_row_order_and_isin_labels_do_not_matter`, `::test_face_value_scaling_leaves_prices_per_100_unchanged`, `tests/unit/test_ingest.py::test_row_order_does_not_matter` |
| INV-11 Robustness | A single outlier trade beyond the gate cannot move any state by more than a configurable bound. | 8-sigma gate (trade rejected and logged to `gated_trades.csv`) and 3-sigma Huber clipping (`state_space.robust`). | `tests/property/test_model_invariants.py::test_single_outlier_moves_states_by_bounded_amount` |
| INV-12 Coverage guarantee | On exchangeable held-out data, empirical coverage meets the conformal guarantee within binomial slack; per-bucket coverage is reported and checked. | `calibration/conformal.py`: finite-sample quantile `ceil((n+1) level)`. | `tests/statistical/test_coverage.py::test_marginal_coverage_meets_guarantee` (plus Mondrian and ACI tests in the same file) |
| INV-13 No truth leakage | Inference code paths cannot import or read ground-truth data. | Truth is written to a separate directory; only `lantern.evaluate.truth` reads it. | `tests/property/test_truth_isolation.py::test_inference_packages_never_import_truth_producers`, `::test_inference_packages_never_reference_truth` |
| INV-14 Fail loudly | Unconverged solvers, non-PD covariances or malformed input raise typed errors or quarantine records; no NaN reaches an output. | `SolveResult.require`, `CovarianceError` from both covariance representations, ingest quarantine, `OutputError` on any non-finite valuation. | `tests/unit/test_kalman.py::test_non_finite_or_indefinite_covariance_raises`, `tests/unit/test_covariance.py::test_broken_factor_covariance_raises`, `::test_factor_representation_stays_psd_and_consistent`, `tests/unit/test_pricing.py::test_unconverged_or_unbracketed_yield_raises` |

## Notes on scope

- **INV-7** holds for the filter's predictive variance and for the conformal multipliers by
  construction, and the scale model is monotone in both own and issuer staleness. Over 30
  days without trades, 97% of the sample's bands widen; the rest narrow by at most about
  10 bps because maturity roll-down shortens tenor and duration (a change in the bond, not
  in information; `tests/edge/test_pipeline_edges.py`). The reported 90% width can still fall between two dates if the adaptive
  (ACI) level moves down. That is ACI working as designed, and it happens only when
  observed trades are being covered more often than the target.
- **INV-8** is stated for posterior variance. A trade can still move another bond's *mean*
  in either direction.
- **INV-12** is a marginal guarantee under exchangeability. Trades over time are not
  exchangeable: the sample's high-yield bucket covers 0.78 at the 90% level because its
  errors grow from the calibration block into the test block. ACI targets long-run coverage
  under such drift instead (see `docs/model.md`, section 5).
