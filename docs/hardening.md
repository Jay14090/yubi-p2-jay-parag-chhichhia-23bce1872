# Hardening

## Full pipeline at 20k bonds over three years

`lantern synth --bonds 20000 --days 750` then `lantern run` on it (with truth), same
machine as `bench/results.json`, on the configuration before the scale-model fix below.

| | value |
|---|---|
| bonds / issuers / trades | 19,905 / 3,333 / 45,240 (1 quarantined) |
| covariance | factor (auto, above 600 issuers) |
| fit incl. maximum likelihood | 189 s |
| ablations / backtest / stress | 39 s / 7 s / 280 s |
| live valuation (9,745 outstanding bonds) | 27 s |
| total | 553 s; report 4.4 MB |

Test block: Lantern MAE 20.91 bps (14.55 vs truth) against last trade 32.08, rating matrix
40.05 and GBM 29.81; 90% coverage static 0.887, Mondrian 0.903, ACI 0.900; CRPS 15.42
against 21.99 for GBM. The model degrades gracefully with ten times the issuers and
three times the history, and the ordering against every baseline holds.

## Findings fixed during hardening

| Finding | Fix | Commit message |
|---|---|---|
| Live valuation reused the evaluation fit, so 8% of issuers (the cold-start hold-out) were valued as never traded | `fit_model(hold_out_cold_start=False)` for live valuation | `fix(valuation): live valuation uses the cold-start issuers' trades` |
| 137 of 874 bands narrowed after 30 quiet days (scale model free in issuer staleness) | monotone +1 constraint | `fix(ml): scale model monotone in issuer staleness` |
| One tenor node, a zero tenor, inverted or non-positive hyperparameter bounds and out-of-bounds initial values validated | validator rejects them | `fix(config): reject single or non-positive tenor nodes and inconsistent bounds` |
| The Docker runtime venv pointed at the builder's editable source | `uv sync --no-editable` | `fix(docker): install the package non-editable and ship the sample truth` |
| Live valuation crashed when an ACI level reached its clip (infinite conformal multiplier) | one finite rule for infinite multipliers | `fix(valuation): one finite rule for infinite conformal multipliers` |
| A bond master carrying the current rating leaked it into earlier dates | seed each bond from the rating before its issuer's first action | `fix(ingest): seed bond ratings from the issuer's first rating action` |
| A trade tape mixing naive and offset timestamps aborted the load (found by the fuzz test) | cell-by-cell parse for mixed columns | `fix(ingest): parse trade tapes that mix naive and offset timestamps` |
| GBM baseline intervals used in-sample residuals, understating its coverage | calibration-block residuals | `fix(baselines): GBM Gaussian band from calibration-block residuals` |
| Text outputs had CRLF line endings on Windows, breaking byte-identity across OSes | `newline="
"` on every text write | `fix(output): write text outputs with LF line endings on every OS` |

## Hostile input

- `tests/property/test_ingest_fuzz.py`: Hypothesis writes empty, non-finite, overflowing,
  malformed-date and wrong-type values into random cells of every table. The loader
  quarantines or raises a typed error; accepted trades are always finite and refer to known
  bonds.
- `tests/unit/test_config.py`: twelve adversarial configurations are rejected.
- `tests/edge/`: pricing edge cases, a market with no trades for 30 days, a
  single-bond issuer alone in a new sector, and an issuer default.
