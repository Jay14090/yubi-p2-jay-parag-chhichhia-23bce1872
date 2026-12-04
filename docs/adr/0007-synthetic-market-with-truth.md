# ADR 0007: Evaluate on a synthetic market with hidden truth, deliberately misspecified

Status: accepted

## Decision
`lantern synth` simulates a market whose true latent spreads are written to a separate
directory that only `lantern.evaluate.truth` may read (INV-13, enforced by an import and
reference scan). Accuracy is reported both against the next traded spread (what a desk can
check) and against the hidden truth.

## Not testing the model on its own assumptions
The generator uses dynamics the model does not assume: concave tenor curves instead of
linear nodes, AR(1) factors instead of random walks, Student-t issuer jumps, regime-switching
volatility, a sector stress episode, a nonlinear liquidity premium in an unobservable
activity level, defaults (2% a year for HY issuers; none happened to occur in the sample) and
bad prints. The model still beats every baseline. The
high-yield shortfall found this way (incident 7) is a misspecification the simulator was
able to expose.

## Real data
Ingestion accepts CSV, Parquet and JSON with canonical column mapping. The same backtest
runs on real NSE/BSE trade data with no truth directory: accuracy against next trades and
coverage are still reported, only the truth columns are absent.
