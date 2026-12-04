# ADR 0001: A state-space model at the core, not gradient boosting alone

Status: accepted

## Context
Most Indian corporate bonds trade a few times a year. A valuation must say what a bond is
worth today, how sure we are, and why, using trades in *other* bonds of the same issuer,
sector and rating.

## Decision
The core is a linear Gaussian state-space model of spreads: random-walk factors for rating
bucket x tenor node (market), sector and issuer, plus a per-bond effect. A Kalman filter
updates them with each day's trades. Gradient boosting is used only for the cross-sectional
prior of the bond effect (ADR 0003) and for the score scale used by conformal calibration.

## Consequences
- Information flows from a traded bond to untraded bonds through shared factors, with
  closed-form posterior variances (exact for the factors; the bond effects' cross-covariance
  with the factors is not carried, which overstates a traded bond's next-trade variance,
  `model/kalman.py`); staleness widens uncertainty automatically (INV-7, INV-8).
- Every estimate decomposes into market, sector, issuer, bond and ML parts (the report's
  decomposition bar).
- A pure ML model has no notion of "time since the last informative trade" except as a
  feature, gives no propagation of a new trade to related bonds until retrained, and gives
  no principled variance. In the benchmark the GBM baseline's MAE is 28.1 bps, against
  17.3 for Lantern (`bench/results.json`).
