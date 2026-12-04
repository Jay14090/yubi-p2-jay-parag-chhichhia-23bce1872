# ADR 0004: Normalised split conformal with Mondrian groups

Status: accepted

## Decision
Score = |y - y_hat| / sigma_hat, where sigma_hat comes from the filter's predictive sd
refined by the monotone scale model. The multiplier at level a is the ceil((n+1)a)-th
smallest calibration score. Scores are grouped by staleness band (edges 3/10/30/90 days)
x rating bucket. Groups with fewer than 60 scores back off to their rating bucket, then to
their staleness band, then to all scores. Multipliers are made non-decreasing in staleness
and in level.

## Rationale
- Split conformal gives finite-sample marginal coverage under exchangeability with no
  distributional assumption, which covers model misspecification and hyperparameter error.
- Normalising by sigma_hat makes intervals adaptive (a stale bond gets a wider band) while
  keeping the guarantee.
- Mondrian groups give coverage within each group, which matters because errors differ
  most by staleness and rating. Rating comes first in the back-off because the high-yield
  scores are the most different (incident 7).

## Limits
Coverage is marginal within a group, not conditional on the individual bond, and it
assumes exchangeability between calibration and test trades, which time series violate
(ADR 0005).
