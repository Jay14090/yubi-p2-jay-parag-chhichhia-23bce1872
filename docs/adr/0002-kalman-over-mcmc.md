# ADR 0002: Kalman filtering with ML-II hyperparameters, not full Bayesian MCMC

Status: accepted

## Decision
Given the variance hyperparameters (q_market, q_sector, q_issuer, q_bond, p0_bond), the model
is linear Gaussian, so the Kalman filter gives the exact posterior in one causal pass. The
hyperparameters are set by maximising the filter's prediction-error likelihood over the most
recent 200 training days (L-BFGS-B in log space, 5 iterations: about 49 filter passes).

## Why not MCMC
- A sampler over the full latent path (hundreds of states x 500 days) needs thousands of
  likelihood evaluations; the run budget is under 90 s for everything.
- The filter is naturally online: a new day's trades update the state in milliseconds
  (about 1.3 ms per day on the sample), which is what a pricing service needs.
- Hyperparameter uncertainty is not propagated. Its effect on interval width is absorbed by
  conformal calibration, which is distribution-free (ADR 0004).

## Robustness
Heavy-tailed prints are handled by an 8-sigma gate (rejected and logged) and 3-sigma Huber
clipping, not by a Student-t likelihood. A Student-t variant was tried and biased the noise
variance by 37% (`docs/ai-audit-log.md`, incident 4).
