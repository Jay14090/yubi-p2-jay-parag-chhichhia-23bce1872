# Model specification

Notation: bond *i*, issuer *j(i)*, sector *s(i)*, rating bucket *r(i,t)* (from the rating in
force), trading day *t*. Spreads are in basis points; time in business days unless stated.
Every constant named below lives in `config/default.yaml`.

## 1. Risk-free curve (`lantern/curve`)

Zero rates follow Nelson-Siegel-Svensson:

    z(T) = b0 + b1 (1-e^{-T/t1})/(T/t1) + b2 [(1-e^{-T/t1})/(T/t1) - e^{-T/t1}]
              + b3 [(1-e^{-T/t2})/(T/t2) - e^{-T/t2}]

fitted to government par yields by Gauss-Newton with an analytic par-yield Jacobian. Daily
fits move only the betas, starting from the previous day; the decay parameters (t1, t2) are
refitted every `refit_taus_every` = 20 days, or when the quick fit's RMSE exceeds
`refit_rmse_bps` = 3. If NSS fails, Nelson-Siegel is used; if that fails, the previous curve
is carried forward (counted in the report). Parameter covariance is
s^2 (J'J)^-1 with s^2 = max(SSR/(n-p), floor^2). The resulting zero-rate variance at a bond's
spread duration is added to its valuation variance.

## 2. Observation: z-spread of a trade

For a trade at clean price *P* on day *t*, the z-spread *y* solves

    P + AI = sum_k CF_k exp(-(z(T_k) + y) T_k)

by safeguarded Newton (`pricing/engine.py`). Each trade has notional *q* (crore).

## 3. Latent spread state space (`lantern/model`)

    y_{i,t} = h_{i,t}' x_t + b_i + e_{i,t},     e ~ N(0, R(q)),   R(q) = a + c / q^beta

    h_{i,t}' x_t = w M_{r,k} + (1-w) M_{r,k+1} + S_{s} + U_{j}

*M* are market levels per rating bucket at tenor nodes `tenor_nodes` = [1, 3, 6, 12] years
with linear interpolation weight *w* on remaining maturity; *S* are sector factors; *U* are
issuer factors; *b_i* is a bond effect with prior mean *m_i* from the ML layer (section 4).
All factors are random walks:

    M_{r,k,t+1} = M_{r,k,t} + eta,   Var(eta) = q_market * (L_r / L_bar)^2
    S_{t+1} = S_t + eta,   Var = q_sector;      U_{t+1} = U_t + eta,   Var = q_issuer
    b_{i,t+1} = b_{i,t} + eta,   Var = q_bond

The level scaling uses each bucket's initial mean level L_r (from the burn-in) over their
geometric mean L_bar, because spread volatility grows with spread level (incident 7). A
rating action of *n* notches adds n * `rating_shock` to the issuer factor's variance and moves
the bond to the new bucket's market factor from the next day.

**Noise curve.** (a, c, beta) are fitted on the training block from same-day pairs of trades in
one bond: Var(y1 - y2) = R(q1) + R(q2), by two-pass Gaussian maximum likelihood with
4-sigma trimming.

**Filtering, one day *t*.** Advance (add process noise for the business days elapsed); apply
rating actions dated before *t*; predict every trade of the day from the prior state
(these are the causal predictions that are scored); then update with the day's trades. Trades
of the same bond on one day are precision-aggregated. With innovation covariance
S = H P H' + diag(v + R) and its Cholesky factor L:

    W = P H' L^-T,   x <- x + W L^-1 nu,   P <- P - W W'

The bond effects (b, v) are updated as independent scalars against the same innovations.
Robustness: a trade with |z| > `gate_k` = 8 predictive sd is rejected and logged; one with
|z| > `huber_k` = 3 is clipped to 3 sd. Above `factor_above_issuers` issuers, P is held in
the factor-structured form of ADR 0009.

**Hyperparameters.** theta = (q_market, q_sector, q_issuer, q_bond, p0_bond) maximise the
Gaussian prediction-error log-likelihood over the last `mle_window_days` = 200 training days
(L-BFGS-B in log space within `hyper_bounds`, `mle_max_iter` = 5).

## 4. ML layer (`lantern/model/ml.py`)

**Structural prior.** A first filter pass with m_i = 0 over the training block gives the
residual of each training trade over its systematic part. A monotone HGB regressor on static
features (rating, remaining tenor, subordination, security, log issue size, coupon,
floating, amortising and callable flags, sector) is fitted
to those residuals (winsorised at 1%/99%, squared loss). Its prediction is m_i in the final
pass. Constraints: rating +1, subordinated +1, secured -1, log issue size -1.

**Scale model.** sigma_hat = max(g(features), 0.25 * model_sd), where g is a monotone HGB fitted
to absolute training errors on log model sd (+1), log staleness (+1), log issuer staleness (+1),
trade count, size, rating and tenor.

Reported market levels are made non-decreasing across rating buckets at each node by
precision-weighted isotonic regression; the filter keeps its unconstrained state. Together
with the HGB constraints this gives INV-9.

## 5. Calibration (`lantern/calibration`)

Score of a calibration trade: s = |y - y_hat| / sigma_hat. For level a and the *n* scores of a
group, the multiplier is

    q_a = s_(k),   k = ceil((n + 1) a)

(q_a = inf if k > n). Then P(|y - y_hat| <= q_a sigma_hat) >= a for an exchangeable new
point. Groups are staleness band x rating bucket, with back-off below `min_group_size` = 60
(rating bucket, then staleness band, then all scores). Multipliers take a cumulative maximum
over staleness and over levels (nesting, INV-6, INV-7).

**ACI.** For each level, alpha <- alpha + gamma (alpha_target - miss_t), applied per observed
trade (gamma = 0.005, level clipped to [0.5, 0.995]). Without clipping, Gibbs and Candes
(2021) bound |mean miss rate - alpha_target| over any T consecutive trades by about
1 / (gamma T) under any shift: about 0.04 over the 4,576 test trades, loose at this horizon,
and it is a frequency over time, not a per-trade probability. Clipping voids the formal bound
whenever a level sits at a clip, so the reported numbers are empirical coverage.

**Spread to price.** Spread bounds y_hat +/- q sigma (sigma including curve variance) are
repriced exactly through the cash flows to give price and yield bounds (ADR 0006).

**Grade.** A first-match rule table on 90% width and effective observations
n_eff = R(q_ref) / latent variance: A (narrow, well observed) through D.

## 6. Evaluation protocol (`lantern/evaluate`)

Distinct trading days are split chronologically: burn-in (40), train (50% of the rest),
5-day purge, calibration (25%), 5-day purge, test. 8% of issuers (seeded) are cold-start:
their trades are withheld until the test block. Every test prediction uses information up to
the previous close only. Hyperparameters, the noise curve and both HGB models see the
training block only; conformal scores come from the calibration block only.

Metrics: MAE, RMSE, median AE and bias against traded spreads and against the hidden truth;
coverage at 80/90/95% with Wilson intervals; mean width; interval score; CRPS (Gaussian
for model-based methods, from quantiles otherwise); PIT histogram; all split by staleness
band, rating bucket and cold start. Baselines: last trade carried forward (matrix value if
never traded) with a fixed band; rating x tenor matrix median over 20 days with a fixed band;
gradient boosting on bond features plus both baseline values with Gaussian intervals.
