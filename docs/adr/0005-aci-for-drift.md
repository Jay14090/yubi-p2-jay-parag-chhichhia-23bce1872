# ADR 0005: Adaptive conformal inference for drift

Status: accepted

## Decision
Live valuations use ACI (Gibbs and Candes, 2021) on top of the Mondrian multipliers. For
each level, alpha <- alpha + gamma (alpha_target - miss), one step per observed trade
(gamma = 0.005), with levels clipped to [0.5, 0.995]. The calibration block is streamed
through the test block so the live level reflects recent misses.

## Rationale
Market regimes change, so calibration-block scores stop being exchangeable with today's.
ACI guarantees that long-run average miscoverage converges to the target under arbitrary
shift. This is a frequency statement over time, not a per-trade probability. On the sample
test block ACI covers 0.901 at 90%, against 0.881 for static Mondrian, and holds about 0.90
after every stress shock (`bench/results.json`).

## Pitfall
The step must be per observation. Stepping once per daily batch divided the learning rate
by about 60 and recovery took around 100 days (incident 6).
