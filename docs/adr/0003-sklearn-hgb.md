# ADR 0003: scikit-learn HistGradientBoosting, not LightGBM or XGBoost

Status: accepted

## Decision
The structural prior (bond-effect prior mean) and the conformal scale model use
`HistGradientBoostingRegressor` with monotone constraints: rating +1, subordinated +1,
secured -1, log issue size -1 for the prior; model sd, own staleness and issuer staleness
  +1 for the scale.

## Rationale
- One fewer native dependency in the image; scikit-learn is already needed. The data are
  tens of thousands of rows: training takes well under a second either way.
- Monotone constraints are what INV-9 needs. They hold exactly only with squared-error
  loss: absolute-error leaf re-estimation in scikit-learn breaks them (incident 5 in
  `docs/ai-audit-log.md`). Squared loss on 1%/99% winsorised targets is used, and the config
  validator rejects monotone constraints with any other loss.
- Deterministic with a fixed `random_state` (INV-1).

## Ablation
Removing the ML prior raises test MAE by 0.5 bps and MAE against the hidden truth by about
0.6 bps (`bench/results.json`, `ablation_deltas_vs_mondrian.no_ml`). The gain is modest and is
reported as measured.
