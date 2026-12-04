# ADR 0006: Exact price and yield intervals, not a duration approximation

Status: accepted

## Decision
Spread interval bounds are mapped to price and yield by repricing each bound through the
full cash-flow pricing function (`calibration/intervals.py`). Duration is not used.

## Rationale
Price is convex and nonlinear in spread. For a 15-year 8% bond at 81.40 the exact 90%
interval is [63.65, 106.72], while the duration approximation gives [60.37, 102.44]: both
ends are off by more than 3 points and the band is wrongly centred. Exact mapping keeps the
spread interval's coverage in price space by monotonicity (price is strictly decreasing in
spread, INV-4), so the conformal guarantee carries over exactly. It costs two extra
vectorised repricings per level.
