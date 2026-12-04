# Architecture

```mermaid
flowchart LR
  subgraph Inputs
    B[bonds] --- T[trades] --- C[gov curve] --- R[ratings]
  end
  Inputs --> I[ingest: parse, validate,\nquarantine, canonical ids]
  I --> S[as-of snapshot\nINV-2]
  S --> CV[curve: daily NSS\n+ covariance]
  S --> P[pricing core\ncash flows, solvers\nQuantLib-verified]
  CV --> Z[trade z-spreads]
  P --> Z
  Z --> K[state-space filter\nmarket x sector x issuer x bond\ndense or factor covariance]
  Z --> N[noise curve R of q]
  N --> K
  K --> ML[monotone HGB prior\nand scale model]
  ML --> K
  K --> CAL[conformal: Mondrian + ACI]
  CAL --> V[valuation: exact price/yield\nintervals, grade, drivers,\nflags, comparables]
  V --> O[(valuations.csv\nresults.json)]
  V --> H[report.html]
  TR[(hidden truth)] -. evaluation only, INV-13 .-> E[backtest, baselines,\nablations, stress, bench]
  K --> E
  E --> H
```

| Package | Responsibility |
|---|---|
| `core` | pydantic config and data models, typed errors, tolerances, dates, ratings |
| `ingest` | CSV/Parquet/JSON adapters, normalisation, quarantine, as-of snapshot |
| `calendar` | weekends, holidays, business-day conventions, lookup tables |
| `pricing` | day counts, schedules, cash flows, scalar and vectorised pricing, solvers, risk |
| `curve` | NSS/NS fitting, history, zero-rate uncertainty |
| `model` | factor structure, Kalman filter, covariance representations, noise curve, MLE, ML layer, pipeline |
| `calibration` | conformal quantiles, Mondrian groups, ACI, interval mapping, grades |
| `synth` | synthetic market with hidden truth |
| `evaluate` | walk-forward backtest, metrics, baselines, stress scenarios, truth loading |
| `report` | inline-SVG charts and the Jinja2 HTML report |
| `bench` | benchmark harness, QuantLib oracle helpers |
| `app`, `cli` | orchestration and the typer CLI |

**Data flow and state.** Everything is batch and deterministic: one run reads files, fits,
evaluates and writes outputs. The filter is online by construction (one daily update), so a
service would keep the fitted filter in memory and apply each day's trades incrementally;
`value_as_of` already re-values from a snapshot.

**Concurrency.** A run is single-process; NumPy BLAS uses up to 4 threads. There is no shared
mutable state between runs, and outputs are written once at the end. The 10x design
(SUBMISSION.md section 7) partitions the filter by issuer.

**Failure handling.** Bad input rows go to `quarantine.csv` with a reason; gated trades to
`gated_trades.csv`; solver, covariance and output failures raise typed errors (INV-14).
