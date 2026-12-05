# Lantern

**Project website & live demo:** https://lantern-yubi-jay.netlify.app

Valuation of illiquid Indian corporate bonds with calibrated uncertainty: daily fair
price, yield and z-spread for every bond, 80/90/95% intervals whose coverage is measured on
held-out trades, a confidence grade, drivers and comparable trades.
Yubi Engineering Campus Challenge, Problem 2. Write-up: [SUBMISSION.md](SUBMISSION.md).

## One command

```
make run
```

This builds the image and runs the full demo offline (`--network none`, no API keys):
load the sample market, fit, walk-forward evaluate against baselines, ablations and
stress scenarios, value the universe, and write `out/report.html` plus a terminal summary.
Measured on an i7-12650H: warm build 30 s, run 49 s (cold build about 5 min, mostly
downloads).

Without make:

```
docker build -t lantern:local .
mkdir -p out
docker run --rm --network none --user "$(id -u):$(id -g)" -v "$(pwd)/out:/app/out" lantern:local
```

Outputs in `out/`: `report.html`, `valuations.csv`, `results.json`, `quarantine.csv`,
`gated_trades.csv`.

## Local development (uv, Python 3.12)

```
uv sync --frozen
uv run --frozen lantern run --out out          # same demo, no Docker
uv run --frozen lantern value --as-of 2026-03-31 --isin INE00UM070R1
uv run --frozen lantern backtest | stress --scenario rate_shock | bench | synth --bonds 20000
uv run --frozen lantern config validate
uv run --frozen pytest                         # unit, property, integration, oracle, statistical, contract
bash scripts/drill.sh                          # six live-change drills
```

QuantLib is a dev-only dependency used as the pricing oracle; it is not in the runtime image.

## Documentation

| | |
|---|---|
| `docs/model.md` | model specification (curve, state space, ML layer, conformal, evaluation) |
| `docs/architecture.md` | components and data flow (Mermaid) |
| `docs/invariants.md` | the 14 invariants and the tests that check them |
| `docs/conventions.md` | market conventions, all configurable |
| `docs/adr/` | ten architecture decision records |
| `docs/defense-notes.md` | questions and live-change drills |
| `docs/ai-audit-log.md` | incidents where AI-assisted output was wrong, and the fixes |
| `bench/results.md` | benchmarks (`lantern bench`); source of every number in the docs |

All conventions, thresholds and hyperparameter bounds live in `config/default.yaml`.
The sample data in `data/sample` is synthetic; its hidden truth (`data/truth/sample`) is
read only by evaluation code.
