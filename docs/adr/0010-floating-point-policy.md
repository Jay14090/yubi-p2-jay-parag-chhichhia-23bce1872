# ADR 0010: Floating-point and tolerance policy

Status: accepted

- float64 everywhere in modelling and pricing; dates are int64 days since 1970-01-01.
- Every tolerance lives in `lantern.core.tolerances` (pricing parity, vector/scalar parity,
  symmetry, PSD floor); solver tolerances and brackets live in `config/default.yaml`.
- Rounding happens only when writing outputs; values are never rounded and then reused.
- BLAS threads are capped at 4 (`lantern/__init__.py`) because OpenBLAS oversubscription
  made small dense updates 3-6x slower, and so that results do not depend on core count.
- No NaN may reach an output: valuation raises `OutputError` on any non-finite value
  (INV-14).
