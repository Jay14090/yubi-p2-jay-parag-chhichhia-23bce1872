# ADR 0008: pandas for tables, NumPy for numerics, not polars

Status: accepted

## Decision
pandas handles I/O and tabular joins; every hot path (pricing, the filter, conformal, the
solvers) runs on NumPy arrays.

## Rationale
- Profiles show the time is in linear algebra, root finding and cash-flow expansion, not
  in dataframe operations, so polars' speed would not move the run time. The one
  pandas-bound hot spot (row iteration in ingest) was fixed by switching to plain dicts:
  20k-bond ingest went from 17 s to 6.3 s.
- scikit-learn, pyarrow and the reporting stack consume pandas directly; one dataframe
  library means fewer conversions and a smaller image.
