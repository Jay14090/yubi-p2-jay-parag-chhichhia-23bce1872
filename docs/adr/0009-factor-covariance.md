# ADR 0009: Factor-structured state covariance for large universes

Status: accepted

## Context
The dense covariance costs O(d^2) per daily update and O(d^2) memory, with d = market +
sector + issuer states. At 20k bonds (3,333 issuers) one fit spent 280 s in the filter and
maximum likelihood was out of reach. At 100k bonds the matrix alone would be about 2 GB.

## Decision
`FactorCovariance` keeps the systematic block S, every issuer-systematic covariance C and
every issuer variance D exactly, and approximates only issuer-issuer covariances by
C_j' S^-1 C_k. After each update it keeps the exact posterior S, C and D (moment matching),
so the residual variance D_j - C_j' S^-1 C_j is a Schur-complement diagonal and stays
non-negative: the representation is PSD by construction. Work per day is
O(n_s^2 n_i + n_s n_i m). `state_space.covariance: auto` uses the dense filter up to 600
issuers.

## Evidence
On the sample both give the same results (MAE 17.21 against 17.25 bps; 90% coverage 0.880
against 0.881). At 20k bonds the filter takes 9.4 s instead of 280 s. Tests check equality
with one issuer, exact blocks after the first update, PSD and accessor consistency under
random update sequences.
