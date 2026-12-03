from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from lantern.model.estimates import spread_estimates


@settings(max_examples=30, deadline=None)
@given(st.integers(0, 10_000), st.integers(0, 16), st.integers(1, 5))
def test_worse_rating_never_lowers_estimate(small_fit, seed: int, r: int, step: int) -> None:  # type: ignore[no-untyped-def]
    """INV-9: holding everything else equal, a worse rating never yields a lower spread
    estimate. Holds by construction: market levels are isotonic across rating buckets, the
    structural prior is monotone in rating, and issuer, sector and bond effects do not
    depend on the hypothetical rating."""
    fit = small_fit
    rng = np.random.default_rng(seed)
    bonds = rng.choice(fit.structure.n_bonds, size=20, replace=False)
    as_of = int(fit.run.last_day)
    worse = min(r + step, len(fit.data.scale.scale) - 1)
    a = spread_estimates(fit, as_of, bonds, np.full(20, r))
    b = spread_estimates(fit, as_of, bonds, np.full(20, worse))
    assert np.all(b.mean >= a.mean - 1e-9)
