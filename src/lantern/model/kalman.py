"""Linear Gaussian state-space filter for latent spreads.

State: systematic factors ``x`` (market nodes, sectors, issuers) with covariance ``P``, plus
one static effect ``b_i`` per bond with variance ``V_i``. All evolve as random walks: each
business day ``P += Q`` (diagonal) and ``V += q_b``. An observation of bond ``i`` is

    y = h_i' x + f_i + b_i + e,      e ~ N(0, R)

where ``f_i`` is a known offset (the ML layer's prediction) and ``R = a + c / q^beta`` depends
on trade size ``q`` (crore). Same-day trades of one bond are combined into a single
precision-weighted observation. A day's observations are processed as one batch:

    S = H P H' + diag(V_i + R_i),   K = P H' S^-1,   x += K nu,
    P <- P - K S K'                            (computed as P - W W', then symmetrised)
    b_i += V_i (S^-1 nu)_i,         V_i -= V_i^2 (S^-1)_ii

The bond effects are updated jointly with ``x`` but their posterior cross-covariance with
``x`` is not carried. That cross-covariance is negative, so dropping it overstates the
predictive variance of the next trade in the same bond: the approximation errs on the side of
wider intervals.

Robustness: each trade's standardised innovation ``z`` is computed from its own predictive
variance. Trades with ``|z| > gate_k`` are rejected and logged; otherwise the innovation is
clipped at ``huber_k`` standard deviations before aggregation. For a lone observation this
bounds the move of any state ``j`` by ``huber_k * sqrt(P_jj)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import solve_triangular

from lantern.core.config import HyperValues, RobustConfig
from lantern.core.errors import CovarianceError
from lantern.core.tolerances import PSD_EIGEN_FLOOR, SYMMETRY_TOL
from lantern.model.structure import FactorStructure

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
LOG_2PI = math.log(2 * math.pi)


def isotonic_increasing(y: FloatArray, w: FloatArray) -> FloatArray:
    """Weighted least-squares non-decreasing fit (pool adjacent violators)."""
    means: list[float] = []
    weights: list[float] = []
    counts: list[int] = []
    for value, weight in zip(y.tolist(), w.tolist(), strict=True):
        means.append(value)
        weights.append(weight)
        counts.append(1)
        while len(means) > 1 and means[-2] > means[-1]:
            m2, w2, c2 = means.pop(), weights.pop(), counts.pop()
            total = weights[-1] + w2
            means[-1] = (means[-1] * weights[-1] + m2 * w2) / total
            weights[-1] = total
            counts[-1] += c2
    return np.repeat(np.asarray(means), counts)


@dataclass(frozen=True)
class NoiseCurve:
    """Observation noise variance ``a + c / q^beta`` in bps^2 for trade size ``q`` in crore."""

    a: float
    c: float
    beta: float

    def variance(self, q_cr: FloatArray) -> FloatArray:
        q = np.maximum(np.asarray(q_cr, dtype=np.float64), 1e-6)
        return np.asarray(self.a + self.c / q**self.beta)


@dataclass(frozen=True)
class ObservationBatch:
    """One day's trades, already converted to spreads (bps)."""

    bond: IntArray
    y: FloatArray
    size_cr: FloatArray
    offset: FloatArray
    idx: IntArray
    w: FloatArray


@dataclass
class UpdateResult:
    loglik: float = 0.0
    n_obs: int = 0
    gated: list[tuple[int, float]] = field(default_factory=list)
    clipped: int = 0


LEVEL_FLOOR_BPS = 10.0
LEVEL_RATIO_BOUNDS = (0.2, 10.0)


def market_vol_scale(
    structure: FactorStructure, market_mean: FloatArray, mode: str = "level"
) -> FloatArray:
    """Per-node multiplier of ``q_market``.

    Credit spread volatility grows roughly in proportion to the spread level, so a single
    absolute variance would make high-yield factors adapt far too slowly and investment-grade
    ones too fast. With ``mode="level"`` each rating bucket's nodes get
    ``(level_b / typical)^2``, where ``level_b`` is the bucket's initial mean level (from the
    burn-in, so causal) and ``typical`` the geometric mean over buckets; ``q_market`` keeps
    the meaning of the typical bucket's daily variance. ``mode="none"`` gives ones."""
    n = structure.n_market
    if mode == "none" or n == 0:
        return np.ones(n)
    level = np.maximum(
        np.asarray(market_mean, dtype=np.float64)
        .reshape(structure.n_buckets, structure.n_nodes)
        .mean(axis=1),
        LEVEL_FLOOR_BPS,
    )
    ratio = np.clip(level / np.exp(np.mean(np.log(level))), *LEVEL_RATIO_BOUNDS)
    return np.repeat(ratio**2, structure.n_nodes)


class SpreadFilter:
    """Kalman filter over systematic spread factors and per-bond effects."""

    def __init__(
        self,
        structure: FactorStructure,
        hyper: HyperValues,
        noise: NoiseCurve,
        robust: RobustConfig,
        market_mean: FloatArray,
        vol_scaling: str = "level",
    ) -> None:
        self.structure = structure
        self.hyper = hyper
        self.noise = noise
        self.robust = robust
        d = structure.dim
        self.x = np.zeros(d)
        self.x[: structure.n_market] = market_mean
        s0, i0 = structure.sector_offset, structure.issuer_offset
        p0 = np.empty(d)
        p0[:s0] = hyper.p0_market
        p0[s0:i0] = hyper.p0_sector
        p0[i0:] = hyper.p0_issuer
        self.P = np.diag(p0)
        q = np.empty(d)
        q[:s0] = hyper.q_market * market_vol_scale(structure, market_mean, vol_scaling)
        q[s0:i0] = hyper.q_sector
        q[i0:] = hyper.q_issuer
        self.q = q
        self.b = np.zeros(structure.n_bonds)
        self.v = np.full(structure.n_bonds, hyper.p0_bond)
        self._diag = np.arange(d)

    # ----- time and events ------------------------------------------------------------
    def advance(self, business_days: int) -> None:
        """Propagate ``business_days`` days of random-walk process noise."""
        if business_days <= 0:
            return
        self.P[self._diag, self._diag] += business_days * self.q
        self.v += business_days * self.hyper.q_bond

    def rating_shock(self, issuer: int, notches: int) -> None:
        """Inflate an issuer factor's variance after a rating action of ``notches``."""
        k = self.structure.issuer_offset + issuer
        self.P[k, k] += notches * self.hyper.rating_shock

    # ----- prediction -----------------------------------------------------------------
    def ordered_state(self) -> FloatArray:
        """State mean with market levels made non-decreasing from best to worst rating
        bucket at every tenor node (precision-weighted isotonic regression).

        Used for reported estimates only (INV-9's structural half); the filter itself keeps
        the unconstrained state, since constraining it would bias later updates."""
        st = self.structure
        x = self.x.copy()
        levels = x[: st.n_market].reshape(st.n_buckets, st.n_nodes)
        weights = 1.0 / np.diag(self.P)[: st.n_market].reshape(st.n_buckets, st.n_nodes)
        for k in range(st.n_nodes):
            levels[:, k] = isotonic_increasing(levels[:, k], weights[:, k])
        x[: st.n_market] = levels.ravel()
        return x

    def common(
        self, idx: IntArray, w: FloatArray, ordered: bool = True
    ) -> tuple[FloatArray, FloatArray]:
        """Mean and variance of ``h' x`` for each row of loadings."""
        x = self.ordered_state() if ordered else self.x
        mean = np.einsum("nc,nc->n", w, x[idx])
        sub = self.P[idx[:, :, None], idx[:, None, :]]
        var = np.einsum("nc,ncd,nd->n", w, sub, w)
        return mean, np.maximum(var, 0.0)

    def predict(
        self, bond: IntArray, idx: IntArray, w: FloatArray, ordered: bool = True
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        """(common mean, common variance, bond effect, bond-effect variance) per row."""
        mean, var = self.common(idx, w, ordered)
        return mean, var, self.b[bond], self.v[bond]

    # ----- update ---------------------------------------------------------------------
    def update(self, batch: ObservationBatch) -> UpdateResult:
        result = UpdateResult()
        if len(batch.bond) == 0:
            return result
        mean, var, b, v = self.predict(batch.bond, batch.idx, batch.w, ordered=False)
        r_trade = self.noise.variance(batch.size_cr)
        pred = mean + batch.offset + b
        sd = np.sqrt(var + v + r_trade)
        z = (batch.y - pred) / sd
        keep = np.abs(z) <= self.robust.gate_k
        for k in np.flatnonzero(~keep):
            result.gated.append((int(k), float(z[k])))
        clip = keep & (np.abs(z) > self.robust.huber_k)
        result.clipped = int(clip.sum())
        y_eff = np.where(clip, pred + np.sign(z) * self.robust.huber_k * sd, batch.y)
        if not keep.any():
            return result

        bonds, inverse = np.unique(batch.bond[keep], return_inverse=True)
        prec = 1.0 / r_trade[keep]
        tot = np.bincount(inverse, weights=prec)
        y_agg = np.bincount(inverse, weights=prec * y_eff[keep]) / tot
        r_agg = 1.0 / tot
        first = np.zeros(len(bonds), dtype=np.int64)
        first[inverse[::-1]] = np.flatnonzero(keep)[::-1]
        idx, w = batch.idx[first], batch.w[first]
        off = batch.offset[first]
        result.loglik, result.n_obs = self._batch_update(bonds, y_agg, r_agg, idx, w, off)
        return result

    def _batch_update(
        self,
        bonds: IntArray,
        y: FloatArray,
        r: FloatArray,
        idx: IntArray,
        w: FloatArray,
        offset: FloatArray,
    ) -> tuple[float, int]:
        P = self.P
        pht = np.zeros((P.shape[0], len(bonds)))
        for c in range(idx.shape[1]):
            pht += P[:, idx[:, c]] * w[:, c]
        hpht = np.zeros((len(bonds), len(bonds)))
        for c in range(idx.shape[1]):
            hpht += w[:, c][:, None] * pht[idx[:, c], :]
        v = self.v[bonds]
        S = 0.5 * (hpht + hpht.T) + np.diag(v + r)
        nu = y - (np.einsum("nc,nc->n", w, self.x[idx]) + offset + self.b[bonds])
        try:
            chol = np.linalg.cholesky(S)
        except np.linalg.LinAlgError as exc:
            raise CovarianceError("innovation covariance S is not positive definite") from exc
        # With L L' = S:  W = P H' L^-T,  P_post = P - W W',  x += W L^-1 nu.
        # For the optimal gain this equals the Joseph form; it costs one triangular solve and
        # one rank-m product instead of four dense products, and W W' is PSD by construction.
        w_t = solve_triangular(chol, pht.T, lower=True, check_finite=False)
        u = solve_triangular(chol, nu, lower=True, check_finite=False)
        self.x += w_t.T @ u
        self.P = P - w_t.T @ w_t
        l_inv = solve_triangular(chol, np.eye(len(bonds)), lower=True, check_finite=False)
        s_inv_diag = np.einsum("ij,ij->j", l_inv, l_inv)
        s_nu = solve_triangular(chol.T, u, lower=False, check_finite=False)
        self.b[bonds] += v * s_nu
        self.v[bonds] = np.maximum(v - v * v * s_inv_diag, 1e-12)
        logdet = 2.0 * float(np.sum(np.log(np.diag(chol))))
        loglik = -0.5 * (logdet + float(u @ u) + len(bonds) * LOG_2PI)
        return loglik, len(bonds)

    # ----- numerical hygiene ----------------------------------------------------------
    def check_covariance(self, full: bool) -> None:
        """Raise :class:`CovarianceError` if ``P`` lost symmetry or positive semi-definiteness.

        The cheap check (finite, diagonal positive) runs every day. The full check, on
        request, also measures and removes rounding asymmetry and checks the smallest
        eigenvalue."""
        P = self.P
        diag = np.diag(P)
        if not np.all(np.isfinite(diag)) or not np.isfinite(float(P.sum())):
            raise CovarianceError("state covariance contains non-finite values")
        if np.min(diag) <= 0 or np.min(self.v) <= 0:
            raise CovarianceError("state covariance has a non-positive variance")
        if full:
            scale = float(np.max(diag))
            if np.max(np.abs(P - P.T)) > SYMMETRY_TOL * max(scale, 1.0):
                raise CovarianceError("state covariance is not symmetric")
            self.P = 0.5 * (P + P.T)
            smallest = float(np.linalg.eigvalsh(self.P)[0])
            if smallest < PSD_EIGEN_FLOOR * max(scale, 1.0):
                raise CovarianceError(f"state covariance not PSD (min eigenvalue {smallest})")
