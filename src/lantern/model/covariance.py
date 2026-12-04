"""State covariance representations for the spread filter.

The state is ``[systematic (market nodes, sectors) | issuers]``. Two representations share
one interface, so the filter's update is written once:

* :class:`DenseCovariance` stores the full ``d x d`` matrix: exact, ``O(d^2)`` memory and
  ``O(d^2 m)`` work per daily batch of ``m`` observations. Right for a few hundred issuers.
* :class:`FactorCovariance` stores the systematic block ``S`` (``n_s x n_s``), every
  issuer-systematic covariance ``C`` (``n_s x n_i``) and every issuer variance ``D``
  exactly, and approximates only the issuer-issuer covariances by the part explained
  through the systematic factors:

      Cov(u_j, u_k) ~= C_j' S^-1 C_k          (j != k).

  This is the covariance of ``u_j = B_j' x_s + e_j`` with independent residuals ``e_j`` of
  variance ``E_j = D_j - C_j' S^-1 C_j``. After each update the exact posterior ``S``, ``C``
  and ``D`` of that structured prior are kept (moment matching), so ``E_j >= 0`` holds by
  the Schur complement of a PSD matrix and the representation is PSD by construction.
  Work per batch is ``O(n_s^2 n_i + n_s n_i m + n_i m^2)``, memory ``O(n_s n_i)``.

Both start from the same diagonal prior, and they coincide while no two issuers have been
updated by the same observations; with one issuer they are identical.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import solve_triangular

from lantern.core.errors import CovarianceError
from lantern.core.tolerances import PSD_EIGEN_FLOOR, SYMMETRY_TOL

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


def _check_diag(diag: FloatArray) -> None:
    if not np.all(np.isfinite(diag)):
        raise CovarianceError("state covariance contains non-finite values")
    if np.min(diag) <= 0:
        raise CovarianceError("state covariance has a non-positive variance")


def _check_psd(block: FloatArray, what: str) -> FloatArray:
    """Symmetrise ``block`` and confirm it is PSD within tolerance (Cholesky with a jitter
    equal to the eigenvalue floor, which is cheaper than an eigendecomposition)."""
    scale = max(float(np.max(np.diag(block))), 1.0)
    if np.max(np.abs(block - block.T)) > SYMMETRY_TOL * scale:
        raise CovarianceError(f"{what} is not symmetric")
    sym = 0.5 * (block + block.T)
    try:
        np.linalg.cholesky(sym - PSD_EIGEN_FLOOR * scale * np.eye(len(sym)))
    except np.linalg.LinAlgError as exc:
        raise CovarianceError(f"{what} is not positive semi-definite") from exc
    return sym


class DenseCovariance:
    """Full state covariance matrix (exact)."""

    kind = "dense"

    def __init__(self, p0: FloatArray) -> None:
        self.P = np.diag(np.asarray(p0, dtype=np.float64))
        self._diag = np.arange(len(p0))

    @property
    def dim(self) -> int:
        return len(self.P)

    def add_diag(self, amount: FloatArray) -> None:
        self.P[self._diag, self._diag] += amount

    def add_at(self, k: int, amount: float) -> None:
        self.P[k, k] += amount

    def diag(self) -> FloatArray:
        return np.asarray(np.diag(self.P))

    def entries(self, a: IntArray, b: IntArray) -> FloatArray:
        """``P[a, b]`` with numpy broadcasting of the index arrays."""
        return np.asarray(self.P[a, b])

    def columns(self, idx: IntArray, w: FloatArray) -> FloatArray:
        """``P H'`` (``d x m``) for loadings rows ``(idx, w)``."""
        out = np.zeros((self.dim, len(idx)))
        for c in range(idx.shape[1]):
            out += self.P[:, idx[:, c]] * w[:, c]
        return out

    def downdate(self, w_t: FloatArray) -> None:
        """``P <- P - W W'`` for ``W = w_t'`` (``d x m``)."""
        self.P -= w_t.T @ w_t

    def check(self, full: bool) -> None:
        _check_diag(self.diag())
        if not np.isfinite(float(self.P.sum())):
            raise CovarianceError("state covariance contains non-finite values")
        if full:
            self.P = _check_psd(self.P, "state covariance")

    def dense(self) -> FloatArray:
        return self.P


class FactorCovariance:
    """Systematic block, issuer-systematic covariances and issuer variances, with
    issuer-issuer covariances implied through the systematic factors."""

    kind = "factor"

    def __init__(self, p0: FloatArray, n_sys: int) -> None:
        p0 = np.asarray(p0, dtype=np.float64)
        self.n_sys = n_sys
        self.S = np.diag(p0[:n_sys])
        self.C = np.zeros((n_sys, len(p0) - n_sys))
        self.D = p0[n_sys:].copy()
        self._z: FloatArray | None = None

    @property
    def dim(self) -> int:
        return self.n_sys + len(self.D)

    def _changed(self) -> None:
        self._z = None

    def z(self) -> FloatArray:
        """``Z = L^-1 C`` with ``L L' = S``, so ``C_j' S^-1 C_k = Z_j' Z_k``."""
        if self._z is None:
            try:
                chol = np.linalg.cholesky(self.S)
            except np.linalg.LinAlgError as exc:
                raise CovarianceError("systematic covariance is not positive definite") from exc
            self._z = solve_triangular(chol, self.C, lower=True, check_finite=False)
        return self._z

    def residual(self) -> FloatArray:
        """``E_j = D_j - C_j' S^-1 C_j``: issuer variance not explained by the factors."""
        z = self.z()
        return np.asarray(self.D - np.einsum("ij,ij->j", z, z))

    def add_diag(self, amount: FloatArray) -> None:
        ns = self.n_sys
        self.S[np.arange(ns), np.arange(ns)] += amount[:ns]
        self.D += amount[ns:]
        self._changed()

    def add_at(self, k: int, amount: float) -> None:
        if k < self.n_sys:
            self.S[k, k] += amount
        else:
            self.D[k - self.n_sys] += amount
        self._changed()

    def diag(self) -> FloatArray:
        return np.concatenate([np.diag(self.S), self.D])

    def entries(self, a: IntArray, b: IntArray) -> FloatArray:
        A, B = np.broadcast_arrays(np.asarray(a), np.asarray(b))
        ns = self.n_sys
        out = np.empty(A.shape)
        a_sys, b_sys = ns > A, ns > B
        m = a_sys & b_sys
        out[m] = self.S[A[m], B[m]]
        m = a_sys & ~b_sys
        out[m] = self.C[A[m], B[m] - ns]
        m = ~a_sys & b_sys
        out[m] = self.C[B[m], A[m] - ns]
        m = ~a_sys & ~b_sys
        if m.any():
            ia, ib = A[m] - ns, B[m] - ns
            z = self.z()
            cross = np.einsum("ij,ij->j", z[:, ia], z[:, ib])
            out[m] = np.where(ia == ib, self.D[ia], cross)
        return out

    def columns(self, idx: IntArray, w: FloatArray) -> FloatArray:
        ns, m = self.n_sys, len(idx)
        z = self.z()
        resid = self.residual()
        out = np.zeros((self.dim, m))
        h_sys = np.zeros((ns, m))  # systematic loadings H_s'
        z_iss = np.zeros((ns, m))  # sum over issuer loadings of w * Z_j
        rows = np.arange(m)
        for c in range(idx.shape[1]):
            k, wc = idx[:, c], w[:, c]
            s = k < ns
            if s.any():
                out[:ns, rows[s]] += self.S[:, k[s]] * wc[s]
                np.add.at(h_sys, (k[s], rows[s]), wc[s])
            i = ~s
            if i.any():
                j = k[i] - ns
                out[:ns, rows[i]] += self.C[:, j] * wc[i]
                z_iss[:, rows[i]] += z[:, j] * wc[i]
                np.add.at(out, (ns + j, rows[i]), resid[j] * wc[i])
        out[ns:] += self.C.T @ h_sys + z.T @ z_iss
        return out

    def downdate(self, w_t: FloatArray) -> None:
        ns = self.n_sys
        w_s, w_i = w_t[:, :ns], w_t[:, ns:]
        self.S -= w_s.T @ w_s
        self.C -= w_s.T @ w_i
        self.D -= np.einsum("mj,mj->j", w_i, w_i)
        self._changed()

    def check(self, full: bool) -> None:
        _check_diag(self.diag())
        if not (np.isfinite(float(self.S.sum())) and np.isfinite(float(self.C.sum()))):
            raise CovarianceError("state covariance contains non-finite values")
        if full:
            self.S = _check_psd(self.S, "systematic covariance")
            self._changed()
            resid = self.residual()
            scale = max(float(np.max(self.D)), 1.0)
            if np.min(resid) < PSD_EIGEN_FLOOR * scale:
                raise CovarianceError(
                    f"issuer residual variance negative ({float(np.min(resid)):.3g})"
                )

    def dense(self) -> FloatArray:
        """The full implied matrix (for tests and small universes only)."""
        z = self.z()
        iss = z.T @ z
        iss[np.diag_indices_from(iss)] = self.D
        return np.block([[self.S, self.C], [self.C.T, iss]])


Covariance = DenseCovariance | FactorCovariance
