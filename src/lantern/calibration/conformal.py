"""Normalised split conformal prediction with Mondrian groups and adaptive levels.

Score of a calibration trade: ``s = |y - y_hat| / sigma_hat``. For ``n`` exchangeable
calibration scores and a new exchangeable point, the interval ``y_hat +/- q sigma_hat`` with

    q = s_(k),   k = ceil((n + 1) * level)          (k-th smallest score)

covers with probability at least ``level`` (and at most ``level + 1/(n+1)`` without ties).
If ``k > n`` no finite interval has the guarantee and ``q = inf``.

Mondrian: the same construction within each group (staleness band x rating bucket) gives
the guarantee conditionally on the group. Groups with fewer than ``min_group_size`` scores
back off to their rating bucket (all staleness bands), then to the staleness band (all
ratings), then to all scores; the back-off is reported. Rating comes first because score
scale differs most across ratings (high-yield errors are larger relative to the model's
sd), while the scale model already absorbs most of the staleness effect.
Multipliers are then made non-decreasing in staleness within each rating bucket (so a staler
bond never gets a narrower band, INV-7) and non-decreasing in level (nesting, INV-6). Taking
maxima only enlarges intervals, so it preserves the guarantees.

ACI (Gibbs and Candes, 2021): per level, ``alpha_{t+1} = alpha_t + gamma (alpha - err_t)``,
where ``err_t`` is the miss indicator of observation ``t``. Trades arrive in daily batches,
so one day's update applies the per-observation steps together:
``alpha += gamma * sum_i (alpha - err_i)``. Under arbitrary distribution
shift the long-run average miscoverage converges to ``alpha`` (a frequency statement over
time, not a per-trade probability). The adaptive level is kept in
``[min_level, max_level]`` so intervals stay finite.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from lantern.core.config import CalibrationConfig
from lantern.core.errors import CalibrationError

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


def conformal_quantile(scores: FloatArray, level: float) -> float:
    """Finite-sample conformal quantile: the ``ceil((n+1) level)``-th smallest score."""
    s = np.sort(np.asarray(scores, dtype=np.float64))
    n = len(s)
    if n == 0:
        return math.inf
    k = math.ceil((n + 1) * level - 1e-12)
    if k <= 0:
        return 0.0
    return math.inf if k > n else float(s[k - 1])


def staleness_band(staleness: FloatArray, edges: list[float]) -> IntArray:
    """Band index: 0 for ``< edges[0]`` up to ``len(edges)`` for ``>= edges[-1]``."""
    return np.searchsorted(np.asarray(edges), np.asarray(staleness), side="right").astype(np.int64)


@dataclass(frozen=True)
class GroupStats:
    n: int
    source: str  # "group", "rating", "staleness" or "global"


@dataclass
class Calibrator:
    """Fitted calibration scores, grouped by (staleness band, rating bucket)."""

    levels: tuple[float, ...]
    n_bands: int
    n_buckets: int
    min_group_size: int
    scores: FloatArray
    band: IntArray
    bucket: IntArray
    stats: dict[tuple[int, int], GroupStats] = field(default_factory=dict)

    @classmethod
    def fit(
        cls,
        scores: FloatArray,
        band: IntArray,
        bucket: IntArray,
        n_bands: int,
        n_buckets: int,
        cfg: CalibrationConfig,
    ) -> Calibrator:
        s = np.asarray(scores, dtype=np.float64)
        ok = np.isfinite(s)
        if ok.sum() < math.ceil(1 / (1 - max(cfg.levels))):
            raise CalibrationError(
                f"{int(ok.sum())} calibration scores cannot support level {max(cfg.levels)}"
            )
        cal = cls(
            tuple(cfg.levels),
            n_bands,
            n_buckets,
            cfg.min_group_size,
            s[ok],
            np.asarray(band)[ok],
            np.asarray(bucket)[ok],
        )
        for g in range(n_bands):
            for r in range(n_buckets):
                n_g = int(np.sum((cal.band == g) & (cal.bucket == r)))
                n_r = int(np.sum(cal.bucket == r))
                n_s = int(np.sum(cal.band == g))
                if n_g >= cfg.min_group_size:
                    cal.stats[(g, r)] = GroupStats(n_g, "group")
                elif n_r >= cfg.min_group_size:
                    cal.stats[(g, r)] = GroupStats(n_r, "rating")
                elif n_s >= cfg.min_group_size:
                    cal.stats[(g, r)] = GroupStats(n_s, "staleness")
                else:
                    cal.stats[(g, r)] = GroupStats(len(cal.scores), "global")
        return cal

    @property
    def n(self) -> int:
        return len(self.scores)

    def _group_scores(self, g: int, r: int) -> FloatArray:
        source = self.stats[(g, r)].source
        if source == "group":
            return np.asarray(self.scores[(self.band == g) & (self.bucket == r)])
        if source == "rating":
            return np.asarray(self.scores[self.bucket == r])
        if source == "staleness":
            return np.asarray(self.scores[self.band == g])
        return self.scores

    def table(self, level: float, mondrian: bool = True) -> FloatArray:
        """Multipliers by (band, bucket) at one level, monotone in staleness."""
        if not mondrian:
            return np.full((self.n_bands, self.n_buckets), conformal_quantile(self.scores, level))
        out = np.empty((self.n_bands, self.n_buckets))
        for g, r in self.stats:
            out[g, r] = conformal_quantile(self._group_scores(g, r), level)
        return np.maximum.accumulate(out, axis=0)

    def tables(self, levels: tuple[float, ...] | None = None, mondrian: bool = True) -> FloatArray:
        """(L, bands, buckets) multipliers for increasing levels, nested by construction."""
        lv = self.levels if levels is None else levels
        stack = np.stack([self.table(level, mondrian) for level in lv])
        return np.maximum.accumulate(stack, axis=0)

    def multipliers(
        self,
        band: IntArray,
        bucket: IntArray,
        levels: tuple[float, ...] | None = None,
        mondrian: bool = True,
    ) -> FloatArray:
        """(n, L) multipliers for points in the given groups."""
        t = self.tables(levels, mondrian)
        return np.asarray(t[:, np.asarray(band), np.asarray(bucket)].T)

    def score_cdf(
        self, score: FloatArray, band: IntArray, bucket: IntArray, mondrian: bool = True
    ) -> FloatArray:
        """Empirical CDF of the (group's) calibration scores at ``score``, for PIT values."""
        if not mondrian:
            ref = np.sort(self.scores)
            return np.searchsorted(ref, score, side="right") / (len(ref) + 1.0)
        out = np.empty(len(score))
        for g, r in self.stats:
            sel = (band == g) & (bucket == r)
            if sel.any():
                ref = np.sort(self._group_scores(g, r))
                out[sel] = np.searchsorted(ref, score[sel], side="right") / (len(ref) + 1.0)
        return out


@dataclass
class ACIState:
    """Adaptive levels, one per nominal level."""

    target: tuple[float, ...]
    level: FloatArray
    gamma: float
    min_level: float
    max_level: float
    history: list[FloatArray] = field(default_factory=list)

    @classmethod
    def start(cls, cfg: CalibrationConfig) -> ACIState:
        return cls(
            tuple(cfg.levels),
            np.asarray(cfg.levels, dtype=np.float64),
            cfg.aci.gamma,
            cfg.aci.min_level,
            cfg.aci.max_level,
        )

    def current(self) -> tuple[float, ...]:
        """Current adaptive levels, made non-decreasing so intervals stay nested."""
        return tuple(np.maximum.accumulate(self.level).tolist())

    def update(self, miss: NDArray[np.bool_]) -> None:
        """Update with a batch of miss indicators, shape (n, L): one step per observation."""
        if miss.size == 0:
            return
        excess = (1.0 - np.asarray(self.target)) * miss.shape[0] - miss.sum(axis=0)
        alpha = 1.0 - self.level + self.gamma * excess
        self.level = np.clip(1.0 - alpha, self.min_level, self.max_level)
        self.history.append(self.level.copy())


def finite_multipliers(m: FloatArray, scores: FloatArray) -> FloatArray:
    """Replace infinite multipliers (group too small for the level) by the largest
    calibration score. One rule for the backtest, the ACI stream and live valuation, so
    the procedure that is scored is the one that is deployed. Nesting across levels is
    kept because every finite group multiplier is at most the largest score."""
    return np.where(np.isfinite(m), m, float(np.nanmax(scores)))
