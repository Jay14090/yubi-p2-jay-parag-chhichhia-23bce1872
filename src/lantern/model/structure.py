"""Factor structure: which latent states each bond loads on, and when.

State vector layout (dimension ``D = R K + S + I``):

* ``R x K`` market states: rating bucket ``r`` at tenor node ``k``;
* ``S`` sector states;
* ``I`` issuer states.

A bond with remaining maturity ``T`` between nodes ``n_k <= T < n_{k+1}`` loads on market
states ``(r, k)`` and ``(r, k+1)`` with linear-interpolation weights, so its market component
moves smoothly as it rolls down the curve (flat beyond the first and last nodes). It loads
with weight one on its sector and issuer states. Each observation row therefore has four
(index, weight) pairs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from lantern.core.ratings import RatingScale

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
DAYS_PER_YEAR = 365.25


@dataclass(frozen=True)
class FactorStructure:
    nodes: FloatArray
    n_buckets: int
    sector_names: tuple[str, ...]
    issuer_ids: tuple[str, ...]
    bond_sector: IntArray
    bond_issuer: IntArray
    bond_maturity: IntArray
    bond_rating0: IntArray
    bucket_of_rating: IntArray

    @classmethod
    def build(
        cls, bonds: pd.DataFrame, maturity_days: IntArray, scale: RatingScale, nodes: list[float]
    ) -> FactorStructure:
        sectors = tuple(sorted(bonds["sector"].astype(str).unique()))
        issuers = tuple(sorted(bonds["issuer_id"].astype(str).unique()))
        sector_pos = {s: i for i, s in enumerate(sectors)}
        issuer_pos = {s: i for i, s in enumerate(issuers)}
        return cls(
            nodes=np.asarray(nodes, dtype=np.float64),
            n_buckets=len(scale.buckets),
            sector_names=sectors,
            issuer_ids=issuers,
            bond_sector=np.array([sector_pos[s] for s in bonds["sector"].astype(str)]),
            bond_issuer=np.array([issuer_pos[s] for s in bonds["issuer_id"].astype(str)]),
            bond_maturity=np.asarray(maturity_days, dtype=np.int64),
            bond_rating0=bonds["rating_ordinal"].to_numpy(dtype=np.int64),
            bucket_of_rating=np.array([scale.bucket(r) for r in scale.scale], dtype=np.int64),
        )

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def n_market(self) -> int:
        return self.n_buckets * self.n_nodes

    @property
    def sector_offset(self) -> int:
        return self.n_market

    @property
    def issuer_offset(self) -> int:
        return self.n_market + len(self.sector_names)

    @property
    def dim(self) -> int:
        return self.issuer_offset + len(self.issuer_ids)

    @property
    def n_bonds(self) -> int:
        return len(self.bond_issuer)

    def tenor_weights(self, bond: IntArray, day: IntArray | int) -> tuple[IntArray, FloatArray]:
        """Left node index and left weight for each bond's remaining maturity on ``day``."""
        tenor = (self.bond_maturity[bond] - np.asarray(day)) / DAYS_PER_YEAR
        nodes = self.nodes
        right = np.clip(np.searchsorted(nodes, tenor, side="right"), 1, max(len(nodes) - 1, 1))
        left = right - 1
        if len(nodes) == 1:
            return np.zeros(len(bond), dtype=np.int64), np.ones(len(bond))
        span = nodes[right] - nodes[left]
        w_left = np.clip((nodes[right] - tenor) / span, 0.0, 1.0)
        return left.astype(np.int64), w_left

    def loadings(
        self, bond: IntArray, day: IntArray | int, rating: IntArray
    ) -> tuple[IntArray, FloatArray]:
        """(n, 4) state indices and weights: two market nodes, sector, issuer."""
        bond = np.asarray(bond, dtype=np.int64)
        bucket = self.bucket_of_rating[np.asarray(rating, dtype=np.int64)]
        left, w_left = self.tenor_weights(bond, day)
        right = np.minimum(left + 1, self.n_nodes - 1)
        idx = np.column_stack(
            [
                bucket * self.n_nodes + left,
                bucket * self.n_nodes + right,
                self.sector_offset + self.bond_sector[bond],
                self.issuer_offset + self.bond_issuer[bond],
            ]
        ).astype(np.int64)
        w = np.column_stack([w_left, 1.0 - w_left, np.ones(len(bond)), np.ones(len(bond))])
        return idx, w


@dataclass
class RatingBook:
    """Current rating ordinal of every bond, updated by issuer-level rating actions.

    An action moves every bond of the issuer by the action's notch change (new - old), so
    bond-level differences such as a subordinated issue rated below the senior ones persist.
    """

    rating: IntArray
    bond_issuer: IntArray
    issuer_pos: dict[str, int]
    scale: RatingScale

    @classmethod
    def start(cls, structure: FactorStructure, scale: RatingScale) -> RatingBook:
        return cls(
            structure.bond_rating0.copy(),
            structure.bond_issuer,
            {s: i for i, s in enumerate(structure.issuer_ids)},
            scale,
        )

    def apply(self, actions: pd.DataFrame) -> list[tuple[int, int]]:
        """Apply a day's actions; return (issuer index, absolute notch change) pairs."""
        moved: list[tuple[int, int]] = []
        top = len(self.scale.scale) - 1
        for issuer_id, old, new in zip(
            actions["issuer_id"], actions["old_rating"], actions["new_rating"], strict=True
        ):
            j = self.issuer_pos.get(str(issuer_id))
            if j is None:
                continue
            members = self.bond_issuer == j
            if not members.any():
                continue
            new_ord = self.scale.ordinal(str(new))
            if old:
                delta = new_ord - self.scale.ordinal(str(old))
            else:
                delta = new_ord - int(np.round(np.median(self.rating[members])))
            self.rating[members] = np.clip(self.rating[members] + delta, 0, top)
            if delta:
                moved.append((j, abs(delta)))
        return moved
