"""Minimal inline-SVG charts with labelled axes: lines, bands, points, bars, rules."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from html import escape
from typing import Any

from numpy.typing import NDArray

Values = Sequence[float] | NDArray[Any]
PALETTE = ("#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed", "#0891b2", "#4b5563")


def nice_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    """Round-number ticks covering ``[lo, hi]``."""
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return []
    if hi <= lo:
        hi = lo + 1.0
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    ticks, v = [], math.ceil(lo / step) * step
    while v <= hi + 1e-9 * step:
        ticks.append(round(v, 10))
        v += step
    return ticks


def _fmt(v: float) -> str:
    if abs(v) >= 1000:
        return f"{v:,.0f}"
    if v != 0 and abs(v) < 0.01:
        return f"{v:.2g}"
    return f"{v:.2f}".rstrip("0").rstrip(".")


def _finite(*values: float) -> bool:
    return all(math.isfinite(v) for v in values)


@dataclass(frozen=True)
class Frame:
    left: float
    top: float
    w: float
    h: float
    x0: float
    x1: float
    y0: float
    y1: float

    def sx(self, v: float) -> float:
        return self.left + (v - self.x0) / (self.x1 - self.x0) * self.w

    def sy(self, v: float) -> float:
        return self.top + self.h - (v - self.y0) / (self.y1 - self.y0) * self.h


@dataclass(frozen=True)
class Line:
    xs: Values
    ys: Values
    color: str
    dash: bool = False
    width: float = 1.6

    def extent(self) -> tuple[list[float], list[float]]:
        return list(self.xs), list(self.ys)

    def render(self, f: Frame) -> str:
        pts = " ".join(
            f"{f.sx(x):.1f},{f.sy(y):.1f}"
            for x, y in zip(self.xs, self.ys, strict=True)
            if _finite(x, y)
        )
        dash = ' stroke-dasharray="5,4"' if self.dash else ""
        return (
            f'<polyline points="{pts}" fill="none" stroke="{self.color}" '
            f'stroke-width="{self.width}"{dash}/>'
        )


@dataclass(frozen=True)
class Band:
    xs: Values
    lo: Values
    hi: Values
    color: str
    opacity: float

    def extent(self) -> tuple[list[float], list[float]]:
        return list(self.xs), [*self.lo, *self.hi]

    def render(self, f: Frame) -> str:
        up = [f"{f.sx(x):.1f},{f.sy(y):.1f}" for x, y in zip(self.xs, self.hi, strict=True)]
        dn = [
            f"{f.sx(x):.1f},{f.sy(y):.1f}"
            for x, y in zip(self.xs[::-1], self.lo[::-1], strict=True)
        ]
        return (
            f'<polygon points="{" ".join(up + dn)}" fill="{self.color}" '
            f'fill-opacity="{self.opacity}" stroke="none"/>'
        )


@dataclass(frozen=True)
class Points:
    xs: Values
    ys: Values
    color: str
    sizes: Values | None = None
    opacity: float = 0.7

    def extent(self) -> tuple[list[float], list[float]]:
        return list(self.xs), list(self.ys)

    def render(self, f: Frame) -> str:
        sizes = self.sizes if self.sizes is not None else [2.5] * len(self.xs)
        return "".join(
            f'<circle cx="{f.sx(x):.1f}" cy="{f.sy(y):.1f}" r="{s:.1f}" fill="{self.color}" '
            f'fill-opacity="{self.opacity}"/>'
            for x, y, s in zip(self.xs, self.ys, sizes, strict=True)
            if _finite(x, y)
        )


@dataclass(frozen=True)
class Bars:
    ys: Values
    color: str
    offset: float = 0.0
    bar_width: float = 0.8

    def extent(self) -> tuple[list[float], list[float]]:
        return [-0.5, len(self.ys) - 0.5], [0.0, *self.ys]

    def render(self, f: Frame) -> str:
        unit = f.sx(1) - f.sx(0)
        bw, off = self.bar_width * unit, self.offset * unit
        return "".join(
            f'<rect x="{f.sx(i) - bw / 2 + off:.1f}" y="{min(f.sy(y), f.sy(0)):.1f}" '
            f'width="{bw:.1f}" height="{abs(f.sy(0) - f.sy(y)):.1f}" fill="{self.color}"/>'
            for i, y in enumerate(self.ys)
            if _finite(y)
        )


@dataclass(frozen=True)
class Rule:
    """A dashed vertical (``x``) or horizontal (``y``) reference line."""

    x: float | None = None
    y: float | None = None
    color: str = "#6b7280"
    label: str = ""

    def extent(self) -> tuple[list[float], list[float]]:
        return ([] if self.x is None else [self.x]), ([] if self.y is None else [self.y])

    def render(self, f: Frame) -> str:
        if self.x is not None:
            x = f.sx(self.x)
            return (
                f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{f.top}" y2="{f.top + f.h}" '
                f'stroke="{self.color}" stroke-dasharray="3,3"/>'
                f'<text x="{x + 3:.1f}" y="{f.top + 10}" class="lg">{escape(self.label)}'
                f"</text>"
            )
        assert self.y is not None
        y = f.sy(self.y)
        return (
            f'<line x1="{f.left}" x2="{f.left + f.w}" y1="{y:.1f}" y2="{y:.1f}" '
            f'stroke="{self.color}" stroke-dasharray="4,3"/>'
        )


Layer = Line | Band | Points | Bars | Rule


@dataclass
class Chart:
    """Accumulate layers, then render to an SVG string."""

    width: int = 640
    height: int = 300
    title: str = ""
    x_label: str = ""
    y_label: str = ""
    x_labels: Sequence[str] | None = None
    layers: list[Layer] = field(default_factory=list)
    legend: list[tuple[str, str]] = field(default_factory=list)

    def add(self, layer: Layer, label: str = "") -> Chart:
        self.layers.append(layer)
        if label:
            color = layer.color
            self.legend.append((label, color))
        return self

    def _extent(self) -> tuple[float, float, float, float]:
        xs: list[float] = []
        ys: list[float] = []
        for layer in self.layers:
            lx, ly = layer.extent()
            xs += [v for v in lx if math.isfinite(v)]
            ys += [v for v in ly if math.isfinite(v)]
        if not xs or not ys:
            return 0.0, 1.0, 0.0, 1.0
        y0, y1 = min(ys), max(ys)
        pad = 0.05 * (y1 - y0 or 1.0)
        x0, x1 = min(xs), max(xs)
        return x0, (x1 if x1 > x0 else x0 + 1.0), y0 - pad, y1 + pad

    def render(self) -> str:
        top, right, bottom, left = (44 if self.legend else 28), 16, 42, 58
        x0, x1, y0, y1 = self._extent()
        f = Frame(left, top, self.width - left - right, self.height - top - bottom, x0, x1, y0, y1)
        out = [
            f'<svg viewBox="0 0 {self.width} {self.height}" width="{self.width}" '
            f'height="{self.height}" class="chart" role="img" '
            f'aria-label="{escape(self.title)}" xmlns="http://www.w3.org/2000/svg">'
        ]
        if self.title:
            out.append(f'<text x="{left}" y="16" class="ct">{escape(self.title)}</text>')
        for t in nice_ticks(y0, y1):
            out.append(
                f'<line x1="{left}" x2="{left + f.w}" y1="{f.sy(t):.1f}" '
                f'y2="{f.sy(t):.1f}" class="grid"/><text x="{left - 6}" '
                f'y="{f.sy(t) + 4:.1f}" class="tick" text-anchor="end">{_fmt(t)}</text>'
            )
        base = top + f.h
        if self.x_labels is not None:
            step = max(1, math.ceil(len(self.x_labels) / 12))
            for i, lab in enumerate(self.x_labels):
                if i % step == 0:
                    out.append(
                        f'<text x="{f.sx(i):.1f}" y="{base + 16}" class="tick" '
                        f'text-anchor="middle">{escape(lab)}</text>'
                    )
        else:
            for t in nice_ticks(x0, x1, 6):
                out.append(
                    f'<text x="{f.sx(t):.1f}" y="{base + 16}" class="tick" '
                    f'text-anchor="middle">{_fmt(t)}</text>'
                )
        out.append(
            f'<line x1="{left}" x2="{left + f.w}" y1="{base}" y2="{base}" class="ax"/>'
            f'<line x1="{left}" x2="{left}" y1="{top}" y2="{base}" class="ax"/>'
        )
        if self.x_label:
            out.append(
                f'<text x="{left + f.w / 2:.0f}" y="{self.height - 6}" class="al" '
                f'text-anchor="middle">{escape(self.x_label)}</text>'
            )
        if self.y_label:
            out.append(
                f'<text transform="translate(14,{top + f.h / 2:.0f}) rotate(-90)" '
                f'class="al" text-anchor="middle">{escape(self.y_label)}</text>'
            )
        out += [layer.render(f) for layer in self.layers]
        lx = left + 8.0
        for label, color in self.legend:
            out.append(
                f'<rect x="{lx:.0f}" y="24" width="10" height="10" '
                f'fill="{color}"/><text x="{lx + 14:.0f}" y="33" class="lg">'
                f"{escape(label)}</text>"
            )
            lx += 22 + 6.5 * len(label)
        out.append("</svg>")
        return "".join(out)
