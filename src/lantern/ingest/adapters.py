"""Turn raw files into validated, normalised :class:`MarketData`.

Strict where it matters (impossible rows never reach a model) and forgiving everywhere else
(column aliases, date formats, percentage or decimal yields, extra columns, missing optional
fields). Rejected rows go to a quarantine table with a reason; every inferred default is
recorded in ``IngestResult.inferences`` and logged.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import ValidationError

from lantern.calendar.business import BusinessCalendar, load_calendar
from lantern.core.config import LanternConfig
from lantern.core.dates import parse_date, to_days
from lantern.core.errors import ConventionError, DataError, LanternError
from lantern.core.models import AmortizationStep, BondStatic, CouponStep
from lantern.core.ratings import RatingScale
from lantern.core.snapshot import MarketData
from lantern.ingest.readers import find_table, normalise_columns, read_table
from lantern.pricing import engine
from lantern.pricing.cashflows import BondCashflows
from lantern.pricing.universe import Universe, bond_cashflows

log = logging.getLogger("lantern.ingest")
CRORE = 1e7
TABLES = ("bonds", "trades", "curve", "ratings")


@dataclass
class Quarantine:
    rows: list[dict[str, Any]] = field(default_factory=list)

    def add(self, table: str, row: int, key: str, reason: str) -> None:
        self.rows.append({"table": table, "row": int(row), "key": key, "reason": reason})

    def add_many(
        self, table: str, frame: pd.DataFrame, mask: np.ndarray, key: str, reason: str
    ) -> None:
        for idx in frame.index[mask]:
            self.add(table, int(idx), str(frame.at[idx, key]) if key in frame else "", reason)

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=["table", "row", "key", "reason"])


@dataclass
class IngestResult:
    market: MarketData
    universe: Universe
    quarantine: pd.DataFrame
    inferences: list[str]
    calendar: BusinessCalendar
    sources: dict[str, str]


class _Inferences:
    def __init__(self) -> None:
        self.items: list[str] = []

    def note(self, message: str) -> None:
        self.items.append(message)
        log.info("inferred: %s", message)


def _as_percent_scaled(
    series: pd.Series, header: str | None, what: str, notes: _Inferences
) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").astype(float)
    finite = values[np.isfinite(values)]
    marked = header is not None and ("%" in header or "pct" in header.lower())
    if marked or (len(finite) and float(np.median(np.abs(finite))) > 1.0):
        notes.note(f"{what} interpreted as percent and divided by 100")
        return values / 100.0
    return values


def _parse_dates(series: pd.Series) -> list[Any]:
    out: list[Any] = []
    for value in series:
        if value is None or (isinstance(value, float) and math.isnan(value)) or value == "":
            out.append(None)
            continue
        try:
            out.append(parse_date(value))
        except ValueError:
            out.append(None)
    return out


def _parse_schedule(value: Any) -> tuple[tuple[Any, float], ...]:
    if value is None or (isinstance(value, float) and math.isnan(value)) or value == "":
        return ()
    items = json.loads(value) if isinstance(value, str) else value
    return tuple((parse_date(d), float(x)) for d, x in items)


def _as_bool(value: Any) -> bool:
    return str(value).strip().lower() in ("1", "true", "yes", "y", "secured")


def _load_bonds(
    raw: pd.DataFrame,
    cfg: LanternConfig,
    calendar: BusinessCalendar,
    scale: RatingScale,
    q: Quarantine,
    notes: _Inferences,
) -> tuple[pd.DataFrame, list[BondCashflows]]:
    frame, origin = normalise_columns(raw, cfg.ingest.column_aliases)
    frame = frame.reset_index(drop=True)
    for required in ("isin", "maturity_date", "issue_date", "rating"):
        if required not in frame:
            raise DataError(f"bond master is missing required column {required!r}")
    conv, ing = cfg.conventions, cfg.ingest
    n = len(frame)
    defaults: dict[str, Any] = {
        "issuer_name": None,
        "sector": ing.default_sector,
        "seniority": ing.default_seniority,
        "secured": ing.default_secured,
        "issue_size_cr": ing.default_issue_size_cr,
        "frequency": conv.default_frequency,
        "day_count": conv.default_day_count,
        "bdc": conv.default_bdc,
        "face_value": conv.face_value,
        "currency": "INR",
    }
    for col, value in defaults.items():
        if col not in frame:
            frame[col] = value
            notes.note(f"bond column {col!r} missing; default {value!r} applied to {n} bonds")
    if "issuer_id" not in frame:
        frame["issuer_id"] = frame["isin"].astype(str).str[2:7]
        notes.note("issuer_id missing; derived from ISIN issuer code (characters 3-7)")
    if "coupon_rate" not in frame:
        frame["coupon_rate"] = 0.0
        notes.note("coupon_rate missing; all bonds treated as zero coupon")
    frame["coupon_rate"] = _as_percent_scaled(
        frame["coupon_rate"], origin.get("coupon_rate"), "coupon_rate", notes
    )

    rows: list[dict[str, Any]] = []
    cashflows: list[BondCashflows] = []
    seen: set[str] = set()
    issue_dates = _parse_dates(frame["issue_date"])
    maturity_dates = _parse_dates(frame["maturity_date"])
    for pos, row in enumerate(frame.to_dict("records")):
        isin = str(row["isin"]).strip()
        try:
            if isin in seen:
                raise DataError("duplicate ISIN")
            rating = scale.normalise(row["rating"])
            if rating is None:
                raise DataError(f"rating {row['rating']!r} is not on the configured scale")
            if issue_dates[pos] is None or maturity_dates[pos] is None:
                raise DataError("unparseable issue or maturity date")
            coupon = float(row["coupon_rate"])
            steps = _parse_schedule(row.get("step_schedule"))
            amort = _parse_schedule(row.get("amortization_schedule"))
            freq = int(float(row["frequency"]))
            ctype = str(row.get("coupon_type") or "").strip().lower()
            if not ctype or ctype == "nan":
                ctype = "zero" if coupon == 0.0 else ("step" if steps else "fixed")
            if ctype == "zero":
                freq = 0
            if not math.isfinite(coupon) or coupon > ing.max_coupon_rate or coupon < 0:
                raise DataError(f"coupon rate {coupon} outside [0, {ing.max_coupon_rate}]")
            record = BondStatic.model_validate(
                {
                    "isin": isin,
                    "issuer_id": str(row["issuer_id"]),
                    "issuer_name": str(
                        row["issuer_name"] if row["issuer_name"] is not None else row["issuer_id"]
                    ),
                    "sector": str(row["sector"]),
                    "rating": rating,
                    "coupon_rate": coupon,
                    "coupon_type": ctype,
                    "frequency": freq,
                    "day_count": str(row["day_count"]),
                    "bdc": str(row["bdc"]).lower(),
                    "issue_date": issue_dates[pos],
                    "maturity_date": maturity_dates[pos],
                    "face_value": float(row["face_value"]),
                    "amortization_schedule": tuple(
                        AmortizationStep(date=d, fraction=f) for d, f in amort
                    )
                    or None,
                    "step_schedule": tuple(CouponStep(date=d, rate=r) for d, r in steps) or None,
                    "seniority": str(row["seniority"]).lower(),
                    "secured": _as_bool(row["secured"]),
                    "issue_size_cr": float(row["issue_size_cr"]),
                    "currency": str(row["currency"]),
                }
            )
        except (ValidationError, DataError, ValueError, TypeError) as exc:
            q.add("bonds", pos, isin, _short(exc))
            continue
        entry = record.model_dump()
        entry["amortization"] = tuple(
            (s["date"], s["fraction"]) for s in entry.pop("amortization_schedule") or ()
        )
        entry["steps"] = tuple((s["date"], s["rate"]) for s in entry.pop("step_schedule") or ())
        try:
            cf = bond_cashflows(entry, cfg, calendar, isin)
        except LanternError as exc:
            q.add("bonds", pos, isin, _short(exc))
            continue
        seen.add(isin)
        entry["issue_day"] = to_days(record.issue_date)
        entry["maturity_day"] = to_days(record.maturity_date)
        entry["rating_ordinal"] = scale.ordinal(rating)
        entry["rating_bucket"] = scale.bucket(rating)
        entry["callable"] = bool(row.get("call_schedule") not in (None, "", float("nan")))
        rows.append(entry)
        cashflows.append(cf)
    if not rows:
        raise DataError("no valid bonds after validation")
    bonds = pd.DataFrame(rows).set_index("isin")
    order = np.argsort(bonds.index.to_numpy(), kind="stable")
    bonds = bonds.iloc[order]
    bonds.index.name = "isin"
    return bonds, [cashflows[i] for i in order]


def _short(exc: Exception) -> str:
    text = str(exc).replace("\n", " ")
    return text[:300]


def _parse_timestamps(raw: pd.Series, timezone: str, notes: _Inferences) -> pd.Series:
    """Trade timestamps in UTC; unparseable cells become NaT (quarantined by the caller).

    Naive stamps are local to ``timezone``. A column mixing naive and offset-carrying
    stamps (or several offsets) is parsed cell by cell with the same rule."""
    try:
        ts = pd.to_datetime(raw, errors="coerce", utc=False, format="mixed")
    except (ValueError, TypeError):
        notes.note(f"trade timestamps mix timezones; naive ones localised to {timezone}")
        return pd.Series(
            [_one_timestamp(v, timezone) for v in raw], index=raw.index, dtype="datetime64[ns, UTC]"
        )
    if ts.dt.tz is None:
        notes.note(f"trade timestamps are timezone-naive; localised to {timezone}")
        ts = ts.dt.tz_localize(timezone, ambiguous="NaT", nonexistent="NaT")
    return ts.dt.tz_convert("UTC")


def _one_timestamp(value: object, timezone: str) -> object:
    """One cell to a UTC ``Timestamp``, or ``NaT`` when it does not parse."""
    try:
        stamp = pd.Timestamp(value)  # type: ignore[call-overload]
    except (ValueError, TypeError, OverflowError):
        return pd.NaT
    if pd.isna(stamp):
        return pd.NaT
    try:
        if stamp.tzinfo is None:
            stamp = stamp.tz_localize(timezone, ambiguous="NaT", nonexistent="NaT")
        return stamp.tz_convert("UTC")
    except (ValueError, TypeError, OverflowError):
        return pd.NaT


def _load_trades(
    raw: pd.DataFrame, cfg: LanternConfig, universe: Universe, q: Quarantine, notes: _Inferences
) -> pd.DataFrame:
    frame, origin = normalise_columns(raw, cfg.ingest.column_aliases)
    if "isin" not in frame or "ts" not in frame:
        raise DataError("trade tape needs 'isin' and a timestamp column")
    frame = frame.reset_index(drop=True)
    frame["isin"] = frame["isin"].astype(str).str.strip()
    price = (
        pd.to_numeric(frame["price"], errors="coerce").astype(float)
        if "price" in frame
        else pd.Series(np.nan, index=frame.index)
    )
    yld = (
        _as_percent_scaled(frame["yield"], origin.get("yield"), "trade yield", notes)
        if "yield" in frame
        else pd.Series(np.nan, index=frame.index)
    )

    ts = _parse_timestamps(frame["ts"], cfg.run.timezone, notes)
    local = ts.dt.tz_convert(cfg.run.timezone).dt.tz_localize(None)
    day = local.to_numpy().astype("datetime64[D]").astype(np.int64)

    if "notional" in frame:
        notional = pd.to_numeric(frame["notional"], errors="coerce").astype(float)
    elif "quantity" in frame:
        bond_fv = universe.bonds["face_value"].reindex(frame["isin"]).to_numpy()
        notional = pd.to_numeric(frame["quantity"], errors="coerce").astype(float) * bond_fv
        notes.note("trade notional derived as quantity x bond face value")
    else:
        notional = pd.Series(cfg.ingest.default_notional_cr * CRORE, index=frame.index)
        notes.note(f"trade size missing; default {cfg.ingest.default_notional_cr} cr applied")

    bond = universe.index_of(frame["isin"])
    ing = cfg.ingest
    checks: list[tuple[np.ndarray, str]] = [
        (bond < 0, "unknown ISIN"),
        (ts.isna().to_numpy(), "unparseable timestamp"),
        (~(np.isfinite(price.to_numpy()) | np.isfinite(yld.to_numpy())), "neither price nor yield"),
        ((price <= 0).to_numpy(), "non-positive price"),
        (
            ((price < ing.min_clean_price) | (price > ing.max_clean_price)).to_numpy(),
            "price outside sanity bounds",
        ),
        (np.abs(yld.to_numpy()) > ing.max_abs_yield, "yield outside sanity bound"),
        (
            ~(np.isfinite(notional.to_numpy()) & (notional.to_numpy() > 0)),
            "non-positive or missing size",
        ),
    ]
    bad = np.zeros(len(frame), dtype=bool)
    for mask, reason in checks:
        new = mask & ~bad
        q.add_many("trades", frame, new, "isin", reason)
        bad |= mask
    ok = ~bad
    settle = np.full(len(frame), -1, dtype=np.int64)
    settle[ok] = universe.settlement(day[ok])
    table = universe.table
    life = np.zeros(len(frame), dtype=bool)
    life[ok] = (settle[ok] >= table.first_day()[bond[ok]]) & (
        settle[ok] < table.maturity()[bond[ok]]
    )
    q.add_many("trades", frame, ok & ~life, "isin", "settlement outside the bond's life")
    ok &= life

    idx = np.flatnonzero(ok)
    batch = engine.prepare(table, bond[idx], settle[idx])
    p, y = price.to_numpy()[idx], yld.to_numpy()[idx]
    has_p = np.isfinite(p)
    implied_clean = engine.clean_from_yield(batch, np.where(np.isfinite(y), y, 0.0))
    clean = np.where(has_p, p, implied_clean)
    n_from_yield = int((~has_p).sum())
    if n_from_yield:
        notes.note(f"{n_from_yield} trade prices derived from yield")
    conflict = has_p & np.isfinite(y) & (np.abs(implied_clean - p) > ing.price_yield_conflict)
    if conflict.any():
        notes.note(
            f"{int(conflict.sum())} trades had inconsistent price and yield; "
            "price kept and yield recomputed"
        )
    solved = engine.yield_from_dirty(
        batch,
        clean + batch.accrued,
        cfg.solver.yield_tol,
        cfg.solver.max_iter,
        cfg.solver.yield_bracket,
    )
    good = solved.converged & np.isfinite(clean) & (clean > 0)
    q.add_many("trades", frame.iloc[idx], ~good, "isin", "price and yield irreconcilable")
    keep = idx[good]
    out = pd.DataFrame(
        {
            "isin": frame["isin"].to_numpy()[keep],
            "ts": ts.to_numpy()[keep],
            "day": day[keep],
            "price": clean[good],
            "yld": solved.values[good],
            "notional": notional.to_numpy()[keep],
            "bond": bond[keep],
            "settle": settle[keep],
            "accrued": batch.accrued[good],
        }
    )
    out["ts"] = pd.to_datetime(out["ts"], utc=True)
    if "trade_id" in frame:
        out["trade_id"] = frame["trade_id"].astype(str).to_numpy()[keep]
    else:
        out["trade_id"] = _content_ids(out).to_numpy()
    out = out.sort_values(["day", "ts", "isin", "price", "notional"], kind="stable")
    return out.reset_index(drop=True)


def _content_ids(out: pd.DataFrame) -> pd.Series:
    """Identifiers from parsed row content, independent of row order and file format."""
    key = pd.DataFrame(
        {
            "isin": out["isin"].astype(str),
            "ts": out["ts"].astype("int64"),
            "price": out["price"].round(8),
            "notional": out["notional"].round(2),
        }
    )
    hashed = pd.util.hash_pandas_object(key, index=False)
    return hashed.map(lambda h: f"h{h:016x}")


def _load_curve(
    raw: pd.DataFrame, cfg: LanternConfig, q: Quarantine, notes: _Inferences
) -> pd.DataFrame:
    frame, origin = normalise_columns(raw, cfg.ingest.column_aliases)
    for col in ("date", "tenor_years", "yield"):
        if col not in frame:
            raise DataError(f"curve file is missing column {col!r}")
    frame = frame.reset_index(drop=True)
    dates = _parse_dates(frame["date"])
    tenor = pd.to_numeric(frame["tenor_years"], errors="coerce").astype(float)
    yld = _as_percent_scaled(frame["yield"], origin.get("yield"), "curve yield", notes)
    bad = (
        np.array([d is None for d in dates])
        | ~np.isfinite(tenor.to_numpy())
        | (tenor <= 0).to_numpy()
        | ~np.isfinite(yld).to_numpy()
        | (np.abs(yld) > cfg.ingest.max_abs_yield).to_numpy()
    )
    q.add_many("curve", frame, bad, "date", "invalid curve quote")
    keep = ~bad
    out = pd.DataFrame(
        {
            "day": [to_days(d) for d, k in zip(dates, keep, strict=True) if k],
            "tenor_years": tenor[keep].to_numpy(),
            "yld": yld[keep].to_numpy(),
        }
    )
    grouped = out.groupby(["day", "tenor_years"])["yld"].mean().reset_index()
    return grouped.sort_values(["day", "tenor_years"], kind="stable").reset_index(drop=True)


def _load_ratings(
    raw: pd.DataFrame | None,
    cfg: LanternConfig,
    bonds: pd.DataFrame,
    scale: RatingScale,
    q: Quarantine,
) -> pd.DataFrame:
    columns = ["day", "issuer_id", "old_rating", "new_rating", "agency"]
    if raw is None or raw.empty:
        return pd.DataFrame(
            {c: pd.Series(dtype=object if c != "day" else np.int64) for c in columns}
        )
    frame, _ = normalise_columns(raw, cfg.ingest.column_aliases)
    frame = frame.reset_index(drop=True)
    if "issuer_id" not in frame and "isin" in frame:
        frame["issuer_id"] = bonds["issuer_id"].reindex(frame["isin"]).to_numpy()
    rows = []
    for idx, row in enumerate(frame.to_dict("records")):
        new = scale.normalise(row.get("new_rating"))
        old = scale.normalise(row.get("old_rating"))
        date = _parse_dates(pd.Series([row.get("date")]))[0]
        if new is None or date is None or not isinstance(row.get("issuer_id"), str):
            q.add("ratings", idx, str(row.get("issuer_id")), "invalid rating action")
            continue
        rows.append(
            {
                "day": to_days(date),
                "issuer_id": row["issuer_id"],
                "old_rating": old or "",
                "new_rating": new,
                "agency": str(row.get("agency") or cfg.ingest.default_agency),
            }
        )
    out = pd.DataFrame(rows, columns=columns)
    out["day"] = out["day"].astype(np.int64)
    return out.sort_values(["day", "issuer_id"], kind="stable").reset_index(drop=True)


def _seed_ratings(
    bonds: pd.DataFrame, ratings: pd.DataFrame, scale: RatingScale, notes: _Inferences
) -> pd.DataFrame:
    """Starting rating of each bond: the ``old_rating`` of its issuer's earliest action.

    A bond master may carry the current rating (future information for earlier dates) or
    the rating at issue; replaying every action on top of either double-counts or looks
    ahead. The rating in force before an issuer's first action is unambiguous, so it seeds
    that issuer's bonds; issuers without actions keep the master rating, which is then
    correct on every date."""
    first = ratings[ratings["old_rating"] != ""].drop_duplicates("issuer_id", keep="first")
    start = dict(zip(first["issuer_id"], first["old_rating"], strict=True))
    if not start:
        return bonds
    seeded = bonds["issuer_id"].map(start)
    changed = seeded.notna() & (seeded != bonds["rating"])
    if not changed.any():
        return bonds
    notes.note(
        f"{int(changed.sum())} bonds re-seeded to the rating before their issuer's first "
        "rating action (the bond master disagreed)"
    )
    out = bonds.copy()
    out.loc[changed, "rating"] = seeded[changed]
    out.loc[changed, "rating_ordinal"] = [scale.ordinal(r) for r in seeded[changed]]
    return out


def load_market(
    data_dir: str | Path, cfg: LanternConfig, calendar: BusinessCalendar | None = None
) -> IngestResult:
    """Load ``bonds``, ``trades``, ``curve`` and optional ``ratings`` tables from a directory.

    Each table may be CSV, Parquet or JSON lines. Raises :class:`DataError` if a required
    table is missing or nothing valid remains; individual bad rows are quarantined.
    """
    directory = Path(data_dir)
    if not directory.is_dir():
        raise DataError(f"data directory not found: {directory}")
    cal = calendar or load_calendar(cfg.conventions.calendar_file, cfg.conventions.weekend_days)
    scale = RatingScale.from_config(cfg.ratings)
    q = Quarantine()
    notes = _Inferences()
    sources: dict[str, str] = {}
    raw: dict[str, pd.DataFrame | None] = {}
    for name in TABLES:
        path = find_table(directory, name)
        if path is None:
            if name != "ratings":
                raise DataError(f"no {name} table (csv/parquet/jsonl) in {directory}")
            raw[name] = None
            continue
        sources[name] = path.name
        raw[name] = read_table(path)
    bonds_raw, trades_raw, curve_raw = raw["bonds"], raw["trades"], raw["curve"]
    assert bonds_raw is not None and trades_raw is not None and curve_raw is not None
    bonds, cashflows = _load_bonds(bonds_raw, cfg, cal, scale, q, notes)
    universe = Universe.build(bonds, cfg, cal, cashflows)
    try:
        trades = _load_trades(trades_raw, cfg, universe, q, notes)
    except ConventionError as exc:
        raise DataError(f"trade derivation failed: {exc}") from exc
    curve = _load_curve(curve_raw, cfg, q, notes)
    ratings = _load_ratings(raw["ratings"], cfg, bonds, scale, q)
    bonds = _seed_ratings(bonds, ratings, scale, notes)
    market = MarketData(bonds=bonds, trades=trades, curve=curve, ratings=ratings)
    return IngestResult(market, universe, q.frame(), notes.items, cal, sources)
