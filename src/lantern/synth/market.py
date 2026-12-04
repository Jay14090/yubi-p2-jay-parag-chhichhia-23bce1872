"""Synthetic market simulator.

True spread of bond ``i`` (issuer ``j``, sector ``s``) on day ``t``:

    s_i(t) = base(notch_j(t), T_i(t)) + M_r(t) (0.7 + 0.3 T_i / 5) + G_s(t) + E_s(t)
             + U_j(t) + B_i + L_i

* ``base`` is smooth and concave in remaining maturity ``T`` (the model uses tenor buckets);
* ``M_r`` are correlated AR(1) rating-bucket factors whose volatility switches with a hidden
  calm/stress regime;
* ``G_s`` are AR(1) sector factors and ``E_s`` a sector stress episode (ramp then decay);
* ``U_j`` are AR(1) issuer factors with Student-t jumps and rating-migration jumps;
* ``B_i`` is a structural premium (seniority, security, size, coupon type, idiosyncratic);
* ``L_i`` is a nonlinear liquidity premium in latent trading activity, unobservable to the
  model.

The risk-free curve follows an AR(1) in Nelson-Siegel-Svensson betas with policy jumps.
Trades arrive as Poisson counts with heavy-tailed activity across bonds; observed spreads add
size-dependent noise ``N(0, a + c / q^beta)`` (``q`` in crore) and occasional bad prints.
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from lantern.calendar.business import BusinessCalendar, load_calendar
from lantern.core.config import LanternConfig, SynthConfig
from lantern.core.dates import add_months, from_days, parse_date, to_days
from lantern.core.ratings import RatingScale
from lantern.curve import nss
from lantern.pricing import engine
from lantern.pricing.cashflows import BondTerms, build_cashflows

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
CRORE = 1e7
TRADING_DAYS = 252.0
_ALNUM = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


@dataclass
class SynthOutput:
    bonds: pd.DataFrame
    trades: pd.DataFrame
    curve: pd.DataFrame
    ratings: pd.DataFrame
    truth_trades: pd.DataFrame
    truth_daily: pd.DataFrame
    truth_curve: pd.DataFrame
    manifest: dict[str, Any] = field(default_factory=dict)


def isin_check_digit(body: str) -> int:
    """ISO 6166 check digit: letters to numbers, then Luhn on the digit string."""
    digits = "".join(str(_ALNUM.index(c)) for c in body)
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 0:
            d *= 2
            d = d // 10 + d % 10
        total += d
    return (10 - total % 10) % 10


def _code(n: int, width: int) -> str:
    out = ""
    for _ in range(width):
        n, r = divmod(n, 36)
        out = _ALNUM[r] + out
    return out


def _choice(rng: np.random.Generator, weights: dict[Any, float], size: int) -> NDArray[Any]:
    keys = list(weights)
    p = np.array([weights[k] for k in keys], dtype=float)
    return np.array(keys, dtype=object)[rng.choice(len(keys), size=size, p=p / p.sum())]


def _business_days(cal: BusinessCalendar, start: int, n: int) -> IntArray:
    days: list[int] = []
    d = cal.adjust(start, "following")
    while len(days) < n:
        days.append(d)
        d = cal.advance(d, 1)
    return np.array(days, dtype=np.int64)


class _Simulator:
    def __init__(self, cfg: LanternConfig, sc: SynthConfig, seed: int) -> None:
        self.cfg = cfg
        self.sc = sc
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.scale = RatingScale.from_config(cfg.ratings)
        self.cal = load_calendar(cfg.conventions.calendar_file, cfg.conventions.weekend_days)
        self.days = _business_days(self.cal, to_days(parse_date(sc.start_date)), sc.n_days)
        self.buckets = list(cfg.ratings.buckets)
        self.bucket_members = [list(m) for m in cfg.ratings.buckets.values()]

    # ----- universe -------------------------------------------------------------------
    def issuers(self) -> None:
        sc, rng, n = self.sc, self.rng, self.sc.n_issuers
        self.n_sectors = len(sc.sectors)
        self.issuer_sector = rng.integers(0, self.n_sectors, n)
        bucket = _choice(rng, sc.bucket_weights, n)
        notch = np.empty(n, dtype=np.int64)
        for k, b in enumerate(bucket):
            members = [r for r in self.cfg.ratings.buckets[str(b)] if r not in ("C", "D")]
            notch[k] = self.scale.ordinal(str(rng.choice(members)))
        self.issuer_notch0 = notch
        self.issuer_code = [_code(17 * k + 1000, 4) for k in range(n)]
        self.issuer_id = [f"ISS{k:04d}" for k in range(n)]

    def bonds(self) -> None:
        sc, rng, cfg = self.sc, self.rng, self.cfg
        n_i, n_b = sc.n_issuers, max(sc.n_bonds, sc.n_issuers)
        weights = rng.pareto(sc.bonds_per_issuer_pareto, n_i) + 1.0
        counts = 1 + rng.multinomial(n_b - n_i, weights / weights.sum())
        self.bond_issuer = np.repeat(np.arange(n_i), counts)
        n = len(self.bond_issuer)
        lo, hi = sc.tenor_years
        tenors = np.arange(lo, hi + 1)
        tenor = rng.choice(tenors, size=n, p=(w := 1 / np.sqrt(tenors)) / w.sum())
        start, horizon = int(self.days[0]), int(self.days[-1] - self.days[0])
        pre = rng.random(n) < 0.8
        back = (rng.random(n) * (tenor * 365 - 45)).astype(np.int64)
        fwd = (rng.random(n) * 0.75 * horizon).astype(np.int64)
        issue_day = np.where(pre, start - back, start + fwd)
        is_zero = rng.random(n) < sc.zero_share
        freq = np.where(
            is_zero, 0, _choice(rng, {int(k): v for k, v in sc.frequency_weights.items()}, n)
        )
        freq = freq.astype(np.int64)
        amort = (~is_zero) & (tenor >= 3) & (rng.random(n) < sc.amortizing_share)
        day_count = _choice(rng, dict(sc.day_count_weights), n)
        bdc = _choice(rng, dict(sc.bdc_weights), n)
        sub = rng.random(n) < sc.subordinated_share
        secured = (~sub) & (rng.random(n) < sc.secured_share)
        mu, sd = sc.issue_size_cr_lognormal
        size = np.round(np.exp(rng.normal(mu, sd, n)), 1).clip(5.0, None)

        rows, cfs, keep = [], [], []
        mean_betas = np.array(sc.curve.mean_betas)
        seen: set[str] = set()
        for i in range(n):
            issue = from_days(int(issue_day[i]))
            maturity = add_months(issue, 12 * int(tenor[i]))
            if to_days(maturity) <= start + 30:
                continue
            j = int(self.bond_issuer[i])
            serial = _code(i, 2)
            body = f"INE{self.issuer_code[j]}07{serial}"
            isin = body + str(isin_check_digit(body))
            if isin in seen:
                continue
            seen.add(isin)
            schedule: tuple[tuple[dt.date, float], ...] = ()
            if amort[i]:
                months = 12 // int(freq[i])
                k = int(rng.integers(2, min(4, int(tenor[i]) * int(freq[i])) + 1))
                dates = [add_months(maturity, -months * m) for m in range(k)][::-1]
                fracs = [round(1.0 / k, 6)] * k
                fracs[-1] = round(1.0 - sum(fracs[:-1]), 6)
                schedule = tuple(zip(dates, fracs, strict=True))
            notch = int(self.issuer_notch0[j])
            spread0 = self.base_spread(np.array([notch]), np.array([float(tenor[i])]))[0]
            par = nss.par_yields(
                mean_betas, sc.curve.taus, np.array([float(tenor[i])]), max(1, int(freq[i]))
            )[0]
            coupon = 0.0 if is_zero[i] else round((par + spread0 / 1e4) * 2000) / 2000
            terms = BondTerms(
                isin,
                coupon,
                int(freq[i]),
                str(day_count[i]),
                str(bdc[i]),
                issue,
                maturity,
                amortization=schedule,
                zero_compounding=cfg.conventions.zero_coupon_compounding,
            )
            cfs.append(
                build_cashflows(
                    terms, self.cal, cfg.conventions.maturity_bdc, cfg.conventions.end_of_month
                )
            )
            keep.append(i)
            rows.append(
                {
                    "isin": isin,
                    "issuer_id": self.issuer_id[j],
                    "issuer_name": f"Synthetic {sc.sectors[self.issuer_sector[j]]} Issuer {j:03d}",
                    "sector": sc.sectors[self.issuer_sector[j]],
                    "rating": self.scale.scale[notch],
                    "coupon_rate": round(coupon * 100, 4),
                    "coupon_type": "zero" if is_zero[i] else "fixed",
                    "frequency": int(freq[i]),
                    "day_count": str(day_count[i]),
                    "bdc": str(bdc[i]),
                    "issue_date": issue.isoformat(),
                    "maturity_date": maturity.isoformat(),
                    "face_value": 100000.0,
                    "seniority": "subordinated" if sub[i] else "senior",
                    "secured": bool(secured[i]),
                    "issue_size_cr": float(size[i]),
                    "amortization_schedule": json.dumps([[d.isoformat(), f] for d, f in schedule])
                    if schedule
                    else "",
                    "currency": "INR",
                }
            )
        keep_idx = np.array(keep)
        self.bond_rows = pd.DataFrame(rows)
        self.table = engine.CashflowTable.from_cashflows(cfs)
        self.bond_issuer = self.bond_issuer[keep_idx]
        self.bond_issue_day = np.array([to_days(parse_date(r["issue_date"])) for r in rows])
        self.bond_maturity = self.table.maturity()
        self.bond_size = size[keep_idx]
        sp = sc.spreads
        n = len(keep_idx)
        self.activity = (
            np.exp(rng.normal(0.0, sc.trading.activity_lognormal_sd, n))
            * (self.bond_size / np.median(self.bond_size)) ** sc.trading.size_elasticity
        )
        self.bond_premium = (
            sp.subordinated_bps * sub[keep_idx]
            + sp.unsecured_bps * (~secured[keep_idx])
            + sp.size_coef_bps * (sp.size_ref_cr / self.bond_size) ** 0.35
            + sp.zero_coupon_bps * is_zero[keep_idx]
            + sp.amortizing_bps * amort[keep_idx]
            + rng.normal(0.0, sp.bond_idio_sd_bps, n)
            + sp.liquidity_bps * np.exp(-3.0 * self.activity / self.activity.max())
        )

    def base_spread(self, notch: IntArray, tenor: FloatArray) -> FloatArray:
        sp = self.sc.spreads
        out = np.empty(len(notch))
        for b, name in enumerate(self.buckets):
            mask = np.isin(notch, [self.scale.ordinal(r) for r in self.bucket_members[b]])
            if not mask.any():
                continue
            first = self.scale.ordinal(self.bucket_members[b][0])
            level = sp.bucket_base_bps[name] + sp.notch_step_bps * (notch[mask] - first)
            c = sp.tenor_curvature[name]
            shape = (1 + c * np.log1p(tenor[mask])) / (1 + c * np.log1p(5.0))
            out[mask] = level * shape
        return out

    # ----- dynamics -------------------------------------------------------------------
    def paths(self) -> None:
        sc, rng = self.sc, self.rng
        n_days, n_i, n_s, n_r = len(self.days), sc.n_issuers, self.n_sectors, len(self.buckets)
        cv, sp, rg, rt = sc.curve, sc.spreads, sc.regimes, sc.ratings

        stress = np.zeros(n_days, dtype=bool)
        for t in range(1, n_days):
            draw = rng.random()
            stress[t] = (
                (draw < rg.stress_entry_prob)
                if not stress[t - 1]
                else (draw >= rg.stress_exit_prob)
            )
        mult = np.where(stress, rg.stress_vol_multiplier, 1.0)
        self.stress = stress

        mean = np.array(cv.mean_betas)
        vol = np.array(cv.daily_vol_bps) / 1e4
        betas = np.empty((n_days, 4))
        x = mean.copy()
        for t in range(n_days):
            if t:
                x = mean + cv.ar_phi * (x - mean) + vol * mult[t] * rng.standard_normal(4)
                if rng.random() < cv.policy_jump_prob:
                    jump = cv.policy_jump_bps / 1e4 * rng.choice([-1.0, 1.0])
                    x[1] += jump
                    x[0] += 0.3 * jump
            betas[t] = x
        self.betas = betas

        mvol = np.array([sp.market_vol_bps[b] for b in self.buckets])
        rho = sp.market_common_corr
        market = np.zeros((n_days, n_r))
        sector = np.zeros((n_days, n_s))
        for t in range(1, n_days):
            z: FloatArray = np.sqrt(rho) * rng.standard_normal() + np.sqrt(
                1 - rho
            ) * rng.standard_normal(n_r)
            market[t] = sp.market_phi * market[t - 1] + mvol * mult[t] * z
            sector[t] = sp.sector_phi * sector[t - 1] + sp.sector_vol_bps * mult[t] * (
                rng.standard_normal(n_s)
            )
        episode = np.zeros(n_days)
        t0 = int(rg.sector_episode_day * n_days)
        for t in range(t0, n_days):
            if t < t0 + rg.sector_episode_ramp_days:
                episode[t] = rg.sector_episode_bps * (t - t0 + 1) / rg.sector_episode_ramp_days
            else:
                episode[t] = episode[t - 1] * rg.sector_episode_decay
        self.market, self.sector, self.episode = market, sector, episode
        self.episode_sector = (
            sc.sectors.index(rg.sector_episode_sector)
            if (rg.sector_episode_sector in sc.sectors)
            else -1
        )

        notch = np.empty((n_days, n_i), dtype=np.int64)
        issuer = np.zeros((n_days, n_i))
        cur_notch = self.issuer_notch0.copy()
        u = np.zeros(n_i)
        defaulted = np.full(n_i, -1, dtype=np.int64)
        c_notch, d_notch = self.scale.ordinal("C"), self.scale.ordinal("D")
        bucket_name = {
            self.scale.ordinal(r): b
            for b, members in zip(self.buckets, self.bucket_members, strict=True)
            for r in members
        }
        p_down = {
            b: 1 - (1 - rt.downgrade_prob_annual[b]) ** (1 / TRADING_DAYS) for b in self.buckets
        }
        p_up = {b: 1 - (1 - rt.upgrade_prob_annual[b]) ** (1 / TRADING_DAYS) for b in self.buckets}
        p_def = 1 - (1 - rt.default_prob_annual_hy) ** (1 / TRADING_DAYS)
        actions: list[dict[str, Any]] = []
        for t in range(n_days):
            if t:
                jumps = (rng.random(n_i) < sp.issuer_jump_prob) * (
                    rng.standard_t(sp.issuer_jump_t_dof, n_i) * sp.issuer_jump_scale_bps
                )
                u = (
                    sp.issuer_phi * u
                    + sp.issuer_vol_bps * mult[t] * rng.standard_normal(n_i)
                    + jumps
                )
                draws = rng.random(n_i)
                for j in range(n_i):
                    if defaulted[j] >= 0:
                        continue
                    b = bucket_name[int(cur_notch[j])]
                    old = int(cur_notch[j])
                    if b == "HY" and draws[j] < p_def:
                        cur_notch[j] = d_notch
                        defaulted[j] = t
                    elif draws[j] < p_def + p_down[b]:
                        step = 2 if rng.random() < rt.multi_notch_prob else 1
                        cur_notch[j] = min(old + step, c_notch)
                    elif draws[j] > 1 - p_up[b]:
                        step = 2 if rng.random() < rt.multi_notch_prob else 1
                        cur_notch[j] = max(old - step, 0)
                    if cur_notch[j] != old:
                        u[j] += rt.jump_bps_per_notch * (min(cur_notch[j], c_notch) - old)
                        actions.append(
                            {
                                "date": from_days(int(self.days[t])).isoformat(),
                                "issuer_id": self.issuer_id[j],
                                "old_rating": self.scale.scale[old],
                                "new_rating": self.scale.scale[int(cur_notch[j])],
                                "agency": str(rng.choice(rt.agencies)),
                            }
                        )
            notch[t] = cur_notch
            issuer[t] = u
        self.notch, self.issuer_factor, self.defaulted = notch, issuer, defaulted
        self.actions = pd.DataFrame(
            actions, columns=["date", "issuer_id", "old_rating", "new_rating", "agency"]
        )

    def true_spread(self, bond: IntArray, t_idx: IntArray) -> FloatArray:
        """True spread in bps for (bond, day index) pairs (non-defaulted issuers)."""
        j = self.bond_issuer[bond]
        notch = self.notch[t_idx, j]
        tenor = np.maximum((self.bond_maturity[bond] - self.days[t_idx]) / 365.25, 0.0)
        base = self.base_spread(np.minimum(notch, self.scale.ordinal("C")), tenor)
        bucket = np.array(
            [self.scale.bucket(self.scale.scale[int(n)]) for n in range(len(self.scale.scale))]
        )[notch]
        s = self.issuer_sector[j]
        return np.asarray(
            base
            + self.market[t_idx, bucket] * (0.7 + 0.3 * tenor / 5.0)
            + self.sector[t_idx, s]
            + self.episode[t_idx] * (s == self.episode_sector)
            + self.issuer_factor[t_idx, j]
            + self.bond_premium[bond]
        )

    def intensities(self, t: int) -> FloatArray:
        tr, rg = self.sc.trading, self.sc.regimes
        day = int(self.days[t])
        alive = (self.bond_issue_day <= day) & (self.bond_maturity > self.cal.advance(day, 2))
        age = day - self.bond_issue_day
        boost = np.where((age >= 0) & (age < tr.on_the_run_days), tr.on_the_run_boost, 1.0)
        j = self.bond_issuer
        bucket = np.array(
            [self.buckets[self.scale.bucket(self.scale.scale[int(n)])] for n in self.notch[t, j]],
            dtype=object,
        )
        rating = np.array([tr.rating_activity[str(b)] for b in bucket])
        regime = rg.stress_liquidity_multiplier if self.stress[t] else 1.0
        episode = np.where(
            (self.issuer_sector[j] == self.episode_sector) & (self.episode[t] > 0),
            rg.sector_episode_liquidity,
            1.0,
        )
        defaulted = (self.defaulted[j] >= 0) & (self.defaulted[j] <= t)
        lam = self.activity * boost * rating * regime * episode * np.where(defaulted, 0.3, 1.0)
        return np.asarray(lam * alive)

    # ----- observations ---------------------------------------------------------------
    def trades(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        tr, rng = self.sc.trading, self.rng
        n_days = len(self.days)
        raw = [self.intensities(t) for t in range(n_days)]
        total = float(sum(r.sum() for r in raw))
        scale = tr.trades_per_day * n_days / total if total > 0 else 0.0
        bonds, tidx = [], []
        for t in range(n_days):
            counts = rng.poisson(raw[t] * scale)
            idx = np.repeat(np.arange(len(counts)), counts)
            bonds.append(idx)
            tidx.append(np.full(len(idx), t))
        bond = np.concatenate(bonds).astype(np.int64)
        t_idx = np.concatenate(tidx).astype(np.int64)
        n = len(bond)
        day = self.days[t_idx]
        settle = self.cal.advance_vec(day, self.cfg.conventions.settlement_days)
        alive = settle < self.bond_maturity[bond]
        bond, t_idx, day, settle = bond[alive], t_idx[alive], day[alive], settle[alive]
        n = len(bond)

        inst = rng.random(n) < tr.institutional_share
        size_cr = np.where(
            inst,
            np.exp(rng.normal(*tr.institutional_cr_lognormal, n)),
            np.exp(rng.normal(*tr.retail_cr_lognormal, n)),
        )
        size_cr = np.round(np.clip(size_cr, 0.01, 500.0), 2)
        noise_sd = np.sqrt(tr.noise_a_bps2 + tr.noise_c_bps2 / size_cr**tr.noise_beta)
        noise = rng.normal(0.0, 1.0, n) * noise_sd
        outlier = rng.random(n) < tr.outlier_prob
        noise = noise + outlier * rng.choice([-1.0, 1.0], n) * rng.uniform(*tr.outlier_bps, n)

        z_true = self.true_spread(bond, t_idx)
        batch = engine.prepare(self.table, bond, settle)
        load = nss.loadings(batch.curve_times, *self.sc.curve.taus)
        rates = np.einsum("fk,fk->f", load, self.betas[t_idx][batch.flow_req])
        dirty_true = engine.dirty_from_zspread(batch, rates, z_true / 1e4)
        j = self.bond_issuer[bond]
        dflt = (self.defaulted[j] >= 0) & (self.defaulted[j] <= t_idx)
        if dflt.any():
            rec = self.sc.ratings.recovery_price * (1 + 0.05 * rng.standard_normal(int(dflt.sum())))
            dirty_true[dflt] = rec + batch.accrued[dflt]
            solved = engine.zspread_from_dirty(batch, rates, dirty_true, 1e-10, 200, (-0.5, 50.0))
            z_true = np.where(dflt, solved.values * 1e4, z_true)
        z_obs = z_true + noise
        dirty_obs = engine.dirty_from_zspread(batch, rates, z_obs / 1e4)
        clean_obs = np.round(dirty_obs - batch.accrued, 4)
        dirty_obs = clean_obs + batch.accrued
        ytm = engine.yield_from_dirty(batch, dirty_obs, 1e-12, 200, (-0.5, 50.0))
        ytm_true = engine.yield_from_dirty(batch, dirty_true, 1e-12, 200, (-0.5, 50.0))
        ok = ytm.converged & ytm_true.converged & (clean_obs > 0)

        seconds = rng.integers(9 * 3600 + 15 * 60, 17 * 3600, n)
        order = np.lexsort((seconds, t_idx))
        order = order[ok[order]]
        isins = self.bond_rows["isin"].to_numpy()
        mode = rng.random(n)
        ts = [
            (
                dt.datetime.combine(from_days(int(day[k])), dt.time())
                + dt.timedelta(seconds=int(seconds[k]))
            ).isoformat()
            + "+05:30"
            for k in order
        ]
        trade_id = np.arange(1, len(order) + 1)
        price_col = np.where(
            mode[order] < 1 - tr.yield_only_share, np.char.mod("%.4f", clean_obs[order]), ""
        )
        yield_col = np.where(
            mode[order] >= tr.price_only_share,
            np.char.mod("%.4f", np.round(ytm.values[order] * 100, 4)),
            "",
        )
        trades = pd.DataFrame(
            {
                "trade_id": trade_id,
                "isin": isins[bond[order]],
                "ts": ts,
                "price": price_col,
                "yield": yield_col,
                "notional": np.round(size_cr[order] * CRORE, 0),
                "venue": rng.choice(["RFQ-NSE", "RFQ-BSE", "OTC-reported"], len(order)),
            }
        )
        truth = pd.DataFrame(
            {
                "trade_id": trade_id,
                "true_clean": dirty_true[order] - batch.accrued[order],
                "true_dirty": dirty_true[order],
                "true_z_bps": z_true[order],
                "true_ytm": ytm_true.values[order],
                "noise_bps": noise[order],
                "is_outlier": outlier[order],
                "defaulted": dflt[order],
            }
        )
        return trades, truth

    def curve_quotes(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        cv, rng = self.sc.curve, self.rng
        tenors = np.array(cv.quote_tenors, dtype=float)
        rows: list[dict[str, Any]] = []
        for t, day in enumerate(self.days):
            par = nss.par_yields(self.betas[t], cv.taus, tenors, cv.quote_frequency)
            par = par + rng.normal(0.0, cv.quote_noise_bps / 1e4, len(tenors))
            date = from_days(int(day)).isoformat()
            rows.extend(
                {"date": date, "tenor_years": float(k), "yield": round(float(v) * 100, 4)}
                for k, v in zip(tenors, par, strict=True)
            )
        curve = pd.DataFrame(rows)
        truth = pd.DataFrame(self.betas, columns=["b0", "b1", "b2", "b3"])
        truth.insert(0, "date", [from_days(int(d)).isoformat() for d in self.days])
        truth["tau1"], truth["tau2"] = cv.taus
        truth["stress"] = self.stress
        return curve, truth

    def showcase(self) -> pd.DataFrame:
        n = min(self.sc.showcase_bonds, len(self.bond_rows))
        if n == 0:
            return pd.DataFrame(columns=["isin", "date", "true_z_bps"])
        order = np.argsort(-self.activity)
        picks = np.unique(
            np.concatenate(
                [
                    order[: n // 4],
                    order[len(order) // 2 : len(order) // 2 + n // 4],
                    order[-(n // 4) :],
                    np.flatnonzero(
                        np.isin(self.bond_issuer, np.flatnonzero(self.notch[-1] != self.notch[0]))
                    )[: n - 3 * (n // 4)],
                ]
            )
        )
        rows = []
        for b in picks:
            alive = np.flatnonzero(
                (self.days >= self.bond_issue_day[b]) & (self.days < self.bond_maturity[b] - 3)
            )
            if not len(alive):
                continue
            z = self.true_spread(np.full(len(alive), b), alive)
            rows.append(
                pd.DataFrame(
                    {
                        "isin": self.bond_rows["isin"].iloc[b],
                        "date": [from_days(int(d)).isoformat() for d in self.days[alive]],
                        "true_z_bps": z,
                    }
                )
            )
        return (
            pd.concat(rows, ignore_index=True)
            if rows
            else pd.DataFrame(columns=["isin", "date", "true_z_bps"])
        )


def generate(
    cfg: LanternConfig,
    n_bonds: int | None = None,
    n_issuers: int | None = None,
    n_days: int | None = None,
    seed: int | None = None,
) -> SynthOutput:
    """Simulate a market. Overrides replace the corresponding ``synth`` config values."""
    sc = cfg.synth.model_copy(
        update={
            k: v
            for k, v in (("n_bonds", n_bonds), ("n_issuers", n_issuers), ("n_days", n_days))
            if v is not None
        }
    )
    if n_bonds is not None and n_issuers is None:
        ratio = cfg.synth.n_bonds / cfg.synth.n_issuers
        sc = sc.model_copy(update={"n_issuers": max(1, round(n_bonds / ratio))})
    run_seed = cfg.run.seed if seed is None else seed
    sim = _Simulator(cfg, sc, run_seed)
    sim.issuers()
    sim.bonds()
    sim.paths()
    trades, truth_trades = sim.trades()
    curve, truth_curve = sim.curve_quotes()
    manifest = {
        "generator": "lantern.synth",
        "seed": run_seed,
        "n_bonds": len(sim.bond_rows),
        "n_issuers": sc.n_issuers,
        "n_sectors": len(sc.sectors),
        "n_days": sc.n_days,
        "first_date": from_days(int(sim.days[0])).isoformat(),
        "last_date": from_days(int(sim.days[-1])).isoformat(),
        "n_trades": len(trades),
        "n_rating_actions": len(sim.actions),
        "n_defaults": int((sim.defaulted >= 0).sum()),
        "stress_days": int(sim.stress.sum()),
        "label": "SYNTHETIC DATA - not real market data",
    }
    return SynthOutput(
        sim.bond_rows,
        trades,
        curve,
        sim.actions,
        truth_trades,
        sim.showcase(),
        truth_curve,
        manifest,
    )


def write_output(out: SynthOutput, data_dir: str | Path, truth_dir: str | Path) -> None:
    """Write public files to ``data_dir`` and hidden truth to ``truth_dir``."""
    data, truth = Path(data_dir), Path(truth_dir)
    data.mkdir(parents=True, exist_ok=True)
    truth.mkdir(parents=True, exist_ok=True)
    out.bonds.to_csv(data / "bonds.csv", index=False)
    out.trades.to_csv(data / "trades.csv", index=False)
    out.curve.to_csv(data / "curve.csv", index=False)
    out.ratings.to_csv(data / "ratings.csv", index=False)
    (data / "README.md").write_text(
        "# Synthetic sample data\n\nGenerated by `lantern synth` "
        f"(seed {out.manifest['seed']}). Not real market data: issuers, ISINs, prices and "
        "ratings are simulated.\n",
        encoding="utf-8",
    )
    out.truth_trades.to_parquet(truth / "trades_truth.parquet", index=False)
    out.truth_daily.to_parquet(truth / "showcase_truth.parquet", index=False)
    out.truth_curve.to_parquet(truth / "curve_truth.parquet", index=False)
    (truth / "manifest.json").write_text(
        json.dumps(out.manifest, indent=2), encoding="utf-8", newline="\n"
    )
