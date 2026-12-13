"""Bond and portfolio risk off the BoE spot curve.

For every bond we compute both the textbook (yield-based) measures from the
CFA Level I fixed income readings and the curve-based measures a risk desk uses:

  Yield-based : yield to maturity, Macaulay and modified duration, convexity
  Curve-based : effective duration and convexity, DV01, key rate durations

Then the portfolio is revalued in full under stress scenarios (including a
replay of the September 2022 mini-budget sell-off and the model's own 12-month
forecast) and a historical VaR is estimated from real daily curve moves.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from . import config

BP = 0.0001


# --------------------------------------------------------------------------- #
# Curve helpers. A curve is a pd.Series: index = tenor in years, values = % rate
# --------------------------------------------------------------------------- #
def zero_rate(curve: pd.Series, t: np.ndarray) -> np.ndarray:
    """Linear interpolation in tenor, flat beyond the ends."""
    return np.interp(t, curve.index.values.astype(float), curve.values.astype(float)) / 100


def discount(r: np.ndarray, t: np.ndarray) -> np.ndarray:
    if config.COMPOUNDING == "continuous":
        return np.exp(-r * t)
    if config.COMPOUNDING == "semiannual":
        return (1 + r / 2) ** (-2 * t)
    return (1 + r) ** (-t)


def shift_curve(curve: pd.Series, shock_bp) -> pd.Series:
    """Add a shock (scalar bp, or a Series of bp by tenor) to the curve."""
    if np.isscalar(shock_bp):
        return curve + shock_bp / 100
    s = np.interp(curve.index.values.astype(float),
                  np.asarray(shock_bp.index, dtype=float), np.asarray(shock_bp.values, dtype=float))
    return curve + s / 100


def key_rate_bump(curve: pd.Series, key: float, keys=config.KEY_RATE_TENORS, bp: float = 1) -> pd.Series:
    """Triangular bump centred on one key tenor, so all key rate durations sum
    to (approximately) the effective duration."""
    keys = sorted(keys)
    i = keys.index(key)
    tau = curve.index.values.astype(float)
    w = np.zeros_like(tau)
    left = keys[i - 1] if i > 0 else None
    right = keys[i + 1] if i < len(keys) - 1 else None
    for j, x in enumerate(tau):
        if x == key:
            w[j] = 1
        elif x < key:
            w[j] = 1.0 if left is None else max(0.0, (x - left) / (key - left))
        else:
            w[j] = 1.0 if right is None else max(0.0, (right - x) / (right - key))
    return curve + w * bp / 100


# --------------------------------------------------------------------------- #
# Bonds
# --------------------------------------------------------------------------- #
@dataclass
class Bond:
    name: str
    coupon_pct: float
    maturity: pd.Timestamp
    notional: float = 1_000_000.0
    freq: int = 2  # gilts pay semi-annually

    def schedule(self, val_date: pd.Timestamp):
        """Future coupon dates, cash flows per 100 nominal, times in years, and accrued."""
        months = 12 // self.freq
        dates = [pd.Timestamp(self.maturity)]
        while dates[-1] > val_date:
            dates.append(dates[-1] - pd.DateOffset(months=months))
        last_coupon = dates[-1]
        future = sorted(d for d in dates if d > val_date)
        cpn = self.coupon_pct / self.freq
        cfs = np.full(len(future), cpn)
        cfs[-1] += 100
        t = np.array([(d - val_date).days / 365.25 for d in future])
        period = (future[0] - last_coupon).days
        accrued = cpn * (val_date - last_coupon).days / period
        return t, cfs, accrued


def dirty_price(bond: Bond, curve: pd.Series, val_date) -> float:
    t, cf, _ = bond.schedule(val_date)
    return float(np.sum(cf * discount(zero_rate(curve, t), t)))


def yield_measures(bond: Bond, dirty: float, val_date) -> dict:
    """Textbook measures using the bond's own yield (semi-annual bond basis)."""
    t, cf, _ = bond.schedule(val_date)
    f = bond.freq
    pv = lambda y: np.sum(cf / (1 + y / f) ** (f * t))
    ytm = brentq(lambda y: pv(y) - dirty, -0.05, 0.5)
    df = (1 + ytm / f) ** (-f * t)
    w = cf * df / dirty
    macaulay = float(np.sum(w * t))
    modified = macaulay / (1 + ytm / f)
    n = f * t
    convexity = float(np.sum(cf * n * (n + 1) * (1 + ytm / f) ** (-n - 2)) / (dirty * f ** 2))
    return {"ytm_pct": ytm * 100, "macaulay_dur": macaulay,
            "modified_dur": modified, "convexity": convexity}


def bond_risk(bond: Bond, curve: pd.Series, val_date) -> dict:
    t, _, accrued = bond.schedule(val_date)
    p0 = dirty_price(bond, curve, val_date)
    up = dirty_price(bond, shift_curve(curve, 1), val_date)
    dn = dirty_price(bond, shift_curve(curve, -1), val_date)
    eff_dur = (dn - up) / (2 * p0 * BP)
    eff_conv = (dn + up - 2 * p0) / (p0 * BP ** 2)
    krd = {}
    for k in config.KEY_RATE_TENORS:
        pk = dirty_price(bond, key_rate_bump(curve, k), val_date)
        krd[f"krd_{k}y"] = (p0 - pk) / (p0 * BP)
    mv = p0 / 100 * bond.notional
    return {
        "bond": bond.name, "coupon_pct": bond.coupon_pct,
        "maturity": pd.Timestamp(bond.maturity).date(), "years_left": float(t[-1]),
        "notional_gbp": bond.notional, "clean_price": p0 - accrued, "dirty_price": p0,
        "market_value_gbp": mv,
        **yield_measures(bond, p0, val_date),
        "effective_dur": eff_dur, "effective_conv": eff_conv,
        "dv01_gbp": (dn - up) / 2 / 100 * bond.notional,
        **krd,
    }


# --------------------------------------------------------------------------- #
# Portfolio
# --------------------------------------------------------------------------- #
def load_portfolio(path) -> list[Bond]:
    df = pd.read_csv(path, parse_dates=["maturity"])
    return [Bond(r.name, float(r.coupon_pct), r.maturity, float(r.notional_gbp))
            for r in df.itertuples(index=False)]


def portfolio_risk(bonds, curve: pd.Series, val_date) -> pd.DataFrame:
    rows = pd.DataFrame([bond_risk(b, curve, val_date) for b in bonds
                         if pd.Timestamp(b.maturity) > val_date])
    w = rows["market_value_gbp"] / rows["market_value_gbp"].sum()
    total = {"bond": "PORTFOLIO", "notional_gbp": rows["notional_gbp"].sum(),
             "market_value_gbp": rows["market_value_gbp"].sum(),
             "dv01_gbp": rows["dv01_gbp"].sum()}
    for c in ["ytm_pct", "macaulay_dur", "modified_dur", "convexity",
              "effective_dur", "effective_conv"] + [f"krd_{k}y" for k in config.KEY_RATE_TENORS]:
        total[c] = float((w * rows[c]).sum())
    return pd.concat([rows, pd.DataFrame([total])], ignore_index=True)


def portfolio_value(bonds, curve: pd.Series, val_date) -> float:
    return sum(dirty_price(b, curve, val_date) / 100 * b.notional
               for b in bonds if pd.Timestamp(b.maturity) > val_date)


# --------------------------------------------------------------------------- #
# Scenarios
# --------------------------------------------------------------------------- #
def standard_scenarios() -> dict[str, pd.Series | float]:
    pts = lambda short, long: pd.Series([short, long], index=[2.0, 30.0])
    return {
        "Parallel +100bp": 100.0,
        "Parallel -100bp": -100.0,
        "Bear steepener (2y +25, 30y +100)": pts(25, 100),
        "Bear flattener (2y +100, 30y +25)": pts(100, 25),
        "Bull steepener (2y -100, 30y -25)": pts(-100, -25),
        "Bull flattener (2y -25, 30y -100)": pts(-25, -100),
    }


def historical_shock(curve_panel: pd.DataFrame, start: str, end: str) -> pd.Series:
    """Actual change in the curve between two dates, in bp."""
    a = curve_panel.loc[:start].iloc[-1]
    b = curve_panel.loc[:end].iloc[-1]
    return (b - a) * 100


def run_scenarios(bonds, curve: pd.Series, val_date, scenarios: dict,
                  risk_table: pd.DataFrame) -> pd.DataFrame:
    """Full revaluation P&L, compared with the key-rate-duration + convexity estimate."""
    base = portfolio_value(bonds, curve, val_date)
    port = risk_table.set_index("bond").loc["PORTFOLIO"]
    keys = config.KEY_RATE_TENORS
    rows = []
    for name, shock in scenarios.items():
        shocked = shift_curve(curve, shock)
        pnl = portfolio_value(bonds, shocked, val_date) - base
        dy = (shocked - curve).reindex([float(k) for k in keys]).values / 100  # decimal
        krd = np.array([port[f"krd_{k}y"] for k in keys])
        dy_avg = float(np.sum(krd * dy) / np.sum(krd))
        approx = base * (-np.sum(krd * dy) + 0.5 * port["effective_conv"] * dy_avg ** 2)
        rows.append({"scenario": name, "pnl_gbp": pnl, "pnl_pct": pnl / base * 100,
                     "approx_pnl_gbp": approx, "approx_error_gbp": approx - pnl,
                     "shock_2y_bp": (shocked - curve).get(2.0, np.nan) * 100,
                     "shock_10y_bp": (shocked - curve).get(10.0, np.nan) * 100,
                     "shock_30y_bp": (shocked - curve).get(30.0, np.nan) * 100})
    return pd.DataFrame(rows)


def historical_var(bonds, curve_panel: pd.DataFrame, val_date,
                   conf: float = config.VAR_CONFIDENCE,
                   years: int = config.VAR_LOOKBACK_YEARS) -> dict:
    """1-day historical VaR and expected shortfall: apply every real daily curve
    move from the lookback window to today's curve and fully reprice."""
    today = curve_panel.loc[:val_date].iloc[-1]
    window = curve_panel.loc[pd.Timestamp(val_date) - pd.DateOffset(years=years):val_date]
    moves = window.diff().dropna()
    base = portfolio_value(bonds, today, val_date)
    pnl = np.array([portfolio_value(bonds, today + mv, val_date) - base for _, mv in moves.iterrows()])
    q = np.quantile(pnl, 1 - conf)
    return {"var_gbp": -q, "es_gbp": -pnl[pnl <= q].mean(), "pnl": pd.Series(pnl, index=moves.index),
            "base_value_gbp": base, "n_days": len(pnl), "confidence": conf}
