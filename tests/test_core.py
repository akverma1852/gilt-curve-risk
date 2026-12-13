"""Sanity checks against textbook results. Run: python -m pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config, nelson_siegel as ns, risk  # noqa: E402

VAL = pd.Timestamp("2026-06-07")
TENORS = [float(t) for t in config.RISK_TENORS]


def flat(rate_pct):
    return pd.Series(rate_pct, index=TENORS)


def test_par_bond_prices_at_par_on_flat_semiannual_curve(monkeypatch):
    monkeypatch.setattr(config, "COMPOUNDING", "semiannual")
    b = risk.Bond("par", 4.0, pd.Timestamp("2036-06-07"))
    p = risk.dirty_price(b, flat(4.0), VAL)
    assert abs(p - 100) < 0.05
    m = risk.yield_measures(b, p, VAL)
    assert abs(m["ytm_pct"] - 4.0) < 0.01
    # Effective duration from a curve bump should match modified duration
    r = risk.bond_risk(b, flat(4.0), VAL)
    assert abs(r["effective_dur"] - m["modified_dur"]) < 0.05


def test_zero_coupon_macaulay_equals_maturity():
    b = risk.Bond("zero", 0.0, pd.Timestamp("2036-06-07"))
    p = risk.dirty_price(b, flat(4.0), VAL)
    m = risk.yield_measures(b, p, VAL)
    assert abs(m["macaulay_dur"] - 10.0) < 0.01


def test_key_rate_durations_sum_to_effective_duration():
    b = risk.Bond("x", 4.5, pd.Timestamp("2045-12-07"))
    curve = pd.Series(np.linspace(3.8, 5.0, len(TENORS)), index=TENORS)
    r = risk.bond_risk(b, curve, VAL)
    krd_sum = sum(r[f"krd_{k}y"] for k in config.KEY_RATE_TENORS)
    assert abs(krd_sum - r["effective_dur"]) < 0.02


def test_nelson_siegel_recovers_known_factors():
    lam = 0.5
    true = pd.DataFrame([[4.5, -1.2, 0.8]], columns=ns.FACTORS)
    curve = ns.fitted_curve(true, TENORS, lam)
    est = ns.fit_factors(curve, lam)
    assert np.allclose(est.values, true.values, atol=1e-8)
