"""Nelson-Siegel curve fitting (Diebold and Li, 2006 formulation).

    y(tau) = b1 + b2 * [(1 - e^(-lam*tau)) / (lam*tau)]
                + b3 * [(1 - e^(-lam*tau)) / (lam*tau) - e^(-lam*tau)]

b1 is the LEVEL (long-run yield), b2 the SLOPE (short minus long, so negative
b2 means an upward-sloping curve), b3 the CURVATURE (hump in the belly).
lam sets where the curvature loading peaks.

With lam fixed, the loadings are the same every day, so all daily factor
estimates come from one least-squares solve. That is the Diebold-Li trick
that makes the model a simple 3-factor time series problem.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FACTORS = ["level", "slope", "curvature"]


def loadings(tenors, lam: float) -> np.ndarray:
    """Return the (n_tenors x 3) loading matrix."""
    tau = np.asarray(tenors, dtype=float)
    x = lam * tau
    slope = (1 - np.exp(-x)) / x
    curv = slope - np.exp(-x)
    return np.column_stack([np.ones_like(tau), slope, curv])


def fit_factors(curve: pd.DataFrame, lam: float) -> pd.DataFrame:
    """OLS factor estimates for every date at once."""
    X = loadings(curve.columns.values, lam)
    betas, *_ = np.linalg.lstsq(X, curve.values.T, rcond=None)
    return pd.DataFrame(betas.T, index=curve.index, columns=FACTORS)


def fitted_curve(factors: pd.DataFrame, tenors, lam: float) -> pd.DataFrame:
    X = loadings(tenors, lam)
    return pd.DataFrame(factors.values @ X.T, index=factors.index, columns=list(tenors))


def choose_lambda(curve: pd.DataFrame, grid) -> tuple[float, pd.Series]:
    """Pick the decay parameter that minimises total squared fitting error.

    Only call this on the estimation window, never on the full sample, or the
    out-of-sample backtest would quietly use future information.
    """
    sse = {}
    for lam in grid:
        resid = curve.values - fitted_curve(fit_factors(curve, lam), curve.columns, lam).values
        sse[lam] = float((resid ** 2).sum())
    sse = pd.Series(sse, name="sse")
    return float(sse.idxmin()), sse


def fit_quality_bp(curve: pd.DataFrame, lam: float) -> pd.Series:
    """Root mean squared fitting error by tenor, in basis points."""
    fit = fitted_curve(fit_factors(curve, lam), curve.columns, lam)
    return (((curve - fit) ** 2).mean() ** 0.5 * 100).rename("fit_rmse_bp")


def curvature_peak_years(lam: float) -> float:
    """Maturity where the curvature loading is largest (useful for explaining lam)."""
    taus = np.linspace(0.1, 30, 3000)
    return float(taus[np.argmax(loadings(taus, lam)[:, 2])])
