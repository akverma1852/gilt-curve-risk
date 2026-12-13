"""Forecast the gilt curve through its Nelson-Siegel factors and test it honestly.

Models compared, all on month-end curves:
  * Random walk  : next month's curve = today's curve. Notoriously hard to beat.
  * AR(1)        : each factor follows its own AR(1) (the Diebold-Li model).
  * VAR(1)       : the three factors move together (lets slope feed into level, etc).

Backtest design (no look-ahead):
  * lambda is chosen on the first INITIAL_WINDOW_M months only
  * at every month t we re-estimate AR and VAR on data up to t, forecast
    1, 6 and 12 months ahead, and score against what actually happened
  * Diebold-Mariano tests say whether a model beats the random walk by more
    than luck would explain
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.api import VAR

from . import config
from .nelson_siegel import FACTORS, choose_lambda, fit_factors, loadings

MODELS = ["Random walk", "AR(1)", "VAR(1)"]


# --------------------------------------------------------------------------- #
# Factor models
# --------------------------------------------------------------------------- #
def _ar1_path(train: pd.DataFrame, steps: int) -> np.ndarray:
    """Iterated AR(1) forecasts for each factor independently. Shape (steps, 3)."""
    out = np.empty((steps, train.shape[1]))
    for j, col in enumerate(train.columns):
        y = train[col].values
        X = np.column_stack([np.ones(len(y) - 1), y[:-1]])
        c, phi = np.linalg.lstsq(X, y[1:], rcond=None)[0]
        f = y[-1]
        for h in range(steps):
            f = c + phi * f
            out[h, j] = f
    return out


def _var1_path(train: pd.DataFrame, steps: int) -> np.ndarray:
    res = VAR(train.values).fit(1)
    return res.forecast(train.values[-1:], steps)


# --------------------------------------------------------------------------- #
# Backtest
# --------------------------------------------------------------------------- #
def backtest(monthly_curve: pd.DataFrame,
             horizons=config.FORECAST_HORIZONS_M,
             initial_window: int = config.INITIAL_WINDOW_M) -> dict:
    tenors = list(monthly_curve.columns)
    lam, _ = choose_lambda(monthly_curve.iloc[:initial_window], config.LAMBDA_GRID)
    factors = fit_factors(monthly_curve, lam)
    L = loadings(tenors, lam)
    Y = monthly_curve.values
    n, max_h = len(monthly_curve), max(horizons)

    rows = []
    for t in range(initial_window - 1, n - min(horizons)):
        train = factors.iloc[: t + 1]
        paths = {
            "AR(1)": _ar1_path(train, max_h) @ L.T,
            "VAR(1)": _var1_path(train, max_h) @ L.T,
        }
        for h in horizons:
            if t + h >= n:
                continue
            actual = Y[t + h]
            preds = {"Random walk": Y[t], "AR(1)": paths["AR(1)"][h - 1],
                     "VAR(1)": paths["VAR(1)"][h - 1]}
            for model, pred in preds.items():
                for k, tau in enumerate(tenors):
                    rows.append((monthly_curve.index[t], h, model, tau, actual[k] - pred[k]))

    errors = pd.DataFrame(rows, columns=["origin", "horizon", "model", "tenor", "error_pct"])
    return {"lambda": lam, "errors": errors, "summary": summarise(errors)}


def diebold_mariano(e_model: np.ndarray, e_bench: np.ndarray, h: int) -> tuple[float, float]:
    """DM test on squared errors with Newey-West variance and the Harvey et al.
    small-sample correction. Negative stat = model beats benchmark."""
    d = e_model ** 2 - e_bench ** 2
    T = len(d)
    if T < 10:
        return np.nan, np.nan
    d_bar = d.mean()
    dc = d - d_bar
    var = dc @ dc / T
    for lag in range(1, h):
        var += 2 * (1 - lag / h) * (dc[lag:] @ dc[:-lag]) / T
    if var <= 0:
        return np.nan, np.nan
    dm = d_bar / np.sqrt(var / T)
    dm *= np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    p = 2 * stats.t.sf(abs(dm), df=T - 1)
    return float(dm), float(p)


def summarise(errors: pd.DataFrame) -> pd.DataFrame:
    """RMSE (bp) by model, horizon and tenor, plus ratio and DM test vs random walk."""
    out = []
    for (h, tau), g in errors.groupby(["horizon", "tenor"]):
        piv = g.pivot(index="origin", columns="model", values="error_pct").dropna()
        rw = piv["Random walk"].values
        for model in MODELS:
            e = piv[model].values
            rmse = np.sqrt(np.mean(e ** 2)) * 100
            rel = rmse / (np.sqrt(np.mean(rw ** 2)) * 100)
            dm, p = (np.nan, np.nan) if model == "Random walk" else diebold_mariano(e, rw, h)
            out.append((h, tau, model, rmse, rel, dm, p, len(e)))
    return pd.DataFrame(out, columns=["horizon_m", "tenor", "model", "rmse_bp",
                                      "rmse_vs_rw", "dm_stat", "dm_pvalue", "n_forecasts"])


# --------------------------------------------------------------------------- #
# Live forecast
# --------------------------------------------------------------------------- #
def forecast_curve(monthly_curve: pd.DataFrame, horizons=config.FORECAST_HORIZONS_M,
                   z: float = 1.96) -> dict:
    """Fit VAR(1) on all available factors and forecast the curve with bands.

    The bands come from the VAR forecast error covariance mapped through the
    Nelson-Siegel loadings. They ignore parameter uncertainty and fitting
    error, so treat them as a lower bound on the true uncertainty.
    """
    tenors = list(monthly_curve.columns)
    lam, _ = choose_lambda(monthly_curve, config.LAMBDA_GRID)
    factors = fit_factors(monthly_curve, lam)
    L = loadings(tenors, lam)

    res = VAR(factors.values).fit(1)
    max_h = max(horizons)
    path = res.forecast(factors.values[-1:], max_h)
    mse = res.mse(max_h)

    rows = []
    for h in horizons:
        mean = L @ path[h - 1]
        sd = np.sqrt(np.clip(np.diag(L @ mse[h - 1] @ L.T), 0, None))
        for k, tau in enumerate(tenors):
            rows.append((h, tau, mean[k], mean[k] - z * sd[k], mean[k] + z * sd[k]))
    fc = pd.DataFrame(rows, columns=["horizon_m", "tenor", "forecast", "lower", "upper"])
    factor_path = pd.DataFrame(path, columns=FACTORS, index=range(1, max_h + 1))
    return {"lambda": lam, "factors": factors, "forecast": fc,
            "factor_path": factor_path, "var_coefs": res.coefs[0],
            "as_of": monthly_curve.index[-1]}
