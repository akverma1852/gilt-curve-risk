"""Static PNG charts (good for LinkedIn posts and the README).

Palette: colour-blind-checked categorical order (blue, orange, aqua), one
diverging pair for gains and losses (blue vs red), recessive grey axes.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
LOSS, GAIN = "#ec4647", "#257de0"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 200, "font.size": 11,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 14, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 2,
})


def _note(fig, text):
    fig.text(0.01, -0.03, text, color=INK2, fontsize=8.5, ha="left", va="top")


def _save(fig, path: Path):
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def curve_and_forecast(curve, live, path):
    today = curve.iloc[-1]
    year_ago = curve.loc[:curve.index[-1] - pd.DateOffset(years=1)].iloc[-1]
    fc = live["forecast"].query("horizon_m == 12").set_index("tenor")
    fig, ax = plt.subplots(figsize=(12, 6.5))
    ax.fill_between(fc.index, fc["lower"], fc["upper"], color=ORANGE, alpha=0.15, lw=0)
    ax.plot(year_ago.index, year_ago.values, color=AQUA, marker="o", ms=5, label=f"{year_ago.name:%d %b %Y}")
    ax.plot(today.index, today.values, color=BLUE, marker="o", ms=5, label=f"{today.name:%d %b %Y} (latest)")
    ax.plot(fc.index, fc["forecast"], color=ORANGE, ls="--", marker="o", ms=5,
            label="12-month VAR forecast (95% band)")
    ax.set(xlabel="Maturity (years)", ylabel="Zero-coupon yield (%)")
    ax.set_title("UK gilt nominal spot curve: today, a year ago, and where the model expects it")
    ax.legend(loc="lower right")
    _note(fig, "Source: Bank of England nominal spot curves. Forecast: Nelson-Siegel factors + VAR(1). "
               "Band ignores parameter uncertainty.")
    _save(fig, path)


def factors(live, path):
    f = live["factors"]
    fig, axes = plt.subplots(3, 1, figsize=(12, 7.5), sharex=True)
    labels = {"level": "Level (long-run yield, %)", "slope": "Slope (short minus long, %)",
              "curvature": "Curvature (belly hump, %)"}
    for ax, (col, lab), c in zip(axes, labels.items(), [BLUE, ORANGE, AQUA]):
        ax.plot(f.index, f[col], color=c)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_title(lab, fontsize=11.5)
    axes[0].figure.suptitle("Nelson-Siegel factors of the gilt curve (month-end)",
                            x=0.01, ha="left", fontsize=14, fontweight="bold", color=INK)
    fig.tight_layout()
    _note(fig, f"lambda = {live['lambda']:.2f} per year")
    _save(fig, path)


def backtest_vs_rw(bt, path):
    s = bt["summary"].query("model != 'Random walk'")
    hs = sorted(s["horizon_m"].unique())
    fig, axes = plt.subplots(1, len(hs), figsize=(13, 5), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, h in zip(axes, hs):
        d = s[s.horizon_m == h].pivot(index="tenor", columns="model", values="rmse_vs_rw")
        x = np.arange(len(d))
        for m, c in [("AR(1)", BLUE), ("VAR(1)", ORANGE)]:
            ax.plot(x, d[m], color=c, marker="o", ms=8, label=m)
        ax.axhline(1, color=INK, lw=1.2, ls="--")
        ax.set_xticks(x, [f"{t:g}" for t in d.index], fontsize=9)
        ax.set_title(f"{h}-month ahead", fontsize=11.5)
        ax.set_xlabel("Maturity (years)")
    axes[0].set_ylabel("RMSE ÷ random walk RMSE")
    lo = min(0.85, float(s["rmse_vs_rw"].min()) - 0.02)
    hi = max(1.10, float(s["rmse_vs_rw"].max()) + 0.02)
    for ax in axes:
        ax.set_ylim(lo, hi)
    axes[-1].legend(loc="lower right")
    fig.suptitle("Out-of-sample: does the model beat a random walk? (below the dashed line = yes)",
                 x=0.01, ha="left", fontsize=14, fontweight="bold", color=INK)
    fig.tight_layout()
    _note(fig, f"Expanding-window backtest, lambda fixed on first {config.INITIAL_WINDOW_M} months only.")
    _save(fig, path)


def scenarios(scen, path):
    d = scen.sort_values("pnl_gbp")
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = [LOSS if v < 0 else GAIN for v in d["pnl_gbp"]]
    ax.barh(d["scenario"], d["pnl_gbp"] / 1e3, color=colors, height=0.6)
    for y, v in enumerate(d["pnl_gbp"] / 1e3):
        ax.text(v, y, f"  {v:,.0f}k  " if v >= 0 else f"  {v:,.0f}k  ", va="center",
                ha="left" if v >= 0 else "right", color=INK, fontsize=9.5)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_xlabel("Portfolio P&L (£ thousands, full revaluation)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Stress test: gilt portfolio P&L by scenario")
    lo, hi = ax.get_xlim()
    pad = (hi - lo) * 0.15
    ax.set_xlim(lo - pad, hi + pad)
    _note(fig, "Red = loss, blue = gain. Mini-budget replay applies the actual curve move "
               f"{config.LDI_START} to {config.LDI_END} to today's portfolio.")
    _save(fig, path)


def var_histogram(var, path):
    pnl = var["pnl"] / 1e3
    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.hist(pnl, bins=60, color=BLUE, edgecolor="white", linewidth=0.6)
    ax.axvline(-var["var_gbp"] / 1e3, color=LOSS, lw=2)
    ax.text(-var["var_gbp"] / 1e3, ax.get_ylim()[1] * 0.92,
            f"  {var['confidence']:.0%} 1-day VaR: £{var['var_gbp'] / 1e3:,.0f}k\n"
            f"  Expected shortfall: £{var['es_gbp'] / 1e3:,.0f}k", color=INK, va="top")
    ax.set(xlabel="1-day P&L (£ thousands)", ylabel="Days")
    ax.set_title(f"Historical VaR: today's portfolio under every daily curve move of the last "
                 f"{config.VAR_LOOKBACK_YEARS} years")
    _save(fig, path)


def key_rates(table, path):
    p = table.set_index("bond").loc["PORTFOLIO"]
    keys = config.KEY_RATE_TENORS
    vals = [p[f"krd_{k}y"] for k in keys]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar([f"{k}y" for k in keys], vals, color=BLUE, width=0.55)
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", color=INK)
    ax.set_ylabel("Key rate duration")
    ax.grid(axis="x", visible=False)
    ax.set_title(f"Where the rate risk sits (sum {sum(vals):.2f} vs effective duration "
                 f"{p['effective_dur']:.2f})")
    _save(fig, path)


def make_all(curve, bt, live, table, scen, var, folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    curve_and_forecast(curve, live, folder / "1_curve_forecast.png")
    factors(live, folder / "2_ns_factors.png")
    backtest_vs_rw(bt, folder / "3_backtest_vs_random_walk.png")
    scenarios(scen, folder / "4_scenarios.png")
    var_histogram(var, folder / "5_historical_var.png")
    key_rates(table, folder / "6_key_rate_durations.png")
