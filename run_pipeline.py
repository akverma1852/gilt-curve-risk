"""Run everything end to end.

    python run_pipeline.py            # download latest BoE data, then model
    python run_pipeline.py --offline  # reuse data/gilt_spot_curve.csv

Writes CSV results to outputs/ and charts to outputs/charts/.
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from src import charts, config, data, forecast, nelson_siegel as ns, risk


def main(offline: bool = False) -> None:
    out = config.OUTPUT_DIR
    out.mkdir(parents=True, exist_ok=True)

    # 1. Data -------------------------------------------------------------- #
    full = data.load_curve() if offline else data.build_dataset()
    model_panel = data.select(full, config.MODEL_TENORS)   # 1-25y, complete from 2005
    curve = data.select(full, config.RISK_TENORS)          # 1-30y, for pricing and risk
    monthly = data.month_end(model_panel)
    val_date = curve.index[-1]
    print(f"[data] model panel: {len(model_panel):,} days from {model_panel.index[0]:%d %b %Y}; "
          f"risk panel: {len(curve):,} days to {val_date:%d %b %Y}")

    # 2. Backtest ---------------------------------------------------------- #
    bt = forecast.backtest(monthly)
    bt["summary"].to_csv(out / "backtest_summary.csv", index=False)
    print(f"[forecast] lambda (estimation window) = {bt['lambda']:.2f}, "
          f"curvature peaks at {ns.curvature_peak_years(bt['lambda']):.1f}y")
    headline = (bt["summary"].query("model != 'Random walk'")
                .pivot_table(index=["horizon_m", "model"], columns="tenor", values="rmse_vs_rw"))
    print("[forecast] RMSE relative to random walk (<1 means the model wins):")
    print(headline.round(2).to_string())

    # 3. Live forecast ----------------------------------------------------- #
    live = forecast.forecast_curve(monthly)
    live["forecast"].to_csv(out / "curve_forecast.csv", index=False)
    live["factors"].to_csv(out / "ns_factors_monthly.csv")
    fit_bp = ns.fit_quality_bp(model_panel.iloc[-250:], live["lambda"])

    # 4. Risk -------------------------------------------------------------- #
    today = curve.iloc[-1]
    bonds = risk.load_portfolio(config.DATA_DIR / "portfolio.csv")
    table = risk.portfolio_risk(bonds, today, val_date)
    table.to_csv(out / "portfolio_risk.csv", index=False)

    scen = risk.standard_scenarios()
    if curve.index[0] <= pd.Timestamp(config.LDI_START):
        scen["Sept 2022 mini-budget replay"] = risk.historical_shock(
            curve, config.LDI_START, config.LDI_END)
    year_ago = curve.loc[:val_date - pd.DateOffset(years=1)].iloc[-1]
    scen["Last-12-months replay"] = (today - year_ago) * 100
    fc12 = live["forecast"].query("horizon_m == 12").set_index("tenor")
    scen["Model 12m forecast (VAR)"] = (fc12["forecast"] - today.reindex(fc12.index)) * 100
    scen["Model 12m upper 95% band"] = (fc12["upper"] - today.reindex(fc12.index)) * 100
    scen_table = risk.run_scenarios(bonds, today, val_date, scen, table)
    scen_table.to_csv(out / "scenarios.csv", index=False)

    var = risk.historical_var(bonds, curve, val_date)
    var["pnl"].to_csv(out / "historical_var_pnl.csv", header=["pnl_gbp"])

    # 5. Summary + charts -------------------------------------------------- #
    port = table.set_index("bond").loc["PORTFOLIO"]
    summary = {
        "as_of": f"{val_date:%Y-%m-%d}",
        "lambda_live": live["lambda"],
        "fit_rmse_bp_last_year": round(float(fit_bp.mean()), 2),
        "portfolio_market_value_gbp": round(float(port["market_value_gbp"])),
        "portfolio_dv01_gbp": round(float(port["dv01_gbp"])),
        "portfolio_effective_duration": round(float(port["effective_dur"]), 2),
        "var_1d_99_gbp": round(float(var["var_gbp"])),
        "es_1d_99_gbp": round(float(var["es_gbp"])),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    charts.make_all(curve, bt, live, table, scen_table, var, out / "charts")

    print(f"[risk] value £{port['market_value_gbp']:,.0f} | DV01 £{port['dv01_gbp']:,.0f} | "
          f"eff. duration {port['effective_dur']:.2f} | 1-day 99% VaR £{var['var_gbp']:,.0f}")
    print(scen_table[["scenario", "pnl_gbp", "approx_error_gbp"]].round(0).to_string(index=False))
    print(f"Done. Results in {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--offline", action="store_true", help="use the saved CSV instead of downloading")
    main(p.parse_args().offline)
