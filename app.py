"""Streamlit dashboard: UK gilt curve forecasting and portfolio risk.

    streamlit run app.py
"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import config, data, forecast, nelson_siegel as ns, risk

BLUE, ORANGE, AQUA, RED, GREY = "#257de0", "#f47230", "#00b894", "#ec4647", "#666666"

st.set_page_config(page_title="UK Gilt Curve & Risk Lab", layout="wide")


# --------------------------------------------------------------------------- #
# Data (cached so the app is fast; refresh button clears it)
# --------------------------------------------------------------------------- #
@st.cache_data(ttl=6 * 3600, show_spinner="Loading Bank of England curves...")
def get_curve() -> pd.DataFrame:
    try:
        return data.load_curve()
    except FileNotFoundError:
        return data.build_dataset()  # first run with no saved data


@st.cache_data(show_spinner="Running the out-of-sample backtest...")
def get_backtest(monthly: pd.DataFrame):
    bt = forecast.backtest(monthly)
    return bt["lambda"], bt["summary"]


@st.cache_data(show_spinner=False)
def get_live(monthly: pd.DataFrame):
    return forecast.forecast_curve(monthly)


def style(fig, title, x, y, h=430):
    fig.update_layout(template="simple_white", title=dict(text=title, x=0, font=dict(size=16)),
                      xaxis_title=x, yaxis_title=y, height=h, hovermode="x unified",
                      legend=dict(orientation="h", y=-0.2), margin=dict(l=10, r=10, t=50, b=10))
    fig.update_xaxes(showgrid=True, gridcolor="#eeeeee")
    fig.update_yaxes(showgrid=True, gridcolor="#eeeeee")
    return fig


full = get_curve()
model_panel = data.select(full, config.MODEL_TENORS)   # 1-25y, complete from 2005
curve = data.select(full, config.RISK_TENORS)          # 1-30y, for pricing and risk
monthly = data.month_end(model_panel)
val_date = curve.index[-1]
today = curve.iloc[-1]
live = get_live(monthly)

# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #
st.title("UK Gilt Curve Forecasting & Portfolio Risk")
st.caption(f"Bank of England nominal spot curves, {len(model_panel):,} business days to "
           f"**{val_date:%d %b %Y}**. Nelson-Siegel factor model, VAR forecasts, full-revaluation risk.")
if st.sidebar.button("Refresh BoE data now"):
    try:
        data.build_dataset()
        st.cache_data.clear()
        st.rerun()
    except Exception as exc:
        st.sidebar.warning(f"Refresh failed, still showing saved data. ({exc})")
st.sidebar.markdown("**Settings**")
horizon = st.sidebar.selectbox("Forecast horizon (months)", config.FORECAST_HORIZONS_M, index=2)

k = st.columns(4)
k[0].metric("10y gilt (zero)", f"{today[10.0]:.2f}%",
            f"{(today[10.0] - curve.iloc[-2][10.0]) * 100:+.1f}bp on the day", delta_color="off")
k[1].metric("2s10s slope", f"{(today[10.0] - today[2.0]) * 100:.0f}bp")
k[2].metric("10s30s slope", f"{(today[30.0] - today[10.0]) * 100:.0f}bp")
fc_h = live["forecast"].query("horizon_m == @horizon").set_index("tenor")
k[3].metric(f"Model 10y in {horizon}m", f"{fc_h.loc[10.0, 'forecast']:.2f}%",
            f"{(fc_h.loc[10.0, 'forecast'] - today[10.0]) * 100:+.0f}bp", delta_color="off")

tab1, tab2, tab3, tab4 = st.tabs(["Curve & forecast", "Model backtest", "Portfolio risk", "Stress & VaR"])

# --------------------------------------------------------------------------- #
# 1. Curve & forecast
# --------------------------------------------------------------------------- #
with tab1:
    compare = st.date_input("Compare with curve on", value=(val_date - pd.DateOffset(years=1)).date(),
                            min_value=curve.index[0].date(), max_value=val_date.date())
    st.caption("Curves shown to 30 years; the model forecasts 1 to 25 years (the range the BoE "
               "covers back to 2005).")
    past = curve.loc[:pd.Timestamp(compare)].iloc[-1]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fc_h.index, y=fc_h["upper"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=fc_h.index, y=fc_h["lower"], mode="lines", fill="tonexty", fillcolor="rgba(244,114,48,0.15)",
                             line=dict(width=0), name="95% band", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=past.index, y=past.values, name=f"{past.name:%d %b %Y}",
                             line=dict(color=AQUA, width=2), mode="lines+markers"))
    fig.add_trace(go.Scatter(x=today.index, y=today.values, name=f"{val_date:%d %b %Y} (latest)",
                             line=dict(color=BLUE, width=2), mode="lines+markers"))
    fig.add_trace(go.Scatter(x=fc_h.index, y=fc_h["forecast"], name=f"{horizon}m VAR forecast",
                             line=dict(color=ORANGE, width=2, dash="dash"), mode="lines+markers"))
    st.plotly_chart(style(fig, "Gilt spot curve", "Maturity (years)", "Yield (%)"), width="stretch")

    f = live["factors"]
    c1, c2 = st.columns([2, 1])
    with c1:
        fig = go.Figure()
        for col, c in zip(ns.FACTORS, [BLUE, ORANGE, AQUA]):
            fig.add_trace(go.Scatter(x=f.index, y=f[col], name=col.title(), line=dict(color=c, width=2)))
        st.plotly_chart(style(fig, "Nelson-Siegel factors (month-end)", "", "%"), width="stretch")
    with c2:
        st.markdown(f"""
**How to read this**

* **Level** is the long-run yield. It moves the whole curve.
* **Slope** is short minus long. Negative means an upward-sloping curve.
* **Curvature** is the hump in the belly, peaking near **{ns.curvature_peak_years(live['lambda']):.1f} years**
  (lambda = {live['lambda']:.2f}).

The forecast models these three numbers with a VAR(1) and rebuilds the whole curve from them.
Fitting error over the last year: **{ns.fit_quality_bp(model_panel.iloc[-250:], live['lambda']).mean():.1f}bp** on average.
""")

# --------------------------------------------------------------------------- #
# 2. Backtest
# --------------------------------------------------------------------------- #
with tab2:
    lam_bt, summ = get_backtest(monthly)
    st.markdown(f"Expanding-window backtest. Lambda ({lam_bt:.2f}) is chosen on the first "
                f"{config.INITIAL_WINDOW_M} months only, so no future data leaks in. "
                "A ratio below 1 means the model beat the random walk.")
    s = summ.query("horizon_m == @horizon")
    fig = go.Figure()
    for m, c in [("AR(1)", BLUE), ("VAR(1)", ORANGE)]:
        d = s[s.model == m]
        fig.add_trace(go.Bar(x=[f"{t:g}y" for t in d.tenor], y=d.rmse_vs_rw, name=m, marker_color=c,
                             customdata=d[["rmse_bp", "dm_pvalue"]].values,
                             hovertemplate="%{x}: ratio %{y:.2f}<br>RMSE %{customdata[0]:.1f}bp"
                                           "<br>DM p-value %{customdata[1]:.3f}<extra>" + m + "</extra>"))
    fig.add_hline(y=1, line_dash="dash", line_color="#191919")
    st.plotly_chart(style(fig, f"{horizon}-month ahead RMSE relative to random walk", "Maturity",
                          "RMSE ÷ random walk"), width="stretch")
    table = s.pivot_table(index="tenor", columns="model", values="rmse_bp").round(1)
    pvals = s.query("model != 'Random walk'").pivot_table(index="tenor", columns="model", values="dm_pvalue")
    table = table.join(pvals.add_suffix(" DM p-value").round(3))
    st.dataframe(table, width="stretch")
    st.caption("RMSE in basis points. Diebold-Mariano p-values below 0.05 mean the difference from "
               "the random walk is unlikely to be luck. Honest finding to report either way.")

# --------------------------------------------------------------------------- #
# 3. Portfolio risk
# --------------------------------------------------------------------------- #
with tab3:
    st.markdown("Edit the portfolio below (add rows, change coupons, maturities or sizes). "
                "Swap in real gilts from the UK Debt Management Office list if you like.")
    port_df = pd.read_csv(config.DATA_DIR / "portfolio.csv", parse_dates=["maturity"])
    edited = st.data_editor(port_df, num_rows="dynamic", width="stretch",
                            column_config={"maturity": st.column_config.DateColumn(format="YYYY-MM-DD")})
    edited = edited.dropna()
    bonds = [risk.Bond(r["name"], float(r["coupon_pct"]), pd.Timestamp(r["maturity"]), float(r["notional_gbp"]))
             for _, r in edited.iterrows() if pd.Timestamp(r["maturity"]) > val_date]
    if not bonds:
        st.warning("Add at least one bond that has not matured.")
        st.stop()
    rt = risk.portfolio_risk(bonds, today, val_date)
    P = rt.set_index("bond").loc["PORTFOLIO"]
    m = st.columns(4)
    m[0].metric("Market value", f"£{P['market_value_gbp'] / 1e6:,.2f}m")
    m[1].metric("DV01", f"£{P['dv01_gbp']:,.0f}")
    m[2].metric("Effective duration", f"{P['effective_dur']:.2f}")
    m[3].metric("Effective convexity", f"{P['effective_conv']:.1f}")
    show = ["bond", "clean_price", "ytm_pct", "macaulay_dur", "modified_dur", "effective_dur",
            "convexity", "dv01_gbp", "market_value_gbp"]
    st.dataframe(rt[show].round(2), width="stretch", hide_index=True)
    keys = config.KEY_RATE_TENORS
    fig = go.Figure(go.Bar(x=[f"{k}y" for k in keys], y=[P[f"krd_{k}y"] for k in keys], marker_color=BLUE,
                           hovertemplate="%{x}: %{y:.2f}<extra></extra>"))
    st.plotly_chart(style(fig, "Key rate durations (portfolio)", "Key tenor", "Duration", h=360),
                    width="stretch")
    st.caption("Macaulay/modified duration and convexity use each bond's own yield (CFA Level I definitions). "
               "Effective duration, convexity, DV01 and key rate durations bump the whole spot curve.")

# --------------------------------------------------------------------------- #
# 4. Stress & VaR
# --------------------------------------------------------------------------- #
with tab4:
    scen = risk.standard_scenarios()
    if curve.index[0] <= pd.Timestamp(config.LDI_START):
        scen["Sept 2022 mini-budget replay"] = risk.historical_shock(curve, config.LDI_START, config.LDI_END)
    year_ago = curve.loc[:val_date - pd.DateOffset(years=1)].iloc[-1]
    scen["Last-12-months replay"] = (today - year_ago) * 100
    scen[f"Model {horizon}m forecast"] = (fc_h["forecast"] - today.reindex(fc_h.index)) * 100
    scen[f"Model {horizon}m upper 95% band"] = (fc_h["upper"] - today.reindex(fc_h.index)) * 100

    st.markdown("**Build your own scenario** (bp shocks; tenors in between are interpolated)")
    cc = st.columns(4)
    custom = pd.Series({2.0: cc[0].slider("2y", -200, 200, 0, 5), 5.0: cc[1].slider("5y", -200, 200, 0, 5),
                        10.0: cc[2].slider("10y", -200, 200, 50, 5), 30.0: cc[3].slider("30y", -200, 200, 100, 5)})
    scen["Custom"] = custom

    res = risk.run_scenarios(bonds, today, val_date, scen, rt).sort_values("pnl_gbp")
    fig = go.Figure(go.Bar(y=res.scenario, x=res.pnl_gbp, orientation="h",
                           marker_color=[RED if v < 0 else BLUE for v in res.pnl_gbp],
                           customdata=res[["pnl_pct", "approx_error_gbp"]].values,
                           hovertemplate="£%{x:,.0f} (%{customdata[0]:.2f}%)<br>Duration-convexity "
                                         "estimate off by £%{customdata[1]:,.0f}<extra></extra>"))
    st.plotly_chart(style(fig, "Scenario P&L (full revaluation)", "£", "", h=480), width="stretch")
    st.dataframe(res.round(1), width="stretch", hide_index=True)

    v = risk.historical_var(bonds, curve, val_date)
    a, b = st.columns(2)
    a.metric(f"1-day {v['confidence']:.0%} historical VaR", f"£{v['var_gbp']:,.0f}")
    b.metric("Expected shortfall", f"£{v['es_gbp']:,.0f}")
    fig = go.Figure(go.Histogram(x=v["pnl"], nbinsx=60, marker_color=BLUE))
    fig.add_vline(x=-v["var_gbp"], line_color=RED, line_width=2)
    st.plotly_chart(style(fig, f"1-day P&L under every curve move of the last {config.VAR_LOOKBACK_YEARS} years",
                          "£", "Days", h=380), width="stretch")

st.divider()
st.caption("Educational project. Not investment advice. Data: Bank of England yield curves. "
           "Model limits: Nelson-Siegel smooths away small kinks; VAR bands ignore parameter "
           "uncertainty; historical VaR assumes the past few years are representative.")
