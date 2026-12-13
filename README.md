# UK Gilt Curve Forecasting & Portfolio Risk Lab

A live, self-updating Python project that forecasts the UK government bond (gilt) yield curve and measures the interest rate risk of a gilt portfolio. The data comes from the Bank of England, refreshes every weekday through GitHub Actions, and feeds a Streamlit dashboard.

**Live app:** [gilt-curve-risk.streamlit.app](https://gilt-curve-risk.streamlit.app) · **Report:** [Where the Gilt Curve Bites (PDF)](report/Where_the_Gilt_Curve_Bites.pdf) · **Author:** Aditya Verma, CFA Level I Candidate

![Curve and forecast](outputs/charts/1_curve_forecast.png)

## What it does

| Part | What happens | Why it matters |
|---|---|---|
| **Data** | Downloads the Bank of England's daily fitted nominal spot curves (2005 to today), then range-checks and cleans them | Real, official data that updates every business day |
| **Curve model** | Fits a **Nelson-Siegel** model each day, turning 11 yields into 3 factors: level, slope and curvature | Shows how fixed income desks summarise the curve |
| **Forecast** | Forecasts the factors with **AR(1)** (Diebold-Li) and **VAR(1)**, then rebuilds the curve 1, 6 and 12 months ahead with 95% bands | Time series modelling applied to a real market problem |
| **Honest backtest** | Expanding-window test against a **random walk**, with **Diebold-Mariano** significance tests and no look-ahead | Shows the model's limits instead of only its strengths |
| **Bond risk** | YTM, Macaulay and modified duration, convexity (CFA Level I), plus effective duration, **DV01** and **key rate durations** off the full curve | Links the textbook measures to how a risk desk works |
| **Stress tests** | Full revaluation under parallel shifts, steepeners and flatteners, a **replay of the September 2022 mini-budget sell-off**, the model's own forecast, and custom shocks | Tests the portfolio against a real crisis, not just made-up shocks |
| **VaR** | 1-day 99% historical VaR and expected shortfall from three years of real daily curve moves | Standard market risk reporting |

## Results

Real Bank of England data, 5,545 business days from January 2005 to 10 December 2026.

**Forecasting: the random walk wins, and that is the finding.**

* Nelson-Siegel fits the curve closely: 3.8bp average fitting error over the last year.
* Across about 200 monthly out-of-sample forecasts from the end of 2009, neither AR(1) nor VAR(1) beat a random walk at any horizon or maturity. At 12 months, the VAR's error on the 10-year yield was 98bp against 90bp for the random walk (Diebold-Mariano p = 0.046).
* Why: the sample runs through QE, near-zero Bank Rate and then the 2022 to 2023 hiking cycle. Mean-reverting models keep pulling yields back to an old average that no longer applies. This matches the wider research: beating a random walk on yields is hard outside stable regimes.

**Risk (illustrative £8.4m gilt portfolio, as of 10 Dec 2026):**

* DV01 £5,885, effective duration 7.03, with most of the risk at the 20-year key rate.
* 1-day 99% historical VaR £79.9k, expected shortfall £87.6k.
* Replaying the September 2022 mini-budget move loses £542k, almost the same as a +100bp parallel shock, but concentrated at the long end.
* Key-rate-duration plus convexity estimates land within about £12k of full revaluation in every scenario.

![Backtest](outputs/charts/3_backtest_vs_random_walk.png)
![Scenarios](outputs/charts/4_scenarios.png)

## Run it yourself

```bash
git clone https://github.com/akverma1852/gilt-curve-risk.git
cd gilt-curve-risk
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python run_pipeline.py        # downloads BoE data, runs every model, saves outputs/
streamlit run app.py          # opens the dashboard in your browser
python -m pytest -q           # textbook sanity checks
```

No internet? `python tests/make_synthetic.py && python run_pipeline.py --offline` runs everything on synthetic test data. Never publish results from synthetic data.

## Project layout

```
src/
  config.py          all settings (tenors, horizons, stress dates, VaR settings)
  data.py            BoE download, parsing, cleaning
  nelson_siegel.py   factor fitting, lambda selection
  forecast.py        AR/VAR forecasts, backtest, Diebold-Mariano test
  risk.py            bond pricing, durations, DV01, key rates, scenarios, VaR
  charts.py          PNG charts for the README and LinkedIn
app.py               Streamlit dashboard
run_pipeline.py      one command for the whole pipeline
data/portfolio.csv   the portfolio (edit it, or edit it live in the app)
.github/workflows/   daily automatic refresh
tests/               unit tests and offline test data
```

## Method notes and limits

* **Lambda** (the Nelson-Siegel decay parameter) is chosen on the first 60 months only for the backtest, so the test never sees future data. The live forecast re-estimates it on the full sample.
* **Forecast bands** come from the VAR error covariance mapped through the loadings. They ignore parameter uncertainty and fitting error, so the true uncertainty is wider.
* **Pricing** interpolates the BoE spot curve linearly between the 11 modelling tenors and treats the rates as continuously compounded (`COMPOUNDING` in `config.py`). Day counts are simplified (actual/365.25), so prices are close to, not identical to, DMO prices.
* **Portfolio** bonds are illustrative. Replace them with real gilts from the UK Debt Management Office to make it more realistic.
* **Historical VaR** assumes the last three years of moves describe tomorrow. The mini-budget replay shows why that can be wrong.

## Possible extensions

Index-linked gilts and breakeven inflation · Svensson (4-factor) model · Bank Rate expectations from the OIS curve · Regime-switching VAR · Comparison with US Treasuries

_Educational project. Not investment advice._
