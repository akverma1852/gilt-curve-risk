"""Project-wide settings. Change things here rather than inside the modules."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
OUTPUT_DIR = ROOT / "outputs"

# Bank of England yield curve files (Excel workbooks inside zip archives).
# There is no API for these, so we download the zips directly.
BOE_BASE = "https://www.bankofengland.co.uk/-/media/boe/files/statistics/yield-curves"
BOE_ARCHIVE_URL = f"{BOE_BASE}/glcnominalddata.zip"         # full daily history, refreshed monthly
BOE_LATEST_URL = f"{BOE_BASE}/latest-yield-curve-data.zip"  # current month, refreshed daily

# The BoE publishes a 0.5-year maturity grid, but not every tenor exists on every day:
# the 6-month point is often blank, and before 2016 the curve stops at 25 years.
# So we keep two panels from the same data:
#   MODEL_TENORS: complete from 2005, used to fit and forecast the curve
#   RISK_TENORS : include 30y for pricing long gilts (complete from 2016)
MODEL_TENORS = [1, 2, 3, 5, 7, 10, 15, 20, 25]
RISK_TENORS = [1, 2, 3, 5, 7, 10, 15, 20, 25, 30]
SAMPLE_START = "2005-01-01"

# BoE spot rates are treated as continuously compounded zero rates.
# This is an assumption: check the BoE yield curve notes if you need exact
# pricing. Switch to "annual" or "semiannual" here if you find otherwise.
COMPOUNDING = "continuous"

# Forecasting setup (Diebold and Li, 2006 style)
FORECAST_HORIZONS_M = [1, 6, 12]      # months ahead
INITIAL_WINDOW_M = 60                 # first 5 years used only for estimation
LAMBDA_GRID = [round(0.1 + 0.02 * i, 2) for i in range(60)]  # decay parameter search grid (per year)

# Risk engine
KEY_RATE_TENORS = [2, 5, 10, 20, 30]
VAR_CONFIDENCE = 0.99
VAR_LOOKBACK_YEARS = 3

# Historical stress window: the September 2022 mini-budget sold off long gilts
# until the Bank of England announced emergency purchases on 28 September 2022.
LDI_START = "2022-09-22"   # day before the mini-budget statement
LDI_END = "2022-09-27"     # day before the BoE intervention
