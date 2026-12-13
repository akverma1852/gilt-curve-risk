"""Download and clean the Bank of England nominal gilt spot curve.

The BoE publishes daily fitted (Anderson-Sleath) zero-coupon curves as Excel
workbooks inside zip files:
  * an archive zip with the full history, split into several workbooks by period
  * a "latest" zip with the current month, updated every business day

We download both, read the standard "spot curve" sheet from every nominal
daily workbook, stack them, and let the latest data win where dates overlap.

Output: data/gilt_spot_curve.csv, one row per business day, one column per
maturity on the BoE grid (0.5 to 40 years), values in percent, blanks where
the BoE has no value for that day.
"""
from __future__ import annotations

import io
import re
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from . import config

HEADERS = {"User-Agent": "Mozilla/5.0 (gilt-curve-risk research project)"}


# --------------------------------------------------------------------------- #
# Downloading
# --------------------------------------------------------------------------- #
def _download(url: str, dest: Path, max_age_hours: float) -> Path:
    """Download url to dest unless a fresh enough copy is already cached."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (time.time() - dest.stat().st_mtime) < max_age_hours * 3600:
        return dest
    resp = requests.get(url, headers=HEADERS, timeout=120)
    resp.raise_for_status()
    if not resp.content.startswith(b"PK"):
        raise ValueError(f"{url} did not return a zip file. The BoE may have moved it.")
    dest.write_bytes(resp.content)
    return dest


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
SPOT_SHEET = re.compile(r"spot curve\s*$", re.IGNORECASE)  # standard sheet, not "spot, short end"


def _find_maturity_row(raw: pd.DataFrame) -> int | None:
    """The maturity header row is the first row whose numbers increase steadily."""
    for i in range(min(10, len(raw))):
        vals = pd.to_numeric(raw.iloc[i, 1:], errors="coerce").dropna()
        if len(vals) >= 5 and (vals > 0).all() and vals.is_monotonic_increasing:
            return i
    return None


def _to_dates(col: pd.Series) -> pd.Series:
    """Dates may arrive as real dates or as Excel serial numbers."""
    def one(x):
        if isinstance(x, (pd.Timestamp, np.datetime64)) or hasattr(x, "year"):
            return pd.Timestamp(x)
        if isinstance(x, (int, float, np.integer, np.floating)) and 20000 < x < 80000:
            return pd.Timestamp("1899-12-30") + pd.Timedelta(days=float(x))
        return pd.NaT
    return pd.to_datetime(col.map(one), errors="coerce")


def parse_workbook(xls_bytes: bytes) -> pd.DataFrame:
    """Read the nominal spot curve sheet of one BoE workbook into a wide frame."""
    book = pd.ExcelFile(io.BytesIO(xls_bytes), engine="openpyxl")
    sheet = next((s for s in book.sheet_names if SPOT_SHEET.search(s.strip())), None)
    if sheet is None:
        return pd.DataFrame()

    raw = book.parse(sheet, header=None)
    m_row = _find_maturity_row(raw)
    if m_row is None:
        return pd.DataFrame()

    maturities = pd.to_numeric(raw.iloc[m_row, 1:], errors="coerce")
    body = raw.iloc[m_row + 1:, :]
    dates = _to_dates(body.iloc[:, 0])
    keep = dates.notna()

    values = body.loc[keep].iloc[:, 1:].apply(pd.to_numeric, errors="coerce")
    values.columns = maturities.values
    values = values.loc[:, values.columns.notna()]
    values.index = pd.DatetimeIndex(dates[keep].values, name="date")
    return values


def _parse_zip(zip_path: Path, problems: list[str] | None = None) -> list[pd.DataFrame]:
    frames = []
    problems = problems if problems is not None else []
    with zipfile.ZipFile(zip_path) as zf:
        if not any("GLC Nominal" in n for n in zf.namelist()):
            problems.append(f"{zip_path.name} has no GLC Nominal workbook; it contains {zf.namelist()[:6]}")
        for name in zf.namelist():
            if ("GLC Nominal" in name and "daily" in name.lower()
                    and name.lower().endswith((".xlsx", ".xls"))):
                years = re.findall(r"(19|20)(\d{2})", name)
                if years and int("".join(years[-1])) < int(config.SAMPLE_START[:4]):
                    continue  # whole workbook is before the sample, skip the slow read
                try:
                    df = parse_workbook(zf.read(name))
                except Exception as exc:  # e.g. an old .xls needing xlrd; we only need 2005+
                    print(f"[data] skipped {name}: {exc!r}")
                    problems.append(f"{name}: {exc!r}")
                    continue
                if not df.empty and df.index.max() >= pd.Timestamp(config.SAMPLE_START):
                    frames.append(df)
    return frames


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def build_dataset(save: bool = True, fallback_to_saved: bool = False) -> pd.DataFrame:
    """Download (with caching), parse, clean and save the spot curve panel.

    With fallback_to_saved=True, a failed download or parse returns the last
    saved panel instead of stopping (used by the dashboard's refresh button).
    """
    try:
        return _build(save)
    except Exception as exc:
        saved = config.DATA_DIR / "gilt_spot_curve.csv"
        if fallback_to_saved and saved.exists():
            print(f"[data] refresh failed, using saved data instead: {exc}")
            return load_curve()
        raise


def _build(save: bool) -> pd.DataFrame:
    archive = _download(config.BOE_ARCHIVE_URL, config.RAW_DIR / "glcnominalddata.zip", 24 * 7)
    latest = _download(config.BOE_LATEST_URL, config.RAW_DIR / "latest-yield-curve-data.zip", 6)

    problems: list[str] = []
    frames = _parse_zip(archive, problems) + _parse_zip(latest, problems)  # latest wins on overlap
    if not frames:
        detail = "; ".join(problems[:5]) or "no matching workbooks"
        raise RuntimeError(f"No nominal spot curve data found in the BoE files ({detail}).")

    curve = pd.concat(frames).sort_index()
    curve = curve[~curve.index.duplicated(keep="last")]
    curve = clean_curve(curve)

    if save:
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        curve.to_csv(config.DATA_DIR / "gilt_spot_curve.csv", float_format="%.5f")
    return curve


def clean_curve(curve: pd.DataFrame) -> pd.DataFrame:
    """Keep the full maturity grid from SAMPLE_START, range-check it, flag jumps.

    Missing points stay as NaN here; select() drops incomplete days per use.
    """
    out = curve.copy()
    out.columns = [float(c) for c in out.columns]
    out = out.loc[out.index >= config.SAMPLE_START].sort_index(axis=1)
    out = out.dropna(how="all")

    # Range checks: same habit as the dissertation. Anything outside these bounds
    # is far more likely a data error than a real market move, so blank it.
    bad = (out < -2) | (out > 20)
    if bad.values.any():
        print(f"[data] blanked {int(bad.values.sum())} out-of-range value(s)")
        out = out.mask(bad)
    core = select(out, config.MODEL_TENORS)
    jumps = core.diff().abs().max(axis=1)
    flagged = jumps[jumps > 1.0]  # > 100bp in a day on any tenor
    if len(flagged):
        print(f"[data] {len(flagged)} day(s) with a >100bp daily move kept but flagged: "
              f"{', '.join(d.strftime('%Y-%m-%d') for d in flagged.index[:5])}")
    out.columns = [float(c) for c in out.columns]
    out.index.name = "date"
    return out


def select(curve: pd.DataFrame, tenors) -> pd.DataFrame:
    """Columns for the given tenors, keeping only days where all of them exist."""
    cols = {}
    for t in tenors:
        match = [c for c in curve.columns if abs(float(c) - float(t)) < 1e-9]
        if not match:
            raise KeyError(f"Tenor {t}y not in the data")
        cols[float(t)] = curve[match[0]]
    return pd.DataFrame(cols).dropna(how="any")


def load_curve() -> pd.DataFrame:
    """Load the saved full-grid panel (run build_dataset first)."""
    path = config.DATA_DIR / "gilt_spot_curve.csv"
    if not path.exists():
        raise FileNotFoundError("No data yet. Run: python run_pipeline.py")
    df = pd.read_csv(path, index_col="date", parse_dates=True)
    df.columns = [float(c) for c in df.columns]
    return df


def month_end(curve: pd.DataFrame) -> pd.DataFrame:
    """Last available business day in each month (used for forecasting)."""
    return curve.groupby(curve.index.to_period("M")).tail(1)
