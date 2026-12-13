"""Offline test data.

Creates (1) a fake BoE-style workbook to test the parser and (2) a synthetic
curve panel so the whole pipeline and dashboard can run without internet.
Synthetic data is for testing only. Never publish results based on it.
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402
from src.nelson_siegel import loadings  # noqa: E402


def synthetic_panel(start="2005-01-03", end="2026-12-11", seed=7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    grid = np.arange(0.5, 40.01, 0.5)
    mu = np.array([4.0, -1.0, 0.5])
    A = np.diag([0.9995, 0.998, 0.995])
    f = np.array([4.5, -0.5, 0.0])
    out = np.empty((len(dates), len(grid)))
    L = loadings(grid, 0.45)
    for i in range(len(dates)):
        f = mu + A @ (f - mu) + rng.normal(0, [0.04, 0.05, 0.08])
        out[i] = L @ f + rng.normal(0, 0.01, len(grid))
    return pd.DataFrame(out, index=dates, columns=grid)


def fake_boe_workbook(panel: pd.DataFrame) -> bytes:
    """Mimic the BoE layout: title rows, a maturity row, a units row, then data."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        for sheet in ["1. fwds, short end", "2. fwd curve", "3. spot, short end", "4. spot curve"]:
            rows = [["UK nominal spot curve"] + [None] * panel.shape[1],
                    [None] * (panel.shape[1] + 1),
                    ["years:"] + list(panel.columns),
                    ["Maturity"] + [None] * panel.shape[1]]
            body = [[d.to_pydatetime()] + list(v) for d, v in zip(panel.index, panel.values)]
            pd.DataFrame(rows + body).to_excel(xw, sheet_name=sheet, header=False, index=False)
    return buf.getvalue()


if __name__ == "__main__":
    panel = synthetic_panel()

    # Parser round trip on a small slice
    from src.data import clean_curve, parse_workbook
    parsed = parse_workbook(fake_boe_workbook(panel.iloc[-60:]))
    assert parsed.shape == (60, panel.shape[1]), parsed.shape
    assert np.allclose(parsed.values, panel.iloc[-60:].values)
    print("parser OK:", parsed.shape)

    panel.loc[:"2015-12-31", panel.columns > 25] = np.nan   # mimic the real BoE gaps
    panel.iloc[::3, 0] = np.nan
    curve = clean_curve(panel)
    config.DATA_DIR.mkdir(exist_ok=True)
    curve.to_csv(config.DATA_DIR / "gilt_spot_curve.csv", float_format="%.5f")
    print("synthetic panel saved:", curve.shape)
