"""Feature engineering for the ML regressors.

Turns a monthly series into a supervised-learning table of lagged values,
a short rolling mean, a time index, and month dummies. All features are
built only from values strictly before the target month (no leakage).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LAGS = (1, 2, 3, 6, 12)


def feature_row(history: np.ndarray, t: int, month: int) -> dict:
    """Features for predicting the value at time index t, given all prior values."""
    row = {f"lag_{k}": history[-k] for k in LAGS}
    row["roll3_mean"] = float(np.mean(history[-3:]))
    row["t"] = t
    for m in range(2, 13):  # month dummies, January as reference
        row[f"m_{m}"] = 1.0 if month == m else 0.0
    return row


def make_supervised(y: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    """Full supervised table for a series. Drops the first max(LAGS) months."""
    vals = y.to_numpy(dtype=float)
    months = y.index.month
    rows, targets, idx = [], [], []
    for t in range(max(LAGS), len(vals)):
        rows.append(feature_row(vals[:t], t, months[t]))
        targets.append(vals[t])
        idx.append(y.index[t])
    X = pd.DataFrame(rows, index=idx)
    return X, pd.Series(targets, index=idx, name="deaths")
