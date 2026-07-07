"""Rolling-origin (expanding-window) backtest with honest out-of-sample metrics."""
from __future__ import annotations
import numpy as np
from .forecast import MODELS


def _metrics(actual, pred):
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    err = pred - actual
    mae = np.mean(np.abs(err))
    rmse = np.sqrt(np.mean(err ** 2))
    mape = np.mean(np.abs(err / actual)) * 100
    return mae, rmse, mape


def rolling_backtest(y: np.ndarray, h: int = 12, min_train: int = 36, step: int = 1):
    """Expanding window: train on y[:o], forecast h, score against y[o:o+h].

    Returns dict: model -> {MAE, RMSE, MAPE, n_folds}.
    """
    y = np.asarray(y, dtype=float)
    origins = range(min_train, len(y) - h + 1, step)
    acc = {name: {"mae": [], "rmse": [], "mape": []} for name in MODELS}
    n = 0
    for o in origins:
        train, test = y[:o], y[o:o + h]
        for name, fn in MODELS.items():
            pred = fn(train, h)
            mae, rmse, mape = _metrics(test, pred)
            acc[name]["mae"].append(mae)
            acc[name]["rmse"].append(rmse)
            acc[name]["mape"].append(mape)
        n += 1
    summary = {}
    for name, d in acc.items():
        summary[name] = {
            "MAE": float(np.mean(d["mae"])),
            "RMSE": float(np.mean(d["rmse"])),
            "MAPE": float(np.mean(d["mape"])),
            "n_folds": n,
        }
    return summary


def skill_vs_baseline(summary: dict, baseline: str = "seasonal_naive", metric: str = "MAE"):
    """% improvement of each model over the baseline (higher = better)."""
    base = summary[baseline][metric]
    return {name: 100 * (base - s[metric]) / base for name, s in summary.items()}
