"""Rolling-origin (expanding-window) cross-validation for time series.

Each fold trains on y[:origin] and scores a `horizon`-month forecast against
the actual values that followed — the standard honest way to evaluate a
forecaster, since a random train/test split would leak the future.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .models import MIN_TRAIN, MODELS


def rolling_origin_cv(y: pd.Series, horizon: int = 12,
                      min_train: int = MIN_TRAIN, step: int = 3) -> dict:
    """Backtest every model in MODELS.

    Returns {"metrics": DataFrame indexed by model, "errors": {model: (folds, horizon) array}}.
    The per-step error arrays are kept so empirical prediction intervals can be
    built from them later.
    """
    vals = y.to_numpy(dtype=float)
    origins = list(range(min_train, len(vals) - horizon + 1, step))
    errors = {name: [] for name in MODELS}

    for origin in origins:
        train = y.iloc[:origin]
        actual = vals[origin:origin + horizon]
        for name, model in MODELS.items():
            pred = model(train, horizon)
            errors[name].append(pred - actual)

    rows = {}
    for name, errs in errors.items():
        errs = np.asarray(errs)
        actuals = np.asarray([vals[o:o + horizon] for o in origins])
        rows[name] = {
            "MAE": float(np.mean(np.abs(errs))),
            "RMSE": float(np.sqrt(np.mean(errs ** 2))),
            "MAPE_pct": float(np.mean(np.abs(errs / actuals)) * 100),
            "n_folds": len(origins),
        }
    metrics = pd.DataFrame(rows).T.sort_values("MAE")

    base = metrics.loc["seasonal_naive", "MAE"]
    metrics["skill_vs_baseline_pct"] = 100 * (base - metrics["MAE"]) / base
    return {"metrics": metrics, "errors": {k: np.asarray(v) for k, v in errors.items()}}


def forecast_with_intervals(y: pd.Series, model_name: str, cv_errors: np.ndarray,
                            horizon: int = 12, coverage: float = 0.8) -> pd.DataFrame:
    """Point forecast from the chosen model + empirical intervals from its CV errors.

    The interval for step k uses the empirical quantiles of that model's step-k
    backtest errors — no distributional assumption.
    """
    pred = MODELS[model_name](y, horizon)
    lo_q, hi_q = (1 - coverage) / 2, 1 - (1 - coverage) / 2
    lo = pred + np.quantile(cv_errors, lo_q, axis=0)[:horizon]
    hi = pred + np.quantile(cv_errors, hi_q, axis=0)[:horizon]
    dates = pd.date_range(y.index[-1], periods=horizon + 1, freq="MS")[1:]
    return pd.DataFrame({"point": pred, "lo80": lo, "hi80": hi}, index=dates)
