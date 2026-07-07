"""Forecasting models: classical baselines, statsmodels, and scikit-learn.

Every model is a function (y: pd.Series, horizon: int) -> np.ndarray of length
`horizon`, and is listed in MODELS so the backtest picks it up automatically.
The ML regressors forecast recursively: each predicted month is appended to the
history and used to build the next month's lag features.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

from .features import LAGS, feature_row, make_supervised


# ---------------------------------------------------------------- baselines

def seasonal_naive(y: pd.Series, horizon: int) -> np.ndarray:
    """Repeat the same month from last year — the baseline every model must beat."""
    last_year = y.to_numpy(dtype=float)[-12:]
    return np.resize(last_year, horizon)


# ------------------------------------------------------------- statsmodels

def holt_winters(y: pd.Series, horizon: int) -> np.ndarray:
    """Additive Holt-Winters with a damped trend (local level/trend/seasonality)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ExponentialSmoothing(
            y, trend="add", damped_trend=True,
            seasonal="add", seasonal_periods=12,
        ).fit()
    return np.asarray(fit.forecast(horizon))


def sarima(y: pd.Series, horizon: int) -> np.ndarray:
    """SARIMA(1,1,1)(0,1,1)12 — a standard order for monthly seasonal counts."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = SARIMAX(
            y, order=(1, 1, 1), seasonal_order=(0, 1, 1, 12),
        ).fit(disp=False)
    return np.asarray(fit.forecast(horizon))


# ------------------------------------------------------------ scikit-learn

def _recursive_ml(estimator, y: pd.Series, horizon: int) -> np.ndarray:
    X, target = make_supervised(y)
    estimator.fit(X, target)

    history = list(y.to_numpy(dtype=float))
    months = pd.date_range(y.index[-1], periods=horizon + 1, freq="MS")[1:].month
    preds = []
    for step in range(horizon):
        row = feature_row(np.asarray(history), len(history), months[step])
        pred = float(estimator.predict(pd.DataFrame([row]))[0])
        preds.append(pred)
        history.append(pred)
    return np.asarray(preds)


def ridge_lags(y: pd.Series, horizon: int) -> np.ndarray:
    return _recursive_ml(Ridge(alpha=1.0), y, horizon)


def random_forest(y: pd.Series, horizon: int) -> np.ndarray:
    return _recursive_ml(
        RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=0),
        y, horizon)


def gradient_boosting(y: pd.Series, horizon: int) -> np.ndarray:
    return _recursive_ml(
        GradientBoostingRegressor(n_estimators=300, learning_rate=0.05,
                                  max_depth=2, random_state=0),
        y, horizon)


MODELS = {
    "seasonal_naive": seasonal_naive,
    "holt_winters": holt_winters,
    "sarima": sarima,
    "ridge_lags": ridge_lags,
    "random_forest": random_forest,
    "gradient_boosting": gradient_boosting,
}

# Minimum history a model needs (SARIMA/HW need a few seasonal cycles;
# the ML models need max(LAGS) months just to build their first feature row).
MIN_TRAIN = max(48, max(LAGS) + 24)
