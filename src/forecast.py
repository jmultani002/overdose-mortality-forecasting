"""Forecasting models implemented from scratch with numpy (no sklearn/statsmodels).

Models:
  - seasonal_naive : y_hat[t+h] = y[t+h-m]           (baseline)
  - drift          : last value + average per-step change (baseline)
  - holt_winters   : additive level/trend/seasonality (Holt-Winters)
  - linreg_lags    : linear regression on lag features + month dummies (numpy lstsq)
"""
from __future__ import annotations
import numpy as np

M = 12  # monthly seasonality


# ---------------- baselines ----------------
def seasonal_naive(y: np.ndarray, h: int, m: int = M) -> np.ndarray:
    out = []
    hist = list(y)
    for i in range(h):
        out.append(hist[len(hist) - m + (i % m)] if len(hist) >= m else hist[-1])
    return np.array(out, dtype=float)


def drift(y: np.ndarray, h: int) -> np.ndarray:
    if len(y) < 2:
        return np.repeat(y[-1], h)
    step = (y[-1] - y[0]) / (len(y) - 1)
    return y[-1] + step * np.arange(1, h + 1)


# ---------------- Holt-Winters (additive) ----------------
def _hw_fit(y, alpha, beta, gamma, m=M):
    n = len(y)
    level = y[:m].mean()
    trend = (y[m:2 * m].mean() - y[:m].mean()) / m if n >= 2 * m else 0.0
    season = [y[i] - level for i in range(m)]
    fitted = np.zeros(n)
    for t in range(n):
        s = season[t % m]
        fitted[t] = level + trend + s
        prev_level = level
        level = alpha * (y[t] - s) + (1 - alpha) * (level + trend)
        trend = beta * (level - prev_level) + (1 - beta) * trend
        season[t % m] = gamma * (y[t] - level) + (1 - gamma) * s
    return level, trend, season, fitted


def holt_winters(y: np.ndarray, h: int, m: int = M,
                 grid=(0.1, 0.3, 0.5, 0.7, 0.9)):
    """Grid-search (alpha,beta,gamma) minimizing in-sample one-step SSE, then forecast h."""
    y = np.asarray(y, dtype=float)
    if len(y) < 2 * m:  # not enough for seasonality
        return drift(y, h)
    best, best_sse = None, np.inf
    for a in grid:
        for b in grid:
            for g in grid:
                _, _, _, fit = _hw_fit(y, a, b, g, m)
                sse = np.nansum((y[m:] - fit[m:]) ** 2)
                if sse < best_sse:
                    best_sse, best = sse, (a, b, g)
    a, b, g = best
    level, trend, season, _ = _hw_fit(y, a, b, g, m)
    fc = np.array([level + (i + 1) * trend + season[(len(y) + i) % m]
                   for i in range(h)])
    return fc


# ---------------- Linear regression on lag features ----------------
def _design(y, idx, m=M):
    """Row features for predicting y[idx] from history y[:idx]."""
    lag1 = y[idx - 1]
    lag12 = y[idx - m] if idx >= m else y[0]
    t = idx
    month = idx % m
    dummies = [1.0 if month == k else 0.0 for k in range(1, m)]  # drop 1 for intercept
    return [1.0, t, lag1, lag12] + dummies


def linreg_lags(y: np.ndarray, h: int, m: int = M):
    y = np.asarray(y, dtype=float)
    if len(y) <= m + 2:
        return drift(y, h)
    X, Y = [], []
    for idx in range(m, len(y)):
        X.append(_design(y, idx, m))
        Y.append(y[idx])
    X, Y = np.array(X), np.array(Y)
    beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
    hist = list(y)
    preds = []
    for i in range(h):
        idx = len(hist)
        row = np.array(_design(np.array(hist), idx, m))
        yhat = float(row @ beta)
        preds.append(yhat)
        hist.append(yhat)  # recursive
    return np.array(preds)


MODELS = {
    "seasonal_naive": seasonal_naive,
    "drift": drift,
    "holt_winters": holt_winters,
    "linreg_lags": linreg_lags,
}
