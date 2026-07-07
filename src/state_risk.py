"""State-level early-warning screen: which jurisdictions' declines are stalling?

The national total is falling, but that can hide jurisdictions moving the other
way. For every state (plus DC and NYC, reported separately by VSRR) this ranks
recent trajectory so a program planner can see where to look first — the same
shape of question as flagging at-risk populations or high utilizers in service
data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import TOTAL

# 12-mo-ending change smaller than this (in %) is treated as flat, not a real move.
STALL_BAND_PCT = 1.0


def _recent_slope_pct(s: pd.Series, window: int = 6) -> float:
    """Average monthly change over the last `window` months, as % of the level."""
    tail = s.to_numpy(dtype=float)[-(window + 1):]
    slope = np.polyfit(np.arange(len(tail)), tail, 1)[0]
    return float(100 * slope / tail.mean())


def state_early_warning(tidy: pd.DataFrame, window: int = 6) -> pd.DataFrame:
    """One row per jurisdiction with trend stats and a status flag.

    status: "rising" | "stalling" | "declining", judged on the recent-slope
    of the 12-month-ending total (a `window`-month linear fit).
    """
    latest_date = tidy["date"].max()
    rows = []
    for state, sub in tidy[tidy["indicator"] == TOTAL].groupby("state"):
        if state == "US":
            continue
        s = (sub.dropna(subset=["deaths"])
                .drop_duplicates("date").set_index("date")["deaths"].sort_index())
        # need current data and enough history for YoY + slope
        if len(s) < 24 or s.index.max() != latest_date:
            continue

        latest, year_ago, peak = s.iloc[-1], s.iloc[-13], s.max()
        slope_pct = _recent_slope_pct(s, window)
        if slope_pct * window > STALL_BAND_PCT:
            status = "rising"
        elif slope_pct * window > -STALL_BAND_PCT:
            status = "stalling"
        else:
            status = "declining"

        rows.append({
            "state": state,
            "state_name": sub["state_name"].iloc[0],
            "latest_12mo_deaths": latest,
            "yoy_pct": 100 * (latest - year_ago) / year_ago,
            "pct_from_peak": 100 * (latest - peak) / peak,
            f"recent_{window}mo_slope_pct_per_mo": slope_pct,
            "status": status,
        })

    out = pd.DataFrame(rows).sort_values(
        f"recent_{window}mo_slope_pct_per_mo", ascending=False)
    return out.reset_index(drop=True)


def drug_breakdown(tidy: pd.DataFrame, state: str = "US") -> pd.DataFrame:
    """Peak-vs-latest summary per drug indicator (for intervention targeting)."""
    from .data import DRUG_INDICATORS, get_series
    rows = {}
    for label, indicator in DRUG_INDICATORS.items():
        s = get_series(tidy, state, indicator)
        if s.empty:
            continue
        latest, peak = s.iloc[-1], s.max()
        rows[label] = {
            "latest": latest,
            "latest_date": str(s.index[-1].date()),
            "peak": peak,
            "peak_date": str(s.idxmax().date()),
            "pct_from_peak": round(100 * (latest - peak) / peak, 1),
            "yoy_pct": round(100 * (latest - s.iloc[-13]) / s.iloc[-13], 1),
        }
    return pd.DataFrame(rows).T
