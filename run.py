"""End-to-end: load CDC overdose series -> backtest models -> forecast 12 months.

Usage:
    python run.py --data data/VSRR_overdose.csv --state US
Outputs metrics + charts to results/.
"""
from __future__ import annotations
import argparse, json, os
import numpy as np
import pandas as pd

from src.load import load_series
from src.forecast import MODELS, holt_winters, linreg_lags, seasonal_naive, drift
from src.backtest import rolling_backtest, skill_vs_baseline
from src.plots import plot_forecast, plot_backtest

RESULTS = "results"


def residual_interval(y, model_fn, h, m=12, z=1.28):
    """80% interval from one-step in-sample residual std, widened by sqrt(step)."""
    resid = []
    for o in range(m + 2, len(y)):
        pred = model_fn(y[:o], 1)[0]
        resid.append(y[o] - pred)
    sd = np.std(resid) if resid else np.std(np.diff(y))
    fc = model_fn(y, h)
    steps = np.sqrt(np.arange(1, h + 1))
    return fc, fc - z * sd * steps, fc + z * sd * steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/VSRR_overdose.csv")
    ap.add_argument("--state", default="US")
    ap.add_argument("--indicator", default="Number of Drug Overdose Deaths")
    ap.add_argument("--h", type=int, default=12)
    args = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)

    df = load_series(args.data, state=args.state, indicator=args.indicator)
    y = df["value"].to_numpy(dtype=float)
    dates = pd.to_datetime(df["date"])
    print(f"Loaded {len(y)} monthly points for {args.state}: "
          f"{dates.min():%Y-%m} to {dates.max():%Y-%m}")

    summary = rolling_backtest(y, h=args.h, min_train=36)
    skill = skill_vs_baseline(summary, baseline="seasonal_naive", metric="MAE")
    best = min(summary, key=lambda k: summary[k]["MAE"])
    print("\nBacktest (avg over folds):")
    for name in sorted(summary, key=lambda k: summary[k]["MAE"]):
        s = summary[name]
        print(f"  {name:15s} MAE {s['MAE']:8,.0f}  RMSE {s['RMSE']:8,.0f}  "
              f"MAPE {s['MAPE']:5.2f}%  skill {skill[name]:+5.1f}%")
    print(f"\nBest model: {best}")

    fc, lo, hi = residual_interval(y, MODELS[best], args.h)
    fdates = pd.date_range(dates.max(), periods=args.h + 1, freq="MS")[1:]

    plot_backtest(summary, f"{RESULTS}/backtest.png")
    plot_forecast(dates, y, fdates, fc, lo, hi,
                  f"US drug-overdose deaths (12-mo ending) — {args.h}-month forecast [{best}]",
                  f"{RESULTS}/forecast.png")

    out = {
        "state": args.state, "indicator": args.indicator,
        "n_points": int(len(y)), "date_start": str(dates.min().date()),
        "date_end": str(dates.max().date()), "horizon": args.h,
        "best_model": best, "backtest": summary,
        "skill_vs_seasonal_naive_pct": skill,
        "forecast": [{"date": str(d.date()), "point": float(p),
                      "lo80": float(l), "hi80": float(u)}
                     for d, p, l, u in zip(fdates, fc, lo, hi)],
        "last_actual": float(y[-1]),
    }
    with open(f"{RESULTS}/metrics.json", "w") as f:
        json.dump(out, f, indent=2)
    pd.DataFrame(out["forecast"]).to_csv(f"{RESULTS}/forecast.csv", index=False)
    print(f"\nWrote {RESULTS}/metrics.json, forecast.csv, forecast.png, backtest.png")


if __name__ == "__main__":
    main()
