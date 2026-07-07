"""End-to-end analysis: load CDC VSRR -> backtest -> forecast -> early-warning screen.

Usage:
    python run.py --data data/VSRR_overdose.csv --state US
Writes metrics, tables, and charts to results/.
"""
from __future__ import annotations

import argparse
import json
import os

import pandas as pd

from src.data import DRUG_INDICATORS, TOTAL, get_series, load_tidy
from src.evaluate import forecast_with_intervals, rolling_origin_cv
from src.plots import (plot_backtest, plot_drug_breakdown, plot_forecast,
                       plot_model_comparison, plot_state_risk)
from src.state_risk import drug_breakdown, state_early_warning

HORIZON = 12


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/VSRR_overdose.csv")
    ap.add_argument("--state", default="US")
    args = ap.parse_args()
    os.makedirs("results", exist_ok=True)

    tidy = load_tidy(args.data)
    y = get_series(tidy, args.state, TOTAL)
    print(f"Loaded {len(y)} monthly points for {args.state}: "
          f"{y.index[0]:%Y-%m} to {y.index[-1]:%Y-%m}\n")

    # 1) honest model evaluation ------------------------------------------
    print(f"Rolling-origin backtest ({HORIZON}-month horizon)...")
    cv = rolling_origin_cv(y, horizon=HORIZON)
    metrics = cv["metrics"]
    with pd.option_context("display.float_format", "{:,.1f}".format):
        print(metrics.to_string(), "\n")
    best = metrics["MAE"].idxmin()
    print(f"Best model by backtest MAE: {best}\n")

    # 2) forecast with empirical intervals --------------------------------
    fc = forecast_with_intervals(y, best, cv["errors"][best], horizon=HORIZON)
    fc.to_csv("results/forecast.csv", index_label="date")
    plot_forecast(y, fc, best, "results/forecast.png",
                  f"{args.state} drug-overdose deaths, {HORIZON}-month forecast ({best})")

    # every model's path from today — the turning-point disagreement
    all_fc = {name: forecast_with_intervals(y, name, cv["errors"][name], HORIZON)
              for name in metrics.index}
    plot_model_comparison(y, all_fc, "results/model_comparison.png",
                          f"{args.state}: models disagree at the turning point")
    plot_backtest(metrics, "results/backtest.png")

    # 3) early-warning screen across jurisdictions -------------------------
    risk = state_early_warning(tidy)
    risk.to_csv("results/state_risk.csv", index=False)
    plot_state_risk(risk, "results/state_risk.png")
    n_flag = (risk["status"] != "declining").sum()
    print(f"Early-warning screen: {n_flag} of {len(risk)} jurisdictions flagged "
          f"rising/stalling (results/state_risk.csv)")
    cols = ["state_name", "latest_12mo_deaths", "yoy_pct", "status"]
    with pd.option_context("display.float_format", "{:,.1f}".format):
        print(risk.loc[risk["status"] != "declining", cols].to_string(index=False), "\n")

    # 4) drug-type breakdown (intervention targeting) ----------------------
    drugs = drug_breakdown(tidy, args.state)
    drugs.to_json("results/drug_summary.json", indent=2)
    with pd.option_context("display.float_format", "{:,.1f}".format):
        print(drugs.to_string(), "\n")
    plot_drug_breakdown(
        {label: get_series(tidy, args.state, ind)
         for label, ind in DRUG_INDICATORS.items()},
        "results/drug_breakdown.png")

    # 5) machine-readable summary ------------------------------------------
    summary = {
        "state": args.state,
        "series_end": str(y.index[-1].date()),
        "last_actual": float(y.iloc[-1]),
        "horizon": HORIZON,
        "best_model": best,
        "backtest": json.loads(metrics.to_json(orient="index")),
        "forecast_range_12mo": {
            "low": float(min(f["point"].iloc[-1] for f in all_fc.values())),
            "high": float(max(f["point"].iloc[-1] for f in all_fc.values())),
            "best_model_point": float(fc["point"].iloc[-1]),
        },
        "jurisdictions_flagged": int(n_flag),
    }
    with open("results/metrics.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("Wrote results/: metrics.json, forecast.csv, state_risk.csv, "
          "drug_summary.json + 5 charts")


if __name__ == "__main__":
    main()
