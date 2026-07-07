"""Extra analysis: turning-point model comparison + drug-type breakdown."""
from __future__ import annotations
import json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .load import load_series
from .forecast import MODELS

RESULTS = "results"
DRUGS = {
    "Total drug overdose": "Number of Drug Overdose Deaths",
    "Synthetic opioids (fentanyl)": "Synthetic opioids, excl. methadone (T40.4)",
    "Psychostimulants (meth)": "Psychostimulants with abuse potential (T43.6)",
    "Cocaine": "Cocaine (T40.5)",
    "Heroin": "Heroin (T40.1)",
}
COLORS = {"seasonal_naive": "#7f8c8d", "drift": "#e67e22",
          "holt_winters": "#2980b9", "linreg_lags": "#c0392b"}


def model_comparison(path, state="US", h=12, tail=36):
    d = load_series(path, state)
    y = d["value"].to_numpy(float)
    dates = pd.to_datetime(d["date"])
    fdates = pd.date_range(dates.max(), periods=h + 1, freq="MS")[1:]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(dates[-tail:], y[-tail:], color="#111", lw=2, label="History (12-mo ending)")
    ax.axvline(dates[int(d['value'].idxmax())], color="#999", ls="--", lw=1)
    ax.text(dates[int(d['value'].idxmax())], y.max(), " peak", color="#666", va="top")
    for name, fn in MODELS.items():
        fc = fn(y, h)
        ax.plot(fdates, fc, color=COLORS[name], lw=1.8, marker="o", ms=3,
                label=f"{name} (+12mo {fc[-1]:,.0f})")
    ax.set_title(f"{state}: model disagreement at a turning point ({h}-month forecast)",
                 weight="bold")
    ax.set_ylabel("Deaths (12-mo ending)")
    ax.grid(alpha=0.25); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(f"{RESULTS}/model_comparison.png", dpi=130)
    plt.close(fig)


def drug_breakdown(path, state="US"):
    summary = {}
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for label, ind in DRUGS.items():
        try:
            d = load_series(path, state, ind)
        except Exception:
            continue
        if len(d) < 13:
            continue
        y = d["value"].to_numpy(float)
        ax.plot(pd.to_datetime(d["date"]), y, lw=1.8, label=label)
        peak = float(y.max()); latest = float(y[-1]); yoy = float(y[-1] - y[-13])
        summary[label] = {
            "latest": latest, "latest_date": str(d["date"].iloc[-1].date()),
            "peak": peak, "peak_date": str(d["date"].iloc[int(d['value'].idxmax())].date()),
            "pct_from_peak": round(100 * (latest - peak) / peak, 1),
            "yoy_change": yoy, "yoy_pct": round(100 * yoy / y[-13], 1),
        }
    ax.set_title(f"{state}: overdose deaths by drug type (12-mo ending)", weight="bold")
    ax.set_ylabel("Deaths (12-mo ending)"); ax.grid(alpha=0.25); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(f"{RESULTS}/drug_breakdown.png", dpi=130)
    plt.close(fig)
    return summary


if __name__ == "__main__":
    os.makedirs(RESULTS, exist_ok=True)
    p = "data/VSRR_overdose.csv"
    model_comparison(p, "US")
    summ = drug_breakdown(p, "US")
    json.dump(summ, open(f"{RESULTS}/drug_summary.json", "w"), indent=2)
    print("=== Drug-type breakdown (US, 12-mo ending) ===")
    for k, v in summ.items():
        print(f"  {k:32s} latest {v['latest']:>8,.0f}  peak {v['peak']:>8,.0f} "
              f"({v['pct_from_peak']:+.0f}% from peak)  YoY {v['yoy_pct']:+.1f}%")
