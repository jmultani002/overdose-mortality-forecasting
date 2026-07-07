"""Matplotlib charts for the overdose forecasting project."""
from __future__ import annotations
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_forecast(dates, y, fdates, fc, lo, hi, title, out_path):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(dates, y, color="#1f3b57", lw=1.8, label="History (12-mo ending)")
    ax.plot(fdates, fc, color="#c0392b", lw=2, label="Forecast")
    ax.fill_between(fdates, lo, hi, color="#c0392b", alpha=0.15, label="80% interval")
    ax.set_title(title, fontsize=13, weight="bold")
    ax.set_ylabel("Deaths (12-month ending)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_backtest(summary, out_path, metric="MAE"):
    names = list(summary.keys())
    vals = [summary[n][metric] for n in names]
    order = np.argsort(vals)
    names = [names[i] for i in order]
    vals = [vals[i] for i in order]
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = ["#27ae60" if n != "seasonal_naive" else "#7f8c8d" for n in names]
    ax.barh(names, vals, color=colors)
    ax.set_xlabel(f"Backtest {metric} (lower is better)")
    ax.set_title(f"Rolling-origin backtest — {metric} by model", weight="bold")
    for i, v in enumerate(vals):
        ax.text(v, i, f" {v:,.0f}", va="center")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
