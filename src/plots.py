"""Matplotlib charts written to results/."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import pandas as pd

plt.rcParams.update({
    "figure.dpi": 150, "font.size": 9, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
})

_KFMT = mtick.FuncFormatter(lambda v, _: f"{v / 1000:,.0f}k")


def plot_forecast(y: pd.Series, fc: pd.DataFrame, model_name: str, path: str,
                  title: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(y.index, y, lw=1.4, color="#26547c", label="actual (12-mo-ending)")
    ax.plot(fc.index, fc["point"], lw=1.6, color="#c0392b", ls="--",
            label=f"{model_name} forecast")
    ax.fill_between(fc.index, fc["lo80"], fc["hi80"], color="#c0392b", alpha=0.15,
                    label="80% interval (backtest errors)")
    ax.yaxis.set_major_formatter(_KFMT)
    ax.set_title(title)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_backtest(metrics: pd.DataFrame, path: str) -> None:
    m = metrics.sort_values("MAE", ascending=True)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    bars = ax.barh(m.index, m["MAE"], color="#26547c")
    bars[list(m.index).index("seasonal_naive")].set_color("#9aa5b1")
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(_KFMT)
    ax.set_xlabel("MAE, 12-month rolling-origin backtest (lower is better)")
    ax.set_title("Backtest: mean absolute error by model")
    for i, (mae, skill) in enumerate(zip(m["MAE"], m["skill_vs_baseline_pct"])):
        note = "baseline" if m.index[i] == "seasonal_naive" else f"+{skill:.0f}% vs baseline"
        ax.text(mae, i, f"  {mae:,.0f}  ({note})", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_model_comparison(y: pd.Series, forecasts: dict[str, pd.DataFrame],
                          path: str, title: str) -> None:
    """All models' 12-month paths from today — the turning-point disagreement chart."""
    fig, ax = plt.subplots(figsize=(8, 4))
    recent = y.iloc[-48:]
    ax.plot(recent.index, recent, lw=1.6, color="#333", label="actual")
    for name, fc in forecasts.items():
        ax.plot(fc.index, fc["point"], lw=1.2, ls="--", label=name)
    ax.yaxis.set_major_formatter(_KFMT)
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_state_risk(risk: pd.DataFrame, path: str, top_n: int = 12) -> None:
    slope_col = [c for c in risk.columns if c.startswith("recent_")][0]
    top = risk.head(top_n).iloc[::-1]
    colors = top["status"].map(
        {"rising": "#c0392b", "stalling": "#e67e22", "declining": "#26547c"})
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.barh(top["state_name"], top[slope_col], color=list(colors))
    ax.axvline(0, color="#333", lw=0.8)
    ax.set_xlabel("recent 6-mo trend, % change per month (12-mo-ending total)")
    ax.set_title(f"Early-warning screen: {top_n} jurisdictions with the least-favorable recent trend")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_drug_breakdown(series: dict[str, pd.Series], path: str) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.4), sharex=True)
    for ax, (label, s) in zip(axes.flat, series.items()):
        ax.plot(s.index, s, lw=1.3, color="#26547c")
        peak_x = s.idxmax()
        ax.plot(peak_x, s.max(), "v", color="#c0392b", ms=5)
        ax.set_title(label, fontsize=9)
        ax.yaxis.set_major_formatter(_KFMT)
    for ax in axes.flat[len(series):]:
        ax.axis("off")
    fig.suptitle("US 12-month-ending overdose deaths by drug type (peak marked)", y=1.0)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
