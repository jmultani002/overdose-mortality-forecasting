# US Drug-Overdose Mortality — Forecasting & Trend Analysis

Forecasting monthly U.S. drug-overdose deaths from the **CDC VSRR Provisional Drug
Overdose Death Counts**, with forecasting models implemented **from scratch in numpy**
(no scikit-learn / statsmodels) and an honest, **regime-aware** evaluation.

## Key findings (12-month-ending counts, through Jan 2026)

- **Overdose deaths have fallen ~39% from their peak** — from **111,466** (peak, June 2023)
  to **67,895** (Jan 2026), and are down **14.4% year-over-year**. This is the largest
  sustained decline of the fentanyl era.
- **Fentanyl drove both the surge and the reversal:** synthetic opioids peaked at 77,695
  and are down **53%** to 36,825 (−22% YoY). **Heroin has all but disappeared (−88%)** as
  the market shifted to fentanyl. Meth (−32%) and cocaine (−37%) also fell from peak.
- **Forecasting at a turning point is genuinely hard.** For the same +12-month horizon the
  models disagree by ~23,000 deaths: a **local-trend model (Holt-Winters) continues the
  decline (~58k)**, while a **global-trend regression rebounds (~81k)** because it extrapolates
  the long 2015–2023 rise. The rebound is almost certainly an artifact — the honest
  takeaway is that **model choice must be regime-aware**, and a single point forecast here
  would be overconfident.

![Model disagreement](results/model_comparison.png)
![Drug-type breakdown](results/drug_breakdown.png)

## Method

- **Series:** CDC VSRR 12-month-ending rolling counts, by state and drug indicator, 2015–2026.
- **Models (all hand-implemented in `src/forecast.py`):**
  - `seasonal_naive` and `drift` — baselines
  - `holt_winters` — additive level/trend/seasonality, grid-searched smoothing params
  - `linreg_lags` — linear regression on lag-1, lag-12, time index, and month dummies (numpy `lstsq`), forecast recursively
- **Evaluation:** rolling-origin (expanding-window) backtest with a 12-month horizon,
  scored by MAE / RMSE / MAPE and **skill vs. the seasonal-naive baseline**. A separate
  **decline-era backtest** checks performance since the mid-2023 turning point.

## Results (US national, 12-month backtest)

| Model | MAE | MAPE | Skill vs. baseline |
|---|---:|---:|---:|
| linreg_lags | 5,994 | 6.85% | **+42.6%** |
| holt_winters | 6,333 | 7.25% | +39.3% |
| drift | 6,687 | 7.76% | +35.9% |
| seasonal_naive (baseline) | 10,438 | 11.72% | — |

Over the full history the trend-aware regression wins; but at the current turning point
its forecast is the least plausible — see `RESULTS.md` for the regime-aware discussion and
the full forecast range. California's series is best modeled by Holt-Winters (+57% skill).

## Usage

```bash
pip install -r requirements.txt
# 1) download the CDC CSV -> data/VSRR_overdose.csv (see "Data" below)
python run.py --data data/VSRR_overdose.csv --state US      # backtest + forecast + charts
python -m src.analysis                                       # model-comparison + drug breakdown
```

## Data

CDC, **VSRR Provisional Drug Overdose Death Counts**
(<https://data.cdc.gov/NCHS/VSRR-Provisional-Drug-Overdose-Death-Counts/xkb8-kh2a>).
Export as CSV to `data/VSRR_overdose.csv`. The raw file is **git-ignored** to keep the repo
light; only code and result artifacts are committed. Counts are **provisional** (recent
months are still being finalized), which widens near-term uncertainty.

## Repo layout

```
run.py               # end-to-end: load -> backtest -> forecast -> charts
src/load.py          # tidy the CDC VSRR csv into a monthly series
src/forecast.py      # seasonal-naive, drift, Holt-Winters, lag-regression (numpy)
src/backtest.py      # rolling-origin backtest + skill vs. baseline
src/analysis.py      # turning-point model comparison + drug-type breakdown
src/plots.py         # charts
results/             # metrics.json, forecast.csv, *.png (committed)
```

## Honest limitations

Provisional counts revise upward; the 12-month-ending series is smooth by construction
(autocorrelated), so backtest errors understate true monthly volatility; and no model
reliably calls a turning point — the value here is quantifying the uncertainty, not
pretending to resolve it.
