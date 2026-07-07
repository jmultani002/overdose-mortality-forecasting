# Forecasting U.S. Drug-Overdose Mortality for Public-Health Planning

I built this project to answer the kinds of questions a public behavioral-health
agency actually has to plan around: **how many overdose deaths should we expect
next year, which jurisdictions need attention now, and which substances are
driving the trend?** It uses the CDC's [VSRR Provisional Drug Overdose Death
Counts](https://data.cdc.gov/NCHS/VSRR-Provisional-Drug-Overdose-Death-Counts/xkb8-kh2a)
(monthly, by state and drug type, 2015–2026) with a standard Python stack:
**pandas, scikit-learn, statsmodels, matplotlib**.

Three deliverables, mirroring how forecasting supports program decisions:

1. **A 12-month mortality forecast** with honest uncertainty (backtested,
   with empirical prediction intervals) — the "how much should we plan for" number.
2. **An early-warning screen across all 53 reporting jurisdictions** — which
   states' declines are stalling or reversing, the same shape of question as
   flagging at-risk populations in service-utilization data.
3. **A drug-type breakdown** (fentanyl, meth, cocaine, heroin) — where
   prevention and treatment resources should point.

## Key findings (12-month-ending counts, through Jan 2026)

- **The national decline is real and large: −39% from the June-2023 peak**
  (111,466 → 67,895), and −14.4% year-over-year. Fentanyl drove both the surge
  and the reversal (−53% from peak); heroin has nearly disappeared (−88%) as the
  market shifted to fentanyl; meth (−32%) and cocaine (−37%) also fell.
- **But 16 of 53 jurisdictions are moving the wrong way.** The early-warning
  screen flags 12 rising (incl. New Mexico +22.7% YoY, Colorado +11.3%, Arizona
  +10.8%) and 4 stalling. A national average hides exactly the places a planner
  needs to see.
- **Model choice matters at a turning point.** For the same 12-month horizon the
  six models span **~56,400 to ~68,000 deaths**. The tree ensembles (random
  forest, gradient boosting) go flat — trees can't predict values outside the
  range they trained on, so they can't follow a new decline. The damped-trend
  Holt-Winters model, which tracks the *local* trend, both wins the backtest and
  produces the most plausible path. The responsible deliverable is the **range,
  not a single point**.

![Forecast](results/forecast.png)
![Early-warning screen](results/state_risk.png)

## Method

- **Data prep** (`src/data.py`): tidy the raw CDC CSV into (state, month,
  indicator) with pandas; use the published 12-month-ending rolling counts.
- **Models** (`src/models.py`), all behind one interface so the backtest treats
  them identically:
  - `seasonal_naive` — same month last year; the baseline every model must beat
  - `holt_winters` — additive, damped-trend exponential smoothing (statsmodels)
  - `sarima` — SARIMA(1,1,1)(0,1,1)₁₂ (statsmodels)
  - `ridge_lags`, `random_forest`, `gradient_boosting` — scikit-learn regressors
    on lag/seasonal features (lags 1–12, rolling mean, month dummies, time
    index), forecasting recursively
- **Validation** (`src/evaluate.py`): **rolling-origin cross-validation** — an
  expanding training window with a 12-month test horizon, 25 folds. A random
  train/test split would leak the future, so this is the honest design. Scored
  by MAE/RMSE/MAPE and **skill vs. the seasonal-naive baseline**.
- **Intervals**: 80% prediction intervals from the empirical quantiles of each
  model's own backtest errors at each horizon step — no distributional
  assumptions.

## Backtest results (US national, 12-month horizon, 25 folds)

| Model | MAE | MAPE | Skill vs. baseline |
|---|---:|---:|---:|
| **holt_winters** | **4,486** | **4.9%** | **+61.7%** |
| ridge_lags | 5,174 | 5.6% | +55.8% |
| sarima | 6,434 | 7.2% | +45.1% |
| gradient_boosting | 7,166 | 8.1% | +38.8% |
| random_forest | 8,152 | 9.1% | +30.4% |
| seasonal_naive | 11,718 | 13.1% | — |

The ranking itself is a finding: the linear models that can extrapolate a trend
(Holt-Winters, ridge on a time index) beat the more flexible tree ensembles,
because the series' dominant feature is a sustained trend, not complex
interactions. California shows the same pattern (Holt-Winters MAE 559, +63%
skill). Full tables in [RESULTS.md](RESULTS.md).

![Model disagreement](results/model_comparison.png)
![Drug breakdown](results/drug_breakdown.png)

## Usage

```bash
pip install -r requirements.txt
# download the CDC CSV export to data/VSRR_overdose.csv (link above)
python run.py --data data/VSRR_overdose.csv --state US   # or --state CA
```

Outputs to `results/`: `metrics.json`, `forecast.csv`, `state_risk.csv`,
`drug_summary.json`, and five charts.

## Limitations I'd flag before anyone used this for planning

- **Counts are provisional** — recent months revise upward, so the latest
  points (and any decline they show) are slightly understated.
- **The 12-month-ending series is smooth by construction**, which flatters
  error metrics; monthly volatility is higher than the MAPEs suggest.
- **No model reliably calls a turning point.** The value of the model-comparison
  chart is quantifying that uncertainty, not resolving it.
- **Small jurisdictions are noisy** — South Dakota tops the early-warning list
  on 96 annual deaths, where a handful of cases moves the trend. Flags there
  are "look closer," not conclusions.
