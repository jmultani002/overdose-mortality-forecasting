# Results

CDC VSRR 12-month-ending counts, Jan 2015 – Jan 2026 (133 monthly points).
All backtests: rolling-origin CV, 12-month horizon, 25 folds, expanding window.

## Trend summary (US, through Jan 2026)

| Drug type | Latest | Peak (date) | % from peak | YoY |
|---|---:|---:|---:|---:|
| **Total drug overdose** | 67,895 | 111,466 (Jun 2023) | −39.1% | −14.4% |
| Synthetic opioids (fentanyl) | 36,825 | 77,695 (Jun 2023) | −52.6% | −21.7% |
| Psychostimulants (meth) | 25,245 | 36,963 (Aug 2023) | −31.7% | −14.2% |
| Cocaine | 19,195 | 30,512 (Aug 2023) | −37.1% | −11.9% |
| Heroin | 1,963 | 16,168 (Jun 2017) | −87.9% | −28.6% |

## Backtest — US national

| Model | MAE | RMSE | MAPE | Skill vs. baseline |
|---|---:|---:|---:|---:|
| holt_winters | 4,486 | 6,061 | 4.9% | +61.7% |
| ridge_lags | 5,174 | 7,198 | 5.6% | +55.8% |
| sarima | 6,434 | 8,512 | 7.2% | +45.1% |
| gradient_boosting | 7,166 | 9,784 | 8.1% | +38.8% |
| random_forest | 8,152 | 10,721 | 9.1% | +30.4% |
| seasonal_naive | 11,718 | 14,495 | 13.1% | — |

## Backtest — California

| Model | MAE | MAPE | Skill vs. baseline |
|---|---:|---:|---:|
| holt_winters | 559 | 5.7% | +63.4% |
| sarima | 620 | 6.4% | +59.4% |
| ridge_lags | 813 | 7.8% | +46.7% |
| gradient_boosting | 882 | 9.2% | +42.2% |
| random_forest | 1,045 | 10.9% | +31.5% |
| seasonal_naive | 1,524 | 15.8% | — |

CA latest (Jan 2026): 8,819 deaths, 12-month-ending.

## The turning-point problem

+12-month (Jan 2027) forecasts from the current declining regime:

| Model | +12-mo point | Behavior |
|---|---:|---|
| holt_winters | ~56,400 | continues decline (damped local trend) |
| sarima / ridge_lags | ~58,000–59,100 | continues decline, shallower |
| gradient_boosting | ~67,100 | flat — can't extrapolate below training range |
| random_forest | ~68,000 | flat — same tree limitation |
| seasonal_naive | 67,895 | flat by definition |

The trees' flat lines are a known, explainable failure mode (tree predictions
are averages of training targets, bounded by them), not a genuine "no further
decline" signal. The defensible planning statement is a **range of roughly
56,000–68,000** with the caveats that provisional counts revise upward and no
model reliably calls a reversal.

## Early-warning screen (jurisdiction trend, last 6 months)

16 of 53 reporting jurisdictions flagged (12 rising, 4 stalling). Largest
YoY increases among the flagged: New Mexico +22.7%, South Dakota +14.3%,
Colorado +11.3%, Arizona +10.8%. Full ranked table: `results/state_risk.csv`.
Small-count jurisdictions (SD, ND, AK, WY, VT) are volatile — treat flags as
prompts to investigate, not conclusions.

Artifacts: `results/metrics.json`, `forecast.csv`, `state_risk.csv`,
`drug_summary.json`, `forecast.png`, `backtest.png`, `model_comparison.png`,
`state_risk.png`, `drug_breakdown.png`.
