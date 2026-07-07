# Results

US national series, CDC VSRR 12-month-ending counts, Jan 2015 – Jan 2026 (133 months).

## Trend summary (12-month-ending, through Jan 2026)

| Drug type | Latest | Peak (date) | % from peak | YoY |
|---|---:|---:|---:|---:|
| **Total drug overdose** | 67,895 | 111,466 (Jun 2023) | −39% | −14.4% |
| Synthetic opioids (fentanyl) | 36,825 | 77,695 (2023) | −53% | −21.7% |
| Psychostimulants (meth) | 25,245 | 36,963 | −32% | −14.2% |
| Cocaine | 19,195 | 30,512 | −37% | −11.9% |
| Heroin | 1,963 | 16,168 | −88% | −28.6% |

Heroin's near-disappearance alongside fentanyl's rise reflects the well-documented
supply shift from heroin to illicitly-manufactured fentanyl.

## Backtest — rolling origin, 12-month horizon (full history)

| Model | MAE | RMSE | MAPE | Skill vs. baseline |
|---|---:|---:|---:|---:|
| linreg_lags | 5,994 | 7,222 | 6.85% | +42.6% |
| holt_winters | 6,333 | 7,288 | 7.25% | +39.3% |
| drift | 6,687 | 7,703 | 7.76% | +35.9% |
| seasonal_naive | 10,438 | 11,132 | 11.72% | — |

## The turning-point problem (why one number would mislead)

12-month-ahead forecasts from the current (declining) regime disagree sharply:

| Model | +12-month forecast | Direction |
|---|---:|---|
| holt_winters (local trend) | ~58,200 | continues decline |
| seasonal_naive | 67,900 | flat |
| drift | 69,700 | slight rise |
| linreg_lags (global trend) | ~81,100 | rebound |

The global-trend regression rebounds because it extrapolates the long 2015–2023 rise —
implausible given a clear 30-month decline. **Holt-Winters, which carries a *local* trend,
is the more defensible model here and projects continued decline.** The responsible
statement is a **range (~58k–70k)** with the caveat that no model reliably calls a reversal
and provisional counts revise upward.

## California

Best model: **Holt-Winters**, MAE 593, MAPE 6.15%, **+57.2% skill** vs. seasonal-naive —
a cleaner local-trend series than the national aggregate.

Artifacts: `results/metrics.json`, `results/forecast.csv`, `results/drug_summary.json`,
`results/forecast.png`, `results/backtest.png`, `results/model_comparison.png`,
`results/drug_breakdown.png`.
