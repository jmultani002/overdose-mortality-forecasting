"""Generate a CDC-VSRR-schema CSV for SMOKE-TESTING the pipeline only.
NOT real data. Real results require the CDC download (see README).
"""
import numpy as np, pandas as pd, os

MONTHS = ["January","February","March","April","May","June","July",
          "August","September","October","November","December"]

def main(out="data/_synthetic_cdc.csv", n_months=120, seed=7):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2015-01-01", periods=n_months, freq="MS")
    t = np.arange(n_months)
    trend = 40000 + 380*t - 0.9*(t-70)**2*(t>70)   # rise then plateau
    seasonal = 1500*np.sin(2*np.pi*(t%12)/12)
    noise = rng.normal(0, 600, n_months)
    vals = np.clip(trend + seasonal + noise, 1000, None).round().astype(int)
    rows = []
    for d, v in zip(dates, vals):
        rows.append(dict(State="US", Year=d.year, Month=MONTHS[d.month-1],
                         Period="12 month-ending",
                         Indicator="Number of Drug Overdose Deaths",
                         **{"Data Value": f"{v:,}"}))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out, len(rows), "rows")

if __name__ == "__main__":
    main()
