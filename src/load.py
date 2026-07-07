"""Load and tidy the CDC VSRR Provisional Drug Overdose Death Counts dataset.

Source: CDC, "VSRR Provisional Drug Overdose Death Counts"
Download CSV: https://data.cdc.gov/NCHS/VSRR-Provisional-Drug-Overdose-Death-Counts/xkb8-kh2a
Place the CSV at data/VSRR_overdose.csv (see README).

The dataset reports 12-month-ending rolling counts by state, month, and indicator.
"""
from __future__ import annotations
import pandas as pd

MONTHS = {m: i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July",
     "August", "September", "October", "November", "December"], start=1)}


def _norm(cols):
    return {c: c.strip() for c in cols}


def load_series(path: str,
                state: str = "US",
                indicator: str = "Number of Drug Overdose Deaths") -> pd.DataFrame:
    """Return a tidy monthly series (columns: date, value) for one state+indicator.

    Uses the 12-month-ending rolling counts (the series the VSRR publishes).
    """
    df = pd.read_csv(path, dtype=str)
    df = df.rename(columns=_norm(df.columns))

    # tolerate minor header variants
    def col(*names):
        for n in names:
            if n in df.columns:
                return n
        raise KeyError(f"None of {names} in columns: {list(df.columns)}")

    c_state = col("State", "STATE")
    c_year = col("Year", "YEAR")
    c_month = col("Month", "MONTH")
    c_ind = col("Indicator", "INDICATOR")
    c_val = col("Data Value", "DataValue", "Data_Value")
    c_period = col("Period") if "Period" in df.columns else None

    sub = df[df[c_state] == state]
    sub = sub[sub[c_ind] == indicator]
    if c_period is not None:
        # keep the 12-month-ending rolling series
        sub = sub[sub[c_period].str.contains("12", na=False)]

    out = pd.DataFrame({
        "year": pd.to_numeric(sub[c_year], errors="coerce"),
        "month": sub[c_month].map(MONTHS),
        "value": pd.to_numeric(sub[c_val].str.replace(",", "", regex=False),
                               errors="coerce"),
    }).dropna()
    out["date"] = pd.to_datetime(dict(year=out.year.astype(int),
                                      month=out.month.astype(int), day=1))
    out = out[["date", "value"]].sort_values("date").reset_index(drop=True)
    out = out.drop_duplicates("date")
    return out


def list_options(path: str):
    """Print available states and indicators to help pick a series."""
    df = pd.read_csv(path, dtype=str).rename(columns=_norm(pd.read_csv(path, nrows=0).columns))
    print("States:", sorted(df["State"].dropna().unique())[:60])
    print("Indicators:", sorted(df["Indicator"].dropna().unique()))
