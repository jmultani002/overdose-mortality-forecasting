"""Load and tidy the CDC VSRR Provisional Drug Overdose Death Counts CSV.

Source: https://data.cdc.gov/NCHS/VSRR-Provisional-Drug-Overdose-Death-Counts/xkb8-kh2a
The dataset reports 12-month-ending rolling death counts by jurisdiction,
month, and drug indicator. Save the CSV export to data/VSRR_overdose.csv.
"""
from __future__ import annotations

import pandas as pd

MONTHS = {m: i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July",
     "August", "September", "October", "November", "December"], start=1)}

TOTAL = "Number of Drug Overdose Deaths"

# Friendly labels for the drug-specific indicators used in the breakdown.
DRUG_INDICATORS = {
    "Total drug overdose": TOTAL,
    "Synthetic opioids (fentanyl)": "Synthetic opioids, excl. methadone (T40.4)",
    "Psychostimulants (meth)": "Psychostimulants with abuse potential (T43.6)",
    "Cocaine": "Cocaine (T40.5)",
    "Heroin": "Heroin (T40.1)",
}


def load_tidy(path: str) -> pd.DataFrame:
    """Read the raw CDC CSV into a tidy frame: one row per (state, date, indicator).

    Columns: state, state_name, date, indicator, deaths.
    Keeps the 12-month-ending rolling counts (the series VSRR publishes).
    """
    raw = pd.read_csv(path, dtype=str)
    raw.columns = [c.strip() for c in raw.columns]
    raw = raw[raw["Period"].str.contains("12", na=False)]

    tidy = pd.DataFrame({
        "state": raw["State"],
        "state_name": raw["State Name"],
        "year": pd.to_numeric(raw["Year"], errors="coerce"),
        "month": raw["Month"].map(MONTHS),
        "indicator": raw["Indicator"],
        "deaths": pd.to_numeric(
            raw["Data Value"].str.replace(",", "", regex=False), errors="coerce"),
    }).dropna(subset=["year", "month"])

    tidy["date"] = pd.to_datetime(
        dict(year=tidy["year"].astype(int), month=tidy["month"].astype(int), day=1))
    return (tidy[["state", "state_name", "date", "indicator", "deaths"]]
            .sort_values(["state", "indicator", "date"])
            .reset_index(drop=True))


def get_series(tidy: pd.DataFrame, state: str = "US",
               indicator: str = TOTAL) -> pd.Series:
    """One jurisdiction + indicator as a monthly pd.Series with a DatetimeIndex."""
    sub = tidy[(tidy["state"] == state) & (tidy["indicator"] == indicator)]
    s = (sub.dropna(subset=["deaths"])
            .drop_duplicates("date")
            .set_index("date")["deaths"]
            .asfreq("MS"))
    s.name = f"{state} — {indicator}"
    return s.dropna()
