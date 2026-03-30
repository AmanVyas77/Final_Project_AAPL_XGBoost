#!/usr/bin/env python3
"""
Merge all quarterly AAPL income-statement CSVs into a single
time-series-ready CSV.

Covers FY2009 – FY2025 (~68 quarters).

Output layout (one row per quarter, sorted chronologically):

  Fiscal_Year, Fiscal_Quarter, Quarter_End_Date, Total_Net_Sales, ...
  2009, Q1, 2008-12-27, 11880.0, ...
  ...

The Quarter_End_Date column approximates the actual calendar date each
Apple fiscal quarter ended, making the file directly usable for
time-series modelling.
"""

import os
import glob
import re
import pandas as pd

# ─── Paths ───────────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "Income Statement Data")
OUTPUT_FILE = os.path.join(INPUT_DIR, "AAPL_Income_Statement_Timeseries.csv")

# Apple fiscal-quarter end dates (actual calendar dates from 10-Q/10-K filings)
# For years not listed here the merge script will leave the date blank.
QUARTER_END_DATES = {
    # FY2009 (ends Sep 2009)
    (2009, 1): "2008-12-27", (2009, 2): "2009-03-28",
    (2009, 3): "2009-06-27", (2009, 4): "2009-09-26",
    # FY2010
    (2010, 1): "2009-12-26", (2010, 2): "2010-03-27",
    (2010, 3): "2010-06-26", (2010, 4): "2010-09-25",
    # FY2011
    (2011, 1): "2010-12-25", (2011, 2): "2011-03-26",
    (2011, 3): "2011-06-25", (2011, 4): "2011-09-24",
    # FY2012
    (2012, 1): "2011-12-31", (2012, 2): "2012-03-31",
    (2012, 3): "2012-06-30", (2012, 4): "2012-09-29",
    # FY2013
    (2013, 1): "2012-12-29", (2013, 2): "2013-03-30",
    (2013, 3): "2013-06-29", (2013, 4): "2013-09-28",
    # FY2014
    (2014, 1): "2013-12-28", (2014, 2): "2014-03-29",
    (2014, 3): "2014-06-28", (2014, 4): "2014-09-27",
    # FY2015
    (2015, 1): "2014-12-27", (2015, 2): "2015-03-28",
    (2015, 3): "2015-06-27", (2015, 4): "2015-09-26",
    # FY2016
    (2016, 1): "2015-12-26", (2016, 2): "2016-03-26",
    (2016, 3): "2016-06-25", (2016, 4): "2016-09-24",
    # FY2017
    (2017, 1): "2016-12-31", (2017, 2): "2017-04-01",
    (2017, 3): "2017-07-01", (2017, 4): "2017-09-30",
    # FY2018
    (2018, 1): "2017-12-30", (2018, 2): "2018-03-31",
    (2018, 3): "2018-06-30", (2018, 4): "2018-09-29",
    # FY2019
    (2019, 1): "2018-12-29", (2019, 2): "2019-03-30",
    (2019, 3): "2019-06-29", (2019, 4): "2019-09-28",
    # FY2020
    (2020, 1): "2019-12-28", (2020, 2): "2020-03-28",
    (2020, 3): "2020-06-27", (2020, 4): "2020-09-26",
    # FY2021
    (2021, 1): "2020-12-26", (2021, 2): "2021-03-27",
    (2021, 3): "2021-06-26", (2021, 4): "2021-09-25",
    # FY2022
    (2022, 1): "2021-12-25", (2022, 2): "2022-03-26",
    (2022, 3): "2022-06-25", (2022, 4): "2022-10-01",
    # FY2023
    (2023, 1): "2022-12-31", (2023, 2): "2023-04-01",
    (2023, 3): "2023-07-01", (2023, 4): "2023-09-30",
    # FY2024
    (2024, 1): "2023-12-30", (2024, 2): "2024-03-30",
    (2024, 3): "2024-06-29", (2024, 4): "2024-09-28",
    # FY2025
    (2025, 1): "2024-12-28", (2025, 2): "2025-03-29",
    (2025, 3): "2025-06-28", (2025, 4): "2025-09-27",
}


def main():
    csv_files = sorted(glob.glob(os.path.join(INPUT_DIR, "AAPL_FY*_Q*.csv")))
    if not csv_files:
        raise FileNotFoundError(f"No quarterly CSVs found in {INPUT_DIR}")

    rows = []
    for fpath in csv_files:
        fname = os.path.basename(fpath)
        m = re.match(r"AAPL_FY(\d{4})_Q(\d)\.csv", fname)
        if not m:
            continue
        fy, q = int(m.group(1)), int(m.group(2))

        df = pd.read_csv(fpath)
        # Pivot: Line Item values become columns
        record = {
            "Fiscal_Year": fy,
            "Fiscal_Quarter": f"Q{q}",
            "Quarter_End_Date": QUARTER_END_DATES.get((fy, q), ""),
        }
        for _, row in df.iterrows():
            # Normalize column name: spaces/special chars → underscores
            col_name = (
                row["Line Item"]
                .replace(" ", "_")
                .replace("/", "_")
                .replace("(", "")
                .replace(")", "")
            )
            record[col_name] = row["Amount (Millions USD)"]
        rows.append(record)

    merged = pd.DataFrame(rows)
    # Sort chronologically by quarter-end date
    merged["Quarter_End_Date"] = pd.to_datetime(merged["Quarter_End_Date"])
    merged = merged.sort_values("Quarter_End_Date").reset_index(drop=True)

    merged.to_csv(OUTPUT_FILE, index=False)
    print(merged.to_string(index=False))
    print(f"\n✅ Merged time-series CSV saved to:\n   {OUTPUT_FILE}")
    print(f"   Shape: {merged.shape[0]} rows × {merged.shape[1]} columns\n")


if __name__ == "__main__":
    main()

