"""
Merge and clean AAPL Income Statement datasets for time-series analysis.
"""

import pandas as pd
import os

DATA_DIR = "/Users/aman/Desktop/FIN_4934_ML_in_Finance/Final Project/Income Statement Data"

file1 = os.path.join(DATA_DIR, "AAPL_Income_Statement_Timeseries.csv")
file2 = os.path.join(DATA_DIR, "comma-separated values.csv")

# Load
df1 = pd.read_csv(file1)
df2 = pd.read_csv(file2)
print(f"Dataset 1 rows: {len(df1)}  |  Dataset 2 rows: {len(df2)}")

# Combine
df = pd.concat([df1, df2], ignore_index=True)
print(f"Combined rows (before cleaning): {len(df)}")

# Rename Other_Income_Expense_Net → Other_Income
df.rename(columns={"Other_Income_Expense_Net": "Other_Income"}, inplace=True)

# Keep only the requested columns
KEEP_COLS = [
    "Fiscal_Quarter",
    "Quarter_End_Date",
    "Total_Net_Sales",
    "Total_Cost_of_Sales",
    "Total_Operating_Expenses",
    "Other_Income",
]
df = df[KEEP_COLS]

# Parse dates
df["Quarter_End_Date"] = pd.to_datetime(df["Quarter_End_Date"], errors="coerce")

# Clean: drop missing dates
df.dropna(subset=["Quarter_End_Date"], inplace=True)

# Clean: keep only rows with positive sales AND positive operating expenses
# (early filings with 0 in these fields are not useful for analysis)
df = df[(df["Total_Net_Sales"] > 0) & (df["Total_Operating_Expenses"] > 0)]

# Deduplicate by Quarter_End_Date (keep dataset 1 values = first occurrence)
df.drop_duplicates(subset=["Quarter_End_Date"], keep="first", inplace=True)

# Sort chronologically
df.sort_values("Quarter_End_Date", inplace=True)
df.reset_index(drop=True, inplace=True)

# Save
OUTPUT_FILE = os.path.join(DATA_DIR, "AAPL_Income_Merged_Clean.csv")
df.to_csv(OUTPUT_FILE, index=False)

print(f"\nCleaned rows: {len(df)}")
print(f"Date range : {df['Quarter_End_Date'].min().date()} → {df['Quarter_End_Date'].max().date()}")
print(f"Saved to   : {OUTPUT_FILE}\n")
print(df.to_string(index=False))
