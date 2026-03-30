#!/usr/bin/env python3
"""
Extract Apple Inc. (AAPL) Quarterly Income Statement Data from SEC EDGAR XBRL API.

Retrieves quarters from FY2009 through FY2025 of:
  - Total Net Sales
  - Total Cost of Sales
  - Total Operating Expenses
  - Other Income/(Expense), Net

Handles both legacy (pre-ASC 606) and current XBRL concept names.
Uses period end-dates to reliably assign data to Apple fiscal quarters.
Outputs one CSV per quarter into: Final Project/Income Statement Data/
"""

import os
from datetime import datetime
import requests
import pandas as pd

# ─── Configuration ───────────────────────────────────────────────────────────
CIK = "0000320193"  # Apple Inc.
EDGAR_URL = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{CIK}.json"
HEADERS = {
    "User-Agent": "UF_FIN4934_Project aman@ufl.edu",
    "Accept-Encoding": "gzip, deflate",
}

# Apple fiscal years to extract (FY ends late September)
FY_START = 2009
FY_END   = 2025
FISCAL_YEARS = list(range(FY_START, FY_END + 1))

# XBRL concepts to try for each line item (first match wins per period).
# Multiple concepts cover accounting standard changes (ASC 606 adoption ~FY2018).
LINE_ITEMS = {
    "Total Net Sales": [
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "SalesRevenueNet",
    ],
    "Total Cost of Sales": [
        "CostOfGoodsAndServicesSold",
        "CostOfGoodsSold",
    ],
    "Total Operating Expenses": [
        "OperatingExpenses",
    ],
    "Other Income/(Expense) Net": [
        "NonoperatingIncomeExpense",
    ],
}

# Output directory (sibling of Data_extraction_code, under Final Project)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "Income Statement Data")


# ─── Apple Fiscal Calendar Helpers ───────────────────────────────────────────

def apple_fiscal_year(end_date: datetime) -> int:
    """
    Determine the Apple fiscal year from a period end-date.
    Apple's FY ends in late September / early October.
    A period ending in Oct–Dec belongs to FY+1 Q1, etc.
    """
    # Apple FY mapping: Oct starts next FY
    if end_date.month >= 10:
        return end_date.year + 1
    return end_date.year


def apple_fiscal_quarter(end_date: datetime) -> int:
    """
    Determine which Apple fiscal quarter a period-end date falls in.
    Apple FY Q1: Oct–Dec, Q2: Jan–Mar, Q3: Apr–Jun, Q4: Jul–Sep
    """
    month = end_date.month
    if month in (10, 11, 12):
        return 1
    elif month in (1, 2, 3):
        return 2
    elif month in (4, 5, 6):
        return 3
    else:  # 7, 8, 9
        return 4


# ─── Data Extraction ─────────────────────────────────────────────────────────

def fetch_company_facts() -> dict:
    """Download Apple's full XBRL company-facts JSON from EDGAR."""
    print("Fetching Apple company facts from SEC EDGAR …")
    resp = requests.get(EDGAR_URL, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    print(f"  ✓ Received {len(resp.content) / 1e6:.1f} MB of XBRL data.\n")
    return resp.json()


def _get_entries(facts: dict, concept: str) -> list[dict]:
    """Return XBRL entries for a us-gaap concept, or [] if not found."""
    try:
        return facts["facts"]["us-gaap"][concept]["units"]["USD"]
    except KeyError:
        print(f"  ⚠ Concept '{concept}' not found in XBRL data.")
        return []


def _duration_months(start: str, end: str) -> int | None:
    """Return approximate duration in months, or None on parse error."""
    try:
        d_start = datetime.strptime(start, "%Y-%m-%d")
        d_end = datetime.strptime(end, "%Y-%m-%d")
        return round((d_end - d_start).days / 30.4)
    except (ValueError, TypeError):
        return None


def _collect_all_periods(facts: dict, concepts: list[str]) -> dict:
    """
    Collect all period entries across multiple XBRL concepts.

    Returns:
      periods[(fy, duration_months)] = value

    where duration_months ∈ {3, 6, 9, 12}.
    Uses fiscal-year/quarter inferred from the period end-date.
    First concept to provide a (fy, duration) entry wins.
    """
    TARGET_DURATIONS = {3: (2, 4), 6: (5, 7), 9: (8, 10), 12: (11, 13)}
    periods: dict[tuple[int, int], int] = {}

    for concept in concepts:
        entries = _get_entries(facts, concept)
        for e in entries:
            form = e.get("form", "")
            if form not in ("10-Q", "10-K"):
                continue

            start = e.get("start", "")
            end_str = e.get("end", "")
            val = e.get("val")
            if not start or not end_str or val is None:
                continue

            months = _duration_months(start, end_str)
            if months is None:
                continue

            # Map to a standard bucket
            bucket = None
            for b, (lo, hi) in TARGET_DURATIONS.items():
                if lo <= months <= hi:
                    bucket = b
                    break
            if bucket is None:
                continue

            # Determine fiscal year from end-date
            try:
                end_date = datetime.strptime(end_str, "%Y-%m-%d")
            except ValueError:
                continue
            fy = apple_fiscal_year(end_date)

            if fy < FY_START or fy > FY_END:
                continue

            key = (fy, bucket)
            if key not in periods:
                periods[key] = val

    return periods


def _derive_quarters(periods: dict) -> dict:
    """
    Derive individual quarterly values from cumulative period data.

    Q1 = 3-month value
    Q2 = 6-month − Q1, or a direct 3-month Q2 if cumulative unavailable
    Q3 = 9-month − Q1 − Q2
    Q4 = 12-month − Q1 − Q2 − Q3

    Returns: {(fy, q): value_raw} for q ∈ {1,2,3,4}
    """
    quarterly: dict[tuple[int, int], int | float] = {}

    for fy in FISCAL_YEARS:
        v3  = periods.get((fy, 3))
        v6  = periods.get((fy, 6))
        v9  = periods.get((fy, 9))
        v12 = periods.get((fy, 12))

        # Q1
        if v3 is not None:
            quarterly[(fy, 1)] = v3

        # Q2 = 6mo − Q1
        if v6 is not None and (fy, 1) in quarterly:
            quarterly[(fy, 2)] = v6 - quarterly[(fy, 1)]

        # Q3 = 9mo − Q1 − Q2
        if v9 is not None and (fy, 1) in quarterly and (fy, 2) in quarterly:
            quarterly[(fy, 3)] = v9 - quarterly[(fy, 1)] - quarterly[(fy, 2)]

        # Q4 = 12mo − Q1 − Q2 − Q3
        if v12 is not None:
            q123 = sum(quarterly.get((fy, q), 0) for q in (1, 2, 3))
            if any((fy, q) in quarterly for q in (1, 2, 3)):
                quarterly[(fy, 4)] = v12 - q123
            else:
                # Only annual available; store as Q4-only (can't split)
                quarterly[(fy, 4)] = v12

    return quarterly


def build_quarterly_data(facts: dict) -> dict:
    """
    Build:  {FY: {Q: {line_item: value_in_millions}}}
    """
    data: dict[int, dict[int, dict[str, float]]] = {}

    for label, concepts in LINE_ITEMS.items():
        periods = _collect_all_periods(facts, concepts)
        quarterly = _derive_quarters(periods)

        for (fy, q), val in quarterly.items():
            data.setdefault(fy, {}).setdefault(q, {})
            data[fy][q][label] = val / 1_000_000  # → Millions

    return data


# ─── CSV Output ──────────────────────────────────────────────────────────────

def save_csvs(data: dict) -> list[dict]:
    """Write one CSV per quarter and return summary rows."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    line_items = list(LINE_ITEMS.keys())
    summary_rows = []

    for fy in sorted(data.keys()):
        for q in range(1, 5):
            qdata = data.get(fy, {}).get(q, {})
            if not qdata:
                continue  # Skip quarters with no data at all

            rows = []
            for item in line_items:
                rows.append({
                    "Line Item": item,
                    "Amount (Millions USD)": round(qdata.get(item, 0), 2),
                })
            df = pd.DataFrame(rows)

            fname = f"AAPL_FY{fy}_Q{q}.csv"
            fpath = os.path.join(OUTPUT_DIR, fname)
            df.to_csv(fpath, index=False)

            net_sales = qdata.get("Total Net Sales", 0)
            summary_rows.append({
                "Quarter": f"FY{fy} Q{q}",
                "Total Net Sales (M USD)": round(net_sales, 2),
            })
            print(f"  ✓ Saved {fname}")

    return summary_rows


# ─── Main ────────────────────────────────────────────────────────────────────
def main():
    facts = fetch_company_facts()
    data = build_quarterly_data(facts)
    summary = save_csvs(data)

    print("\n" + "=" * 55)
    print("  VALIDATION SUMMARY — Total Net Sales per Quarter")
    print("=" * 55)
    df_summary = pd.DataFrame(summary)
    print(df_summary.to_string(index=False))
    print("=" * 55)
    print(f"\n✅ {len(summary)} CSV files written to:\n   {OUTPUT_DIR}\n")


if __name__ == "__main__":
    main()
