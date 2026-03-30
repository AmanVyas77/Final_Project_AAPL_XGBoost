# Final Project: AAPL Revenue Forecasting with XGBoost

**Course:** FIN 4934 — Machine Learning in Finance
**Topic:** Time-Series Forecasting of Apple Inc. (AAPL) Financial Statements

## Overview

This project builds a machine learning pipeline to forecast Apple Inc.'s income statement figures using XGBoost. It covers data extraction from financial APIs, feature engineering from historical income statement data, model training, and multi-step forecasting with visualizations.

## Project Structure

```
Final_Project_AAPL_XGBoost/
├── data_extraction/
│   ├── extract_aapl_income.py       # Pull AAPL income statement data from API
│   ├── merge_income_data.py         # Merge and clean income statement tables
│   └── merge_income_timeseries.py   # Build a time-series panel from merged data
├── model/
│   └── xgboost_forecast.py          # XGBoost model training and forecasting
├── images/
│   ├── feature_importance.png       # XGBoost feature importance chart
│   ├── forecast_trend.png           # Initial forecast vs. actuals
│   ├── forecast_trend_pt_2.png      # Forecast iteration 2
│   └── forecast_trend_Part_3.png    # Final forecast with full horizon
├── data/                            # ⚠️ Not tracked by Git (see .gitignore)
│   ├── AAPL_Income_Merged_Clean.csv
│   └── AAPL_Income_Statement_Timeseries.csv
├── .gitignore
└── README.md
```

## Key Concepts Covered

- Financial data extraction and cleaning (income statement)
- Time-series feature engineering (lags, rolling statistics)
- XGBoost for tabular financial forecasting
- Feature importance analysis and model interpretability
- Multi-step ahead forecasting
- Visualization of forecast vs. actual trends

## Setup

### Requirements

```bash
pip install numpy pandas xgboost scikit-learn matplotlib seaborn
```

### Data

Run the extraction scripts in order to build the dataset:

```bash
python data_extraction/extract_aapl_income.py
python data_extraction/merge_income_data.py
python data_extraction/merge_income_timeseries.py
```

The processed data will be saved to the `data/` directory.

### Run

```bash
python model/xgboost_forecast.py
```

Output charts will be saved to the `images/` directory.

## Results

Key outputs include:
- Feature importance rankings for XGBoost model
- Forecast vs. actual AAPL income statement trends over multiple forecast horizons
- Multi-part iterative forecast refinement
