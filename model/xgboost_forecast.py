"""
AAPL Income Statement — Multivariate XGBoost Time-Series Forecasting
=====================================================================
Predicts all four financial metrics for 2025-Q4 using walk-forward
validation with XGBRegressor and recursive out-of-sample projection.

KEY DESIGN CHOICES (refactored):
  • Targets are first-differenced (Δy) when ADF shows non-stationarity.
  • NaN handling is per-target — missing values in one metric do NOT
    cause valid rows for other metrics to be dropped.
  • Training set includes all data through 2025-Q3; 2025-Q4 is holdout.

Outputs:
  1. Console summary — walk-forward RMSE / MAE per target, 2025-Q4 predictions
  2. Predicted vs Actual bar chart (2025-Q4)
  3. Feature-importance bar chart
"""

# ────────────────────────────────────────────────────────────────────
# 0. Imports
# ────────────────────────────────────────────────────────────────────
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from xgboost import XGBRegressor
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error
from statsmodels.tsa.stattools import adfuller

warnings.filterwarnings("ignore")

# ────────────────────────────────────────────────────────────────────
# 1. Load & prepare data
# ────────────────────────────────────────────────────────────────────
DATA_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(DATA_DIR, "AAPL_Income_Merged_Clean.csv")

df = pd.read_csv(DATA_FILE, parse_dates=["Quarter_End_Date"])
df.sort_values("Quarter_End_Date", inplace=True)
df.reset_index(drop=True, inplace=True)

# Map quarter labels to integers
QUARTER_MAP = {"Q1": 1, "Q2": 2, "Q3": 3, "Q4": 4}
qnum = df["Fiscal_Quarter"].map(QUARTER_MAP)
df["Quarter_Num"] = qnum             # kept for holdout-mask logic
df["Year"] = df["Quarter_End_Date"].dt.year

# One-hot quarter encoding
df["is_Q1"] = (qnum == 1).astype(int)
df["is_Q2"] = (qnum == 2).astype(int)
df["is_Q3"] = (qnum == 3).astype(int)
df["is_Q4"] = (qnum == 4).astype(int)

# Cyclical quarter encoding
df["quarter_sin"] = np.sin(2 * np.pi * qnum / 4)
df["quarter_cos"] = np.cos(2 * np.pi * qnum / 4)

# Target columns we will forecast
TARGETS = [
    "Total_Net_Sales",
    "Total_Cost_of_Sales",
    "Total_Operating_Expenses",
    "Other_Income",
]

print("=" * 72)
print("AAPL INCOME STATEMENT — XGBOOST TIME-SERIES FORECAST")
print("=" * 72)
print(f"Rows loaded       : {len(df)}")
print(f"Date range         : {df['Quarter_End_Date'].iloc[0].date()} → "
      f"{df['Quarter_End_Date'].iloc[-1].date()}")
print(f"Targets            : {TARGETS}\n")

# ────────────────────────────────────────────────────────────────────
# 2. Stationarity check (ADF test on each target)
# ────────────────────────────────────────────────────────────────────
print("─" * 72)
print("STATIONARITY CHECK (Augmented Dickey-Fuller)")
print("─" * 72)

needs_diff = {}
for col in TARGETS:
    stat, pval, *_ = adfuller(df[col].dropna(), autolag="AIC")
    stationary = pval < 0.05
    needs_diff[col] = not stationary
    label = "Stationary" if stationary else "NON-stationary → will difference"
    print(f"  {col:30s}  ADF p={pval:.4f}  {label}")

# Create first-difference columns for every target
for col in TARGETS:
    df[f"{col}_diff"] = df[col].diff()

print()

# ────────────────────────────────────────────────────────────────────
# 3. Feature engineering (computed on RAW levels)
# ────────────────────────────────────────────────────────────────────
LAG_PERIODS = [1, 2, 3, 4, 8]
ROLL_WINDOW = 4

for col in TARGETS:
    # Lag features (on levels)
    for lag in LAG_PERIODS:
        df[f"{col}_lag{lag}"] = df[col].shift(lag)

    # Rolling statistics (on levels)
    df[f"{col}_roll4_mean"] = df[col].rolling(ROLL_WINDOW).mean()
    df[f"{col}_roll4_std"]  = df[col].rolling(ROLL_WINDOW).std()
    df[f"{col}_roll8_mean"] = df[col].rolling(8).mean()

    # Year-over-year % change
    df[f"{col}_yoy_pct"] = df[col].pct_change(periods=4)

    # Seasonal difference (absolute YoY change)
    df[f"{col}_seas_diff"] = df[col] - df[col].shift(4)

    # Quarter-over-quarter growth
    df[f"{col}_qoq_pct"] = df[col].pct_change(periods=1)

# Replace inf/-inf from pct_change (division by zero in Other_Income etc.)
df.replace([np.inf, -np.inf], np.nan, inplace=True)

# *** NO global dropna() *** — NaN handling is per-target below

print(f"Rows after feature engineering: {len(df)}")
print(f"Total columns                 : {df.shape[1]}\n")

# ────────────────────────────────────────────────────────────────────
# 4. Define feature columns & per-target valid masks
# ────────────────────────────────────────────────────────────────────
EXCLUDE = (
    {"Fiscal_Quarter", "Quarter_End_Date", "Quarter_Num"}   # Quarter_Num replaced by dummies
    | set(TARGETS)
    | {f"{c}_diff" for c in TARGETS}
)
FEATURE_COLS = [c for c in df.columns if c not in EXCLUDE]

# Reduced feature set for Total_Net_Sales: only its own lags/stats + calendar
SALES_FEATURE_COLS = [
    c for c in FEATURE_COLS
    if c.startswith("Total_Net_Sales_")
    or c in ("Year", "is_Q1", "is_Q2", "is_Q3", "is_Q4",
             "quarter_sin", "quarter_cos")
]

print(f"Shared feature columns  : {len(FEATURE_COLS)}")
print(f"Sales feature columns   : {len(SALES_FEATURE_COLS)}")
print()
print(f"Shared features ({len(FEATURE_COLS)}):")
for i, c in enumerate(FEATURE_COLS, 1):
    print(f"  {i:2d}. {c}")
print(f"\nSales-specific features ({len(SALES_FEATURE_COLS)}):")
for i, c in enumerate(SALES_FEATURE_COLS, 1):
    print(f"  {i:2d}. {c}")
print()


# For each target, determine which column to predict, which feature
# set to use, and which rows are valid (non-NaN in features + target).
per_target = {}
print("─" * 72)
print("PER-TARGET CONFIGURATION")
print("─" * 72)
for col in TARGETS:
    tcol  = f"{col}_diff" if needs_diff[col] else col
    fcols = SALES_FEATURE_COLS if col == "Total_Net_Sales" else FEATURE_COLS
    mask  = df[fcols + [tcol]].notna().all(axis=1)
    per_target[col] = {"target_col": tcol, "valid_mask": mask, "feature_cols": fcols}
    print(f"  {col:30s}  target={tcol:35s}  features={len(fcols):3d}  valid={mask.sum()}")
print()

# ────────────────────────────────────────────────────────────────────
# 5. Train / hold-out split
#    Training = everything up to 2025-Q3
#    Hold-out = 2025-Q4
# ────────────────────────────────────────────────────────────────────
holdout_mask = (
    (df["Quarter_End_Date"].dt.year == 2025)
    & (df["Quarter_Num"] == 4)
)
train_global = df[~holdout_mask].copy()
test_df      = df[holdout_mask].copy()

print(f"Training rows (global): {len(train_global)}")
print(f"Hold-out rows         : {len(test_df)}  (2025-Q4)")
print()

# ────────────────────────────────────────────────────────────────────
# 6. Hyperparameter tuning (per-target, TimeSeriesSplit)
# ────────────────────────────────────────────────────────────────────
PARAM_GRID = {
    "n_estimators":  [200, 400, 600],
    "max_depth":     [3, 5, 7],
    "learning_rate": [0.01, 0.05, 0.1],
    "colsample_bytree": [0.7, 0.8, 1.0],
}

SALES_PARAM_GRID = {
    "n_estimators":  [400, 600, 800, 1000],
    "max_depth":     [3, 4, 5, 6],
    "learning_rate": [0.01, 0.03, 0.05, 0.08],
    "subsample":     [0.8, 1.0],
    "colsample_bytree": [0.7, 0.8, 1.0],
    "reg_alpha":     [0, 0.1],
    "reg_lambda":    [1, 3],
    "min_child_weight": [5, 10],
    "gamma":         [0.1, 0.2, 0.5],
}

EARLY_STOP_ROUNDS = 50

tscv = TimeSeriesSplit(n_splits=5)

best_models = {}
wf_scores   = {}

print("─" * 72)
print("HYPERPARAMETER TUNING  (TimeSeriesSplit CV, 5 splits + early stopping)")
print("─" * 72)

for target in TARGETS:
    info  = per_target[target]
    fcols = info["feature_cols"]
    # Per-target: intersect valid mask with training mask
    train_mask = info["valid_mask"] & ~holdout_mask
    X_t = df.loc[train_mask, fcols].values
    y_t = df.loc[train_mask, info["target_col"]].values

    grid = SALES_PARAM_GRID if target == "Total_Net_Sales" else PARAM_GRID

    # Phase 1: GridSearchCV to find best hyperparameters
    base = XGBRegressor(
        objective="reg:squarederror",
        random_state=42,
        verbosity=0,
        tree_method="hist",
    )

    gs = GridSearchCV(
        base,
        grid,
        cv=tscv,
        scoring="neg_mean_squared_error",
        n_jobs=-1,
        verbose=0,
    )
    gs.fit(X_t, y_t)

    cv_rmse = np.sqrt(-gs.best_score_)
    wf_scores[target] = cv_rmse

    # Phase 2: Find optimal iteration count via early stopping (80/20)
    split = int(len(X_t) * 0.8)
    X_fit, X_eval = X_t[:split], X_t[split:]
    y_fit, y_eval = y_t[:split], y_t[split:]

    es_model = XGBRegressor(
        **gs.best_params_,
        objective="reg:squarederror",
        random_state=42,
        verbosity=0,
        tree_method="hist",
        early_stopping_rounds=EARLY_STOP_ROUNDS,
    )
    es_model.fit(X_fit, y_fit,
                 eval_set=[(X_eval, y_eval)],
                 verbose=False)
    optimal_iters = es_model.best_iteration

    # Phase 3: Production fit — retrain on 100% data with optimal iters
    prod_params = {**gs.best_params_, "n_estimators": optimal_iters}
    final_model = XGBRegressor(
        **prod_params,
        objective="reg:squarederror",
        random_state=42,
        verbosity=0,
        tree_method="hist",
    )
    final_model.fit(X_t, y_t)

    best_models[target] = final_model

    print(f"\n  Target: {target}  (features={len(fcols)}, train rows={len(X_t)})")
    print(f"    Best params    : {gs.best_params_}")
    print(f"    CV RMSE        : {cv_rmse:,.2f}")
    print(f"    Early stop iter: {optimal_iters}  →  prod fit on {len(X_t)} rows")

print()

# ────────────────────────────────────────────────────────────────────
# 7. Walk-forward evaluation (last 20 qtrs, per-target valid rows)
# ────────────────────────────────────────────────────────────────────
print("─" * 72)
print("WALK-FORWARD VALIDATION  (last 20 quarters)")
print("─" * 72)

WF_WINDOW = 20
wf_results = {t: {"actual": [], "pred": []} for t in TARGETS}

for target in TARGETS:
    info  = per_target[target]
    fcols = info["feature_cols"]
    # Get the chronological indices of valid training rows for this target
    valid_train_idx = df.index[info["valid_mask"] & ~holdout_mask].tolist()

    n_valid = len(valid_train_idx)
    wf_start = max(0, n_valid - WF_WINDOW)

    for i in range(wf_start, n_valid):
        train_idx = valid_train_idx[:i]
        test_idx  = valid_train_idx[i]

        if len(train_idx) < 20:
            continue

        X_wf_tr = df.loc[train_idx, fcols].values
        y_wf_tr = df.loc[train_idx, info["target_col"]].values
        X_wf_te = df.loc[[test_idx], fcols].values

        # Phase 2: find optimal iteration via early stopping on 80/20
        best_params = best_models[target].get_params()
        best_params["verbosity"] = 0
        best_params["early_stopping_rounds"] = EARLY_STOP_ROUNDS
        wf_split = int(len(X_wf_tr) * 0.8)
        es_mdl = XGBRegressor(**best_params)
        es_mdl.fit(X_wf_tr[:wf_split], y_wf_tr[:wf_split],
                   eval_set=[(X_wf_tr[wf_split:], y_wf_tr[wf_split:])],
                   verbose=False)
        wf_opt_iters = es_mdl.best_iteration

        # Phase 3: retrain on 100% of walk-forward slice
        best_params.pop("early_stopping_rounds", None)
        best_params["n_estimators"] = wf_opt_iters
        mdl = XGBRegressor(**best_params)
        mdl.fit(X_wf_tr, y_wf_tr)
        y_wf_pred = mdl.predict(X_wf_te)[0]

        # Actual value on differenced scale
        y_wf_actual = df.loc[test_idx, info["target_col"]]

        wf_results[target]["actual"].append(y_wf_actual)
        wf_results[target]["pred"].append(y_wf_pred)

for target in TARGETS:
    act = np.array(wf_results[target]["actual"])
    prd = np.array(wf_results[target]["pred"])
    if len(act) > 0:
        rmse = np.sqrt(mean_squared_error(act, prd))
        mae  = mean_absolute_error(act, prd)
        print(f"  {target:30s}  RMSE={rmse:>10,.2f}   MAE={mae:>10,.2f}  "
              f"(WF steps={len(act)})")
    else:
        print(f"  {target:30s}  No valid walk-forward steps")

print()

# ────────────────────────────────────────────────────────────────────
# 8. Generate 2025-Q4 predictions (inverse-transform Δy → level)
#    For Total_Net_Sales: blend direct model with a secondary model
#    that predicts the YoY seasonal difference.
# ────────────────────────────────────────────────────────────────────
print("─" * 72)
print("2025-Q4 PREDICTIONS  vs  ACTUAL")
print("─" * 72)

# --- Secondary sales ensemble model on seas_diff ---
sales_target = "Total_Net_Sales"
sales_info   = per_target[sales_target]
sales_fcols  = sales_info["feature_cols"]
sales_train_mask = sales_info["valid_mask"] & ~holdout_mask

X_s = df.loc[sales_train_mask, sales_fcols].values
y_s_seas = df.loc[sales_train_mask, f"{sales_target}_seas_diff"].values

# Phase 1: GridSearchCV for seasonal-diff params
diff_base = XGBRegressor(
    objective="reg:squarederror", random_state=42,
    verbosity=0, tree_method="hist",
)
diff_gs = GridSearchCV(
    diff_base, SALES_PARAM_GRID, cv=tscv,
    scoring="neg_mean_squared_error", n_jobs=-1, verbose=0,
)
diff_gs.fit(X_s, y_s_seas)

# Phase 2: Find optimal iteration via early stopping
diff_split = int(len(X_s) * 0.8)
diff_es = XGBRegressor(
    **diff_gs.best_params_,
    objective="reg:squarederror", random_state=42,
    verbosity=0, tree_method="hist",
    early_stopping_rounds=EARLY_STOP_ROUNDS,
)
diff_es.fit(X_s[:diff_split], y_s_seas[:diff_split],
            eval_set=[(X_s[diff_split:], y_s_seas[diff_split:])],
            verbose=False)
diff_opt_iters = diff_es.best_iteration

# Phase 3: Production fit on 100% data
diff_prod_params = {**diff_gs.best_params_, "n_estimators": diff_opt_iters}
diff_final = XGBRegressor(
    **diff_prod_params,
    objective="reg:squarederror", random_state=42,
    verbosity=0, tree_method="hist",
)
diff_final.fit(X_s, y_s_seas)

# Seasonal-diff prediction for sales
X_test_sales = test_df[sales_fcols].values
pred_seas_diff = diff_final.predict(X_test_sales)[0]
sales_lag4_val = test_df[f"{sales_target}_lag4"].values[0]
sales_pred_from_seas = sales_lag4_val + pred_seas_diff

# Direct (first-diff) prediction for sales
sales_pred_diff = best_models[sales_target].predict(X_test_sales)[0]
# Inverse-transform: level = previous level + Δy
sales_prev = train_global[sales_target].values[-1]  # 2025-Q3
sales_pred_direct = sales_prev + sales_pred_diff

# Blend 50/50
sales_pred_blended = 0.5 * sales_pred_direct + 0.5 * sales_pred_from_seas

print(f"\n  {sales_target} — ensemble breakdown:")
print(f"    Direct (Δy→level) model : {sales_pred_direct:>12,.1f}")
print(f"    Seas-diff model         : {sales_pred_from_seas:>12,.1f}")
print(f"    Blended (50/50)         : {sales_pred_blended:>12,.1f}")

# --- All targets ---
predictions = {}
for target in TARGETS:
    if target == sales_target:
        pred_level = sales_pred_blended
    else:
        info  = per_target[target]
        fcols = info["feature_cols"]
        X_t_test = test_df[fcols].values
        pred_raw = best_models[target].predict(X_t_test)[0]

        if needs_diff[target]:
            # Inverse-transform: y_hat = y[t-1] + Δy_hat
            prev_level = train_global[target].values[-1]  # 2025-Q3
            pred_level = prev_level + pred_raw
        else:
            pred_level = pred_raw

    actual = test_df[target].values[0]
    pct_err = (pred_level - actual) / actual * 100
    predictions[target] = pred_level
    print(f"  {target:30s}  Predicted: {pred_level:>12,.1f}   "
          f"Actual: {actual:>12,.1f}   Error: {pct_err:+.2f}%")

print()

# ────────────────────────────────────────────────────────────────────
# 8b. Derive bottom-line income from the four forecasted components
#     The dataset has no income-tax-provision line, so Net Income is
#     DERIVED, not directly modeled:
#       1. Pretax Income = Net Sales - Cost of Sales - Op Ex + Other Income
#       2. Net Income    = Pretax Income x (1 - effective tax rate)
#     The effective tax rate is NOT forecasted by XGBoost — it is the
#     trailing 3-quarter average Apple actually reported (FY25 Q1-Q3:
#     14.7%, 15.5%, 16.4%, per 10-Q filings), used as a known/assumed
#     input. This mirrors how effective tax rate is typically treated
#     as an exogenous assumption in bottom-up equity-research models,
#     since it is driven by discrete items (foreign mix, credits, one-
#     time charges) rather than the revenue/cost dynamics XGBoost is
#     built to capture.
# ────────────────────────────────────────────────────────────────────
TRAILING_TAX_RATES = [0.147, 0.155, 0.164]   # AAPL FY25 Q1, Q2, Q3 (10-Q filings)
ASSUMED_TAX_RATE = sum(TRAILING_TAX_RATES) / len(TRAILING_TAX_RATES)
ACTUAL_NET_INCOME_Q4_2025 = 27_466.0          # AAPL FY25 Q4 10-Q, reported

pred_pretax_income = (
    predictions["Total_Net_Sales"]
    - predictions["Total_Cost_of_Sales"]
    - predictions["Total_Operating_Expenses"]
    + predictions["Other_Income"]
)
actual_pretax_income = (
    test_df["Total_Net_Sales"].values[0]
    - test_df["Total_Cost_of_Sales"].values[0]
    - test_df["Total_Operating_Expenses"].values[0]
    + test_df["Other_Income"].values[0]
)
pred_net_income = pred_pretax_income * (1 - ASSUMED_TAX_RATE)

pretax_err_pct = (pred_pretax_income - actual_pretax_income) / actual_pretax_income * 100
ni_err_pct = (pred_net_income - ACTUAL_NET_INCOME_Q4_2025) / ACTUAL_NET_INCOME_Q4_2025 * 100

print("─" * 72)
print("DERIVED BOTTOM LINE  (sum of forecasted components)")
print("─" * 72)
print(f"  {'Pretax Income':30s}  Predicted: {pred_pretax_income:>12,.1f}   "
      f"Actual: {actual_pretax_income:>12,.1f}   Error: {pretax_err_pct:+.2f}%   "
      f"Accuracy: {100 - abs(pretax_err_pct):.2f}%")
print(f"  {'Net Income (tax=' + f'{ASSUMED_TAX_RATE:.1%})':30s}  Predicted: {pred_net_income:>12,.1f}   "
      f"Actual: {ACTUAL_NET_INCOME_Q4_2025:>12,.1f}   Error: {ni_err_pct:+.2f}%   "
      f"Accuracy: {100 - abs(ni_err_pct):.2f}%")
print()

# ────────────────────────────────────────────────────────────────────
# 9. Visualization — Predicted vs Actual bar chart (2025-Q4)
# ────────────────────────────────────────────────────────────────────
bar_labels  = [t.replace("_", " ") for t in TARGETS]
actual_vals = [test_df[t].values[0] for t in TARGETS]
pred_vals   = [predictions[t] for t in TARGETS]

x = np.arange(len(TARGETS))
bar_width = 0.35

fig, ax = plt.subplots(figsize=(12, 7))

bars_actual = ax.bar(x - bar_width / 2, actual_vals, bar_width,
                     label="Actual", color="#2b2d42", edgecolor="white")
bars_pred   = ax.bar(x + bar_width / 2, pred_vals, bar_width,
                     label="Predicted", color="#ef233c", edgecolor="white")

for bar in bars_actual:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2, h,
            f"{h:,.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
for bar in bars_pred:
    h = bar.get_height()
    va = "bottom" if h >= 0 else "top"
    ax.text(bar.get_x() + bar.get_width() / 2, h,
            f"{h:,.0f}", ha="center", va=va, fontsize=9, fontweight="bold")

ax.set_title("AAPL 2025-Q4 — XGBoost Predicted vs Actual (Δy model)",
             fontsize=15, fontweight="bold")
ax.set_ylabel("Millions USD", fontsize=12)
ax.set_xticks(x)
ax.set_xticklabels(bar_labels, fontsize=11)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
ax.legend(fontsize=11)
ax.grid(True, axis="y", alpha=0.3)

fig.tight_layout()
fig.savefig(os.path.join(DATA_DIR, "forecast_trend.png"), dpi=150, bbox_inches="tight")
print("Saved  → forecast_trend.png")

# ────────────────────────────────────────────────────────────────────
# 10. Feature importance plot
# ────────────────────────────────────────────────────────────────────
COLORS = {
    "Total_Net_Sales":          "#1f77b4",
    "Total_Cost_of_Sales":      "#d62728",
    "Total_Operating_Expenses": "#2ca02c",
    "Other_Income":             "#9467bd",
}

fig2, axes2 = plt.subplots(2, 2, figsize=(16, 12))
fig2.suptitle("XGBoost Feature Importance (gain) — per Target",
              fontsize=15, fontweight="bold", y=1.01)

for ax, target in zip(axes2.flat, TARGETS):
    dark  = COLORS[target]
    model = best_models[target]
    fcols = per_target[target]["feature_cols"]

    importances = model.feature_importances_
    sorted_idx  = np.argsort(importances)[-15:]  # top 15

    feat_labels = [fcols[i].replace("_", " ") for i in sorted_idx]
    values      = importances[sorted_idx]

    ax.barh(feat_labels, values, color=dark, edgecolor="white", height=0.7)
    ax.set_title(target.replace("_", " "), fontsize=12, fontweight="bold")
    ax.set_xlabel("Importance (gain)")
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(True, axis="x", alpha=0.3)

fig2.tight_layout()
fig2.savefig(os.path.join(DATA_DIR, "feature_importance.png"), dpi=150, bbox_inches="tight")
print("Saved  → feature_importance.png")

print("\nPlots saved — open forecast_trend.png and feature_importance.png to view.")

# ────────────────────────────────────────────────────────────────────
# 11. Summary table
# ────────────────────────────────────────────────────────────────────
print("\n" + "=" * 72)
print("FINAL FORECAST SUMMARY  — 2025 Q4")
print("=" * 72)

summary_rows = []
for target in TARGETS:
    actual_val = test_df[target].values[0]
    pred_val   = predictions[target]
    err_pct    = (pred_val - actual_val) / actual_val * 100
    summary_rows.append({
        "Metric":            target.replace("_", " "),
        "Predicted (M USD)": f"{pred_val:,.1f}",
        "Actual (M USD)":    f"{actual_val:,.1f}",
        "Error %":           f"{err_pct:+.2f}%",
        "CV RMSE":           f"{wf_scores[target]:,.1f}",
    })

summary_df = pd.DataFrame(summary_rows)
print(summary_df.to_string(index=False))
print("=" * 72)
