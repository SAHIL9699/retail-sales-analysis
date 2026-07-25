"""
forecast.py
-----------
Builds a next-day total revenue forecasting model using engineered
time-series features (lags, rolling averages, calendar features) and
a Random Forest Regressor. Compares against a naive baseline and
saves an evaluation plot + feature importance chart.

Run:
    python src/forecast.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 110

CLEAN_PATH = "data/retail_sales_clean.csv"
VIS_DIR = "visuals"


def build_daily_series(df: pd.DataFrame) -> pd.DataFrame:
    daily = df.groupby("date").agg(
        revenue=("revenue", "sum"),
        units_sold=("units_sold", "sum"),
        promotions=("promotion", "sum"),
    ).reset_index().sort_values("date")

    daily["dayofweek"] = daily["date"].dt.dayofweek
    daily["month"] = daily["date"].dt.month
    daily["is_weekend"] = (daily["dayofweek"] >= 5).astype(int)
    daily["day_of_year"] = daily["date"].dt.dayofyear

    # Lag features (yesterday, last week)
    for lag in [1, 2, 3, 7, 14]:
        daily[f"lag_{lag}"] = daily["revenue"].shift(lag)

    # Rolling averages
    daily["roll_7_mean"] = daily["revenue"].shift(1).rolling(7).mean()
    daily["roll_30_mean"] = daily["revenue"].shift(1).rolling(30).mean()

    daily = daily.dropna().reset_index(drop=True)
    return daily


def train_and_evaluate(daily: pd.DataFrame):
    feature_cols = [
        "dayofweek", "month", "is_weekend", "day_of_year", "promotions",
        "lag_1", "lag_2", "lag_3", "lag_7", "lag_14", "roll_7_mean", "roll_30_mean"
    ]
    X = daily[feature_cols]
    y = daily["revenue"]

    # Time-based split: last 90 days as test set (no shuffling - respects time order)
    split_idx = len(daily) - 90
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    dates_test = daily["date"].iloc[split_idx:]

    model = RandomForestRegressor(
        n_estimators=300, max_depth=8, min_samples_leaf=3,
        random_state=42, n_jobs=-1
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    # Naive baseline: predict "same as 7 days ago"
    naive_preds = X_test["lag_7"].values

    mae = mean_absolute_error(y_test, preds)
    mape = mean_absolute_percentage_error(y_test, preds) * 100
    r2 = r2_score(y_test, preds)

    naive_mae = mean_absolute_error(y_test, naive_preds)
    naive_mape = mean_absolute_percentage_error(y_test, naive_preds) * 100

    print("=== Model Performance (last 90 days held out) ===")
    print(f"Random Forest -> MAE: ${mae:,.0f} | MAPE: {mape:.2f}% | R2: {r2:.3f}")
    print(f"Naive baseline -> MAE: ${naive_mae:,.0f} | MAPE: {naive_mape:.2f}%")
    improvement = (naive_mae - mae) / naive_mae * 100
    print(f"Improvement over naive baseline: {improvement:.1f}%")

    # --- Plot: actual vs predicted ---
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(dates_test, y_test.values, label="Actual", color="#1f4e79", linewidth=2)
    ax.plot(dates_test, preds, label="Predicted (Random Forest)", color="#e07b39", linewidth=2, linestyle="--")
    ax.plot(dates_test, naive_preds, label="Naive baseline (7-day lag)", color="#bbb", linewidth=1, linestyle=":")
    ax.set_title("Daily Revenue Forecast: Actual vs Predicted (Last 90 Days)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Revenue ($)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{VIS_DIR}/08_forecast_actual_vs_predicted.png")
    plt.close(fig)

    # --- Plot: feature importance ---
    importances = pd.Series(model.feature_importances_, index=feature_cols).sort_values()
    fig, ax = plt.subplots(figsize=(8, 6))
    importances.plot(kind="barh", color="#4472c4", ax=ax)
    ax.set_title("Feature Importance (Random Forest)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(f"{VIS_DIR}/09_feature_importance.png")
    plt.close(fig)

    return {
        "mae": mae, "mape": mape, "r2": r2,
        "naive_mae": naive_mae, "naive_mape": naive_mape,
        "improvement_pct": improvement
    }


if __name__ == "__main__":
    df = pd.read_csv(CLEAN_PATH, parse_dates=["date"])
    daily = build_daily_series(df)
    print(f"Daily series length after feature engineering: {len(daily)} rows")
    metrics = train_and_evaluate(daily)
