"""
eda.py
------
Loads the raw retail sales dataset, cleans it, and produces exploratory
data analysis visualizations saved to the visuals/ folder.

Run:
    python src/eda.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 110

RAW_PATH = "data/retail_sales.csv"
CLEAN_PATH = "data/retail_sales_clean.csv"
VIS_DIR = "visuals"


def load_and_clean(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])

    print(f"Raw rows: {len(df):,}")
    print("Missing values before cleaning:\n", df.isna().sum())

    # 1. Drop exact duplicate rows
    before = len(df)
    df = df.drop_duplicates()
    print(f"Dropped {before - len(df)} duplicate rows")

    # 2. Normalize category label casing
    df["category"] = df["category"].str.title()

    # 3. Impute missing unit_price with the category median price
    df["unit_price"] = df.groupby("category")["unit_price"].transform(
        lambda x: x.fillna(x.median())
    )

    # 4. Impute missing units_sold with the (store, category) median
    df["units_sold"] = df.groupby(["store", "category"])["units_sold"].transform(
        lambda x: x.fillna(x.median())
    )

    # 5. Cap extreme outliers in units_sold using the IQR rule
    q1, q3 = df["units_sold"].quantile([0.25, 0.75])
    iqr = q3 - q1
    upper_bound = q3 + 3 * iqr
    outliers = (df["units_sold"] > upper_bound).sum()
    df["units_sold"] = np.where(df["units_sold"] > upper_bound, upper_bound, df["units_sold"])
    print(f"Capped {outliers} outlier rows in units_sold (> {upper_bound:.0f})")

    # 6. Recompute revenue consistently after cleaning
    df["revenue"] = (df["units_sold"] * df["unit_price"] * (1 - df["discount_pct"] / 100)).round(2)

    # 7. Feature engineering
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day_of_week"] = df["date"].dt.day_name()
    df["is_weekend"] = df["date"].dt.dayofweek >= 5

    print(f"\nClean rows: {len(df):,}")
    df.to_csv(CLEAN_PATH, index=False)
    print(f"Saved cleaned dataset -> {CLEAN_PATH}")
    return df


def plot_revenue_trend(df: pd.DataFrame):
    daily = df.groupby("date")["revenue"].sum().reset_index()
    daily["revenue_30d_avg"] = daily["revenue"].rolling(30).mean()

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(daily["date"], daily["revenue"], color="#a8c5e0", linewidth=0.8, label="Daily revenue")
    ax.plot(daily["date"], daily["revenue_30d_avg"], color="#1f4e79", linewidth=2, label="30-day rolling avg")
    ax.set_title("Total Daily Revenue Over Time (2022-2024)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Revenue ($)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{VIS_DIR}/01_revenue_trend.png")
    plt.close(fig)


def plot_revenue_by_category(df: pd.DataFrame):
    cat_rev = df.groupby("category")["revenue"].sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(x=cat_rev.values, y=cat_rev.index, hue=cat_rev.index, palette="Blues_r", legend=False, ax=ax)
    ax.set_title("Total Revenue by Product Category", fontsize=13, fontweight="bold")
    ax.set_xlabel("Revenue ($)")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(f"{VIS_DIR}/02_revenue_by_category.png")
    plt.close(fig)


def plot_revenue_by_store(df: pd.DataFrame):
    store_rev = df.groupby("store")["revenue"].sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.barplot(x=store_rev.index, y=store_rev.values, hue=store_rev.index, palette="Greens_r", legend=False, ax=ax)
    ax.set_title("Total Revenue by Store", fontsize=13, fontweight="bold")
    ax.set_ylabel("Revenue ($)")
    ax.set_xlabel("")
    fig.tight_layout()
    fig.savefig(f"{VIS_DIR}/03_revenue_by_store.png")
    plt.close(fig)


def plot_weekday_pattern(df: pd.DataFrame):
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    weekday_avg = df.groupby("day_of_week")["revenue"].mean().reindex(order)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(x=weekday_avg.index, y=weekday_avg.values, hue=weekday_avg.index, palette="Oranges", legend=False, ax=ax)
    ax.set_title("Average Revenue per Transaction Row by Day of Week", fontsize=13, fontweight="bold")
    ax.set_ylabel("Avg Revenue ($)")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(f"{VIS_DIR}/04_weekday_pattern.png")
    plt.close(fig)


def plot_monthly_seasonality(df: pd.DataFrame):
    monthly = df.groupby(["year", "month"])["revenue"].sum().reset_index()
    pivot = monthly.pivot(index="month", columns="year", values="revenue")
    fig, ax = plt.subplots(figsize=(9, 5))
    pivot.plot(marker="o", ax=ax)
    ax.set_title("Monthly Revenue Seasonality by Year", fontsize=13, fontweight="bold")
    ax.set_xlabel("Month")
    ax.set_ylabel("Revenue ($)")
    ax.set_xticks(range(1, 13))
    fig.tight_layout()
    fig.savefig(f"{VIS_DIR}/05_monthly_seasonality.png")
    plt.close(fig)


def plot_promotion_effect(df: pd.DataFrame):
    promo_avg = df.groupby("promotion")["units_sold"].mean()
    fig, ax = plt.subplots(figsize=(6, 5))
    labels = ["No Promotion", "Promotion"]
    sns.barplot(x=labels, y=promo_avg.values, hue=labels, palette=["#bbb", "#e07b39"], legend=False, ax=ax)
    ax.set_title("Avg Units Sold: Promotion vs No Promotion", fontsize=13, fontweight="bold")
    ax.set_ylabel("Avg Units Sold")
    fig.tight_layout()
    fig.savefig(f"{VIS_DIR}/06_promotion_effect.png")
    plt.close(fig)


def plot_category_store_heatmap(df: pd.DataFrame):
    pivot = df.pivot_table(index="category", columns="store", values="revenue", aggfunc="sum")
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(pivot, annot=True, fmt=".0f", cmap="YlGnBu", ax=ax, cbar_kws={"label": "Revenue ($)"})
    ax.set_title("Revenue Heatmap: Category x Store", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{VIS_DIR}/07_category_store_heatmap.png")
    plt.close(fig)


def print_summary_stats(df: pd.DataFrame):
    print("\n=== Summary Statistics ===")
    print(f"Total revenue: ${df['revenue'].sum():,.2f}")
    print(f"Total units sold: {df['units_sold'].sum():,.0f}")
    print(f"Date range: {df['date'].min().date()} to {df['date'].max().date()}")
    print(f"Top category: {df.groupby('category')['revenue'].sum().idxmax()}")
    print(f"Top store: {df.groupby('store')['revenue'].sum().idxmax()}")
    promo_lift = (
        df.groupby("promotion")["units_sold"].mean()[True]
        / df.groupby("promotion")["units_sold"].mean()[False]
        - 1
    ) * 100
    print(f"Promotion lift on units sold: {promo_lift:.1f}%")


if __name__ == "__main__":
    df = load_and_clean(RAW_PATH)
    print_summary_stats(df)
    plot_revenue_trend(df)
    plot_revenue_by_category(df)
    plot_revenue_by_store(df)
    plot_weekday_pattern(df)
    plot_monthly_seasonality(df)
    plot_promotion_effect(df)
    plot_category_store_heatmap(df)
    print(f"\nAll charts saved to {VIS_DIR}/")
