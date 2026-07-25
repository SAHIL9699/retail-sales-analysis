"""
generate_data.py
-----------------
Generates a realistic synthetic retail sales dataset covering 3 years,
5 stores, and 6 product categories. Includes trend, weekly & yearly
seasonality, holiday spikes, promotions, missing values, and outliers
so that the dataset requires genuine cleaning and analysis work.

Run:
    python src/generate_data.py
Produces:
    data/retail_sales.csv
"""

import numpy as np
import pandas as pd

np.random.seed(42)

# ---------------------------------------------------------------
# 1. Base structure
# ---------------------------------------------------------------
START_DATE = "2022-01-01"
END_DATE = "2024-12-31"
dates = pd.date_range(START_DATE, END_DATE, freq="D")

stores = [f"Store_{i}" for i in range(1, 6)]
categories = [
    "Electronics", "Clothing", "Groceries",
    "Home & Garden", "Toys", "Sports"
]

# Each category has a different base demand level and price range
category_base_demand = {
    "Electronics": 40, "Clothing": 60, "Groceries": 150,
    "Home & Garden": 35, "Toys": 25, "Sports": 30
}
category_price_range = {
    "Electronics": (80, 600), "Clothing": (15, 120), "Groceries": (2, 40),
    "Home & Garden": (10, 200), "Toys": (5, 80), "Sports": (10, 250)
}

# Store size multipliers (some stores are bigger/busier)
store_multiplier = {
    "Store_1": 1.3, "Store_2": 1.0, "Store_3": 0.8,
    "Store_4": 1.1, "Store_5": 0.6
}

# US-style holiday spike dates (Black Friday, Christmas, etc.)
holiday_spikes = pd.to_datetime([
    "2022-11-25", "2022-12-24", "2023-11-24", "2023-12-24",
    "2024-11-29", "2024-12-24", "2022-07-04", "2023-07-04", "2024-07-04",
])

rows = []
for date in dates:
    day_of_week = date.dayofweek          # 0=Mon ... 6=Sun
    day_of_year = date.dayofyear
    year = date.year

    # Weekly seasonality: weekends busier
    weekly_factor = 1.25 if day_of_week >= 5 else 1.0

    # Yearly seasonality: smooth sinusoidal demand curve (peaks in Nov/Dec)
    yearly_factor = 1 + 0.35 * np.sin(2 * np.pi * (day_of_year - 60) / 365)

    # Long-term growth trend (~8% per year)
    years_elapsed = (date - pd.Timestamp(START_DATE)).days / 365
    trend_factor = 1 + 0.08 * years_elapsed

    # Holiday spike
    holiday_factor = 1.8 if date.normalize() in holiday_spikes else 1.0

    for store in stores:
        for category in categories:
            base = category_base_demand[category]
            mult = store_multiplier[store]

            # Random promotion (10% of days, boosts units ~30-60%)
            promo = np.random.rand() < 0.10
            promo_factor = np.random.uniform(1.3, 1.6) if promo else 1.0

            expected_units = (
                base * mult * weekly_factor * yearly_factor
                * trend_factor * holiday_factor * promo_factor
            )

            # Poisson noise around expected demand
            units_sold = np.random.poisson(lam=max(expected_units, 1))

            low, high = category_price_range[category]
            unit_price = round(np.random.uniform(low, high), 2)

            # Random discount tied to promotions
            discount_pct = round(np.random.uniform(5, 25), 1) if promo else 0.0

            revenue = round(units_sold * unit_price * (1 - discount_pct / 100), 2)

            rows.append([
                date, store, category, units_sold, unit_price,
                discount_pct, promo, revenue
            ])

df = pd.DataFrame(rows, columns=[
    "date", "store", "category", "units_sold", "unit_price",
    "discount_pct", "promotion", "revenue"
])

# ---------------------------------------------------------------
# 2. Inject realistic "messiness" for cleaning practice
# ---------------------------------------------------------------
n = len(df)

# 2a. Missing values (~2% of unit_price and ~1% of units_sold)
missing_price_idx = np.random.choice(n, size=int(n * 0.02), replace=False)
df.loc[missing_price_idx, "unit_price"] = np.nan

missing_units_idx = np.random.choice(n, size=int(n * 0.01), replace=False)
df.loc[missing_units_idx, "units_sold"] = np.nan

# 2b. A few data-entry outliers (extreme units_sold spikes)
outlier_idx = np.random.choice(n, size=int(n * 0.001), replace=False)
df.loc[outlier_idx, "units_sold"] = df.loc[outlier_idx, "units_sold"] * np.random.randint(15, 30)

# 2c. Duplicate rows (simulating double-logged transactions)
dupes = df.sample(frac=0.005, random_state=1)
df = pd.concat([df, dupes], ignore_index=True)

# 2d. Inconsistent category label casing (real-world messiness)
mask_case = df.sample(frac=0.01, random_state=2).index
df.loc[mask_case, "category"] = df.loc[mask_case, "category"].str.upper()

df = df.sort_values("date").reset_index(drop=True)

df.to_csv("data/retail_sales.csv", index=False)
print(f"Generated {len(df):,} rows -> data/retail_sales.csv")
print(df.head())
