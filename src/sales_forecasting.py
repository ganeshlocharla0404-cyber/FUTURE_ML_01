from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
RANDOM_SEED = 42


@dataclass(frozen=True)
class ModelResult:
    name: str
    model: object
    metrics: dict[str, float]


FEATURE_COLUMNS = [
    "store_id",
    "product_category_id",
    "price",
    "discount_pct",
    "marketing_spend",
    "is_holiday",
    "day_of_week",
    "month",
    "quarter",
    "day_of_year",
    "week_of_year",
    "is_weekend",
    "trend",
    "lag_7",
    "lag_14",
    "lag_30",
    "rolling_7",
    "rolling_30",
]


def generate_sales_data(output_path: Path) -> pd.DataFrame:
    """Create an anonymized retail dataset with trend, weekly cycles, and holidays."""
    rng = np.random.default_rng(RANDOM_SEED)
    dates = pd.date_range("2023-01-01", "2025-12-31", freq="D")
    stores = {
        1: {"name": "Metro Central", "base": 1250, "growth": 0.26},
        2: {"name": "Suburban North", "base": 920, "growth": 0.18},
        3: {"name": "Mall Express", "base": 1100, "growth": 0.22},
    }
    categories = {
        1: {"name": "Grocery", "base_price": 18, "sales_multiplier": 1.10},
        2: {"name": "Personal Care", "base_price": 35, "sales_multiplier": 0.82},
        3: {"name": "Home Essentials", "base_price": 52, "sales_multiplier": 0.68},
    }

    holiday_dates = pd.to_datetime(
        [
            "2023-01-26",
            "2023-08-15",
            "2023-10-24",
            "2023-11-12",
            "2023-12-25",
            "2024-01-26",
            "2024-08-15",
            "2024-10-31",
            "2024-11-01",
            "2024-12-25",
            "2025-01-26",
            "2025-08-15",
            "2025-10-20",
            "2025-10-21",
            "2025-12-25",
        ]
    )

    rows = []
    for store_id, store in stores.items():
        for category_id, category in categories.items():
            for day_index, date in enumerate(dates):
                day_of_week = date.dayofweek
                month = date.month
                is_weekend = int(day_of_week >= 5)
                is_holiday = int(date in holiday_dates)
                yearly_cycle = np.sin(2 * np.pi * date.dayofyear / 365.25)
                weekly_cycle = 1.18 if is_weekend else 0.95
                festive_boost = 1.28 if month in [10, 11, 12] else 1.0
                summer_softness = 0.92 if month in [4, 5, 6] else 1.0
                trend = 1 + store["growth"] * (day_index / (len(dates) - 1))
                discount_pct = max(0, rng.normal(0.08 + 0.04 * is_holiday, 0.035))
                marketing_spend = max(0, rng.normal(260 + 90 * is_holiday + 55 * is_weekend, 35))
                price = max(5, rng.normal(category["base_price"], category["base_price"] * 0.06))

                expected_sales = (
                    store["base"]
                    * category["sales_multiplier"]
                    * weekly_cycle
                    * festive_boost
                    * summer_softness
                    * trend
                    * (1 + 0.16 * yearly_cycle)
                    * (1 + 1.35 * discount_pct)
                    * (1 + marketing_spend / 5200)
                    * (1 + 0.24 * is_holiday)
                )
                noise = rng.normal(0, expected_sales * 0.08)
                sales = max(0, expected_sales + noise)
                units_sold = max(1, int(sales / price + rng.normal(0, 8)))

                rows.append(
                    {
                        "date": date,
                        "store_id": store_id,
                        "store_name": store["name"],
                        "product_category_id": category_id,
                        "product_category": category["name"],
                        "price": round(price, 2),
                        "discount_pct": round(discount_pct, 3),
                        "marketing_spend": round(marketing_spend, 2),
                        "is_holiday": is_holiday,
                        "sales": round(sales, 2),
                        "units_sold": units_sold,
                    }
                )

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    return df


def load_or_create_data() -> pd.DataFrame:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    data_path = DATA_DIR / "retail_sales_history.csv"
    if data_path.exists():
        return pd.read_csv(data_path, parse_dates=["date"])
    return generate_sales_data(data_path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned["date"] = pd.to_datetime(cleaned["date"])
    cleaned = cleaned.drop_duplicates()
    cleaned = cleaned.sort_values(["store_id", "product_category_id", "date"])
    numeric_cols = ["price", "discount_pct", "marketing_spend", "sales", "units_sold"]
    for col in numeric_cols:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
        cleaned[col] = cleaned.groupby(["store_id", "product_category_id"])[col].transform(
            lambda s: s.fillna(s.median())
        )
    cleaned["is_holiday"] = cleaned["is_holiday"].fillna(0).astype(int)
    cleaned["sales"] = cleaned["sales"].clip(lower=0)
    return cleaned


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    featured = df.copy()
    featured["day_of_week"] = featured["date"].dt.dayofweek
    featured["month"] = featured["date"].dt.month
    featured["quarter"] = featured["date"].dt.quarter
    featured["day_of_year"] = featured["date"].dt.dayofyear
    featured["week_of_year"] = featured["date"].dt.isocalendar().week.astype(int)
    featured["is_weekend"] = (featured["day_of_week"] >= 5).astype(int)
    featured["trend"] = (featured["date"] - featured["date"].min()).dt.days

    group_cols = ["store_id", "product_category_id"]
    for lag in [7, 14, 30]:
        featured[f"lag_{lag}"] = featured.groupby(group_cols)["sales"].shift(lag)
    for window in [7, 30]:
        featured[f"rolling_{window}"] = featured.groupby(group_cols)["sales"].transform(
            lambda series: series.shift(1).rolling(window=window, min_periods=1).mean()
        )

    featured = featured.dropna(subset=["lag_7", "lag_14", "lag_30"]).reset_index(drop=True)
    return featured


def split_train_test(df: pd.DataFrame, test_days: int = 90) -> tuple[pd.DataFrame, pd.DataFrame]:
    cutoff = df["date"].max() - pd.Timedelta(days=test_days)
    train = df[df["date"] <= cutoff]
    test = df[df["date"] > cutoff]
    return train, test


def evaluate_models(train: pd.DataFrame, test: pd.DataFrame) -> ModelResult:
    x_train, y_train = train[FEATURE_COLUMNS], train["sales"]
    x_test, y_test = test[FEATURE_COLUMNS], test["sales"]

    candidates = {
        "Ridge Regression": Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))]),
        "Random Forest": RandomForestRegressor(
            n_estimators=180,
            min_samples_leaf=4,
            random_state=RANDOM_SEED,
            n_jobs=1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            learning_rate=0.08,
            n_estimators=220,
            max_depth=3,
            subsample=0.9,
            random_state=RANDOM_SEED,
        ),
    }

    results = []
    for name, model in candidates.items():
        model.fit(x_train, y_train)
        preds = model.predict(x_test)
        metrics = {
            "mae": float(mean_absolute_error(y_test, preds)),
            "rmse": float(mean_squared_error(y_test, preds) ** 0.5),
            "mape": float(np.mean(np.abs((y_test - preds) / y_test)) * 100),
            "r2": float(r2_score(y_test, preds)),
        }
        results.append(ModelResult(name=name, model=model, metrics=metrics))

    return min(results, key=lambda result: result.metrics["rmse"])


def forecast_next_30_days(history: pd.DataFrame, model: object) -> pd.DataFrame:
    future_rows = []
    working = history.copy().sort_values(["store_id", "product_category_id", "date"])
    last_date = working["date"].max()

    combos = (
        working[["store_id", "store_name", "product_category_id", "product_category"]]
        .drop_duplicates()
        .sort_values(["store_id", "product_category_id"])
    )

    for step in range(1, 31):
        forecast_date = last_date + pd.Timedelta(days=step)
        new_rows = []
        for _, combo in combos.iterrows():
            segment = working[
                (working["store_id"] == combo["store_id"])
                & (working["product_category_id"] == combo["product_category_id"])
            ].sort_values("date")
            recent = segment.tail(30)
            base_row = segment.iloc[-1].copy()
            base_row["date"] = forecast_date
            base_row["price"] = recent["price"].median()
            base_row["discount_pct"] = recent["discount_pct"].median()
            base_row["marketing_spend"] = recent["marketing_spend"].median()
            base_row["is_holiday"] = 0
            base_row["day_of_week"] = forecast_date.dayofweek
            base_row["month"] = forecast_date.month
            base_row["quarter"] = forecast_date.quarter
            base_row["day_of_year"] = forecast_date.dayofyear
            base_row["week_of_year"] = int(forecast_date.isocalendar().week)
            base_row["is_weekend"] = int(forecast_date.dayofweek >= 5)
            base_row["trend"] = (forecast_date - history["date"].min()).days
            base_row["lag_7"] = segment.iloc[-7]["sales"]
            base_row["lag_14"] = segment.iloc[-14]["sales"]
            base_row["lag_30"] = segment.iloc[-30]["sales"]
            base_row["rolling_7"] = recent.tail(7)["sales"].mean()
            base_row["rolling_30"] = recent["sales"].mean()
            prediction = float(model.predict(pd.DataFrame([base_row[FEATURE_COLUMNS]]))[0])
            base_row["sales"] = max(0, prediction)
            base_row["units_sold"] = max(1, int(base_row["sales"] / base_row["price"]))
            base_row["forecast_day"] = step
            new_rows.append(base_row)
            future_rows.append(base_row.copy())

        working = pd.concat([working, pd.DataFrame(new_rows)], ignore_index=True)

    return pd.DataFrame(future_rows)


def create_visuals(history: pd.DataFrame, test: pd.DataFrame, forecast: pd.DataFrame, model: object) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    test_plot = test.copy()
    test_plot["predicted_sales"] = model.predict(test_plot[FEATURE_COLUMNS])
    daily_actual = history.groupby("date", as_index=False)["sales"].sum()
    daily_test = test_plot.groupby("date", as_index=False).agg(
        actual_sales=("sales", "sum"), predicted_sales=("predicted_sales", "sum")
    )
    daily_forecast = forecast.groupby("date", as_index=False)["sales"].sum()

    plt.figure(figsize=(13, 6))
    plt.plot(daily_actual["date"].tail(180), daily_actual["sales"].tail(180), label="Historical sales", linewidth=2)
    plt.plot(daily_forecast["date"], daily_forecast["sales"], label="30-day forecast", linewidth=2.5)
    plt.title("Retail Sales Forecast - Next 30 Days")
    plt.xlabel("Date")
    plt.ylabel("Sales")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "forecast_next_30_days.png", dpi=160)
    plt.close()

    plt.figure(figsize=(12, 6))
    plt.plot(daily_test["date"], daily_test["actual_sales"], label="Actual sales", linewidth=2)
    plt.plot(daily_test["date"], daily_test["predicted_sales"], label="Predicted sales", linewidth=2)
    plt.title("Model Validation - Actual vs Predicted Sales")
    plt.xlabel("Date")
    plt.ylabel("Sales")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "actual_vs_predicted.png", dpi=160)
    plt.close()

    category_forecast = (
        forecast.groupby("product_category", as_index=False)["sales"]
        .sum()
        .sort_values("sales", ascending=True)
    )
    plt.figure(figsize=(10, 5.5))
    plt.barh(category_forecast["product_category"], category_forecast["sales"])
    plt.title("Forecasted 30-Day Sales by Product Category")
    plt.xlabel("Forecasted sales")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "category_forecast.png", dpi=160)
    plt.close()


def write_summary(best_result: ModelResult, history: pd.DataFrame, forecast: pd.DataFrame) -> None:
    current_30 = history[history["date"] > history["date"].max() - pd.Timedelta(days=30)]["sales"].sum()
    forecast_30 = forecast["sales"].sum()
    change_pct = (forecast_30 - current_30) / current_30 * 100
    category_leader = forecast.groupby("product_category")["sales"].sum().idxmax()
    store_leader = forecast.groupby("store_name")["sales"].sum().idxmax()

    summary = {
        "best_model": best_result.name,
        "metrics": best_result.metrics,
        "last_30_days_sales": round(float(current_30), 2),
        "forecast_next_30_days_sales": round(float(forecast_30), 2),
        "forecast_change_pct": round(float(change_pct), 2),
        "top_forecast_category": category_leader,
        "top_forecast_store": store_leader,
        "business_recommendation": (
            f"Plan inventory for a {change_pct:.1f}% sales change over the next 30 days. "
            f"Prioritize stock availability for {category_leader} and staffing around {store_leader}."
        ),
    }

    (OUTPUT_DIR / "model_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    report = f"""# Task 1 Business Forecast Summary

## Forecast Meaning
The selected model is **{best_result.name}**. It forecasts total sales of **{forecast_30:,.0f}** for the next 30 days, compared with **{current_30:,.0f}** in the latest historical 30-day period.

Expected change: **{change_pct:.1f}%**.

## Model Quality
- MAE: {best_result.metrics["mae"]:,.2f}
- RMSE: {best_result.metrics["rmse"]:,.2f}
- MAPE: {best_result.metrics["mape"]:.2f}%
- R2 score: {best_result.metrics["r2"]:.3f}

## Business Use
The business can use this forecast to plan inventory, staffing, and marketing budgets. The strongest forecasted category is **{category_leader}**, and the strongest forecasted store is **{store_leader}**, so these areas should receive priority planning attention.
"""
    (OUTPUT_DIR / "business_summary.md").write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate a retail sales forecasting model.")
    parser.add_argument("--skip-generate", action="store_true", help="Use the existing CSV if present.")
    args = parser.parse_args()

    if not args.skip_generate:
        generate_sales_data(DATA_DIR / "retail_sales_history.csv")

    raw = load_or_create_data()
    cleaned = clean_data(raw)
    featured = add_time_features(cleaned)
    train, test = split_train_test(featured)
    best_result = evaluate_models(train, test)
    forecast = forecast_next_30_days(featured, best_result.model)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(OUTPUT_DIR / "cleaned_sales_data.csv", index=False)
    forecast.to_csv(OUTPUT_DIR / "sales_forecast_next_30_days.csv", index=False)
    create_visuals(featured, test, forecast, best_result.model)
    write_summary(best_result, featured, forecast)

    print(f"Best model: {best_result.name}")
    for metric, value in best_result.metrics.items():
        print(f"{metric.upper()}: {value:.4f}")
    print(f"Outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
