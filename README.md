# FUTURE_ML_01 - Sales and Demand Forecasting

Machine Learning Task 1 for the Future Interns ML internship.

## Project Overview

This project builds a sales forecasting system for an anonymized retail business with multiple stores and product categories. The goal is to predict the next 30 days of sales from historical daily business data and present the results in a way that a store owner, startup founder, or business manager can use for planning.

## Business Problem

Retail teams need reliable forecasts to decide:

- how much inventory to purchase
- when to increase staffing
- which categories need marketing support
- how to avoid stockouts and overstocking

## Dataset

The project uses a realistic anonymized retail dataset generated inside the pipeline. It includes:

- daily sales from 2023 to 2025
- store and product category information
- price, discount, and marketing spend
- holiday and calendar patterns
- units sold and revenue-like sales values

Future Interns allows simulated or anonymized business data when it represents a real sales scenario.

## Methodology

1. Cleaned duplicate and missing values.
2. Created time-based features such as day of week, month, quarter, weekend flag, trend, lags, and rolling averages.
3. Trained and compared three forecasting models:
   - Ridge Regression
   - Random Forest Regressor
   - Histogram Gradient Boosting Regressor
4. Evaluated models using MAE, RMSE, MAPE, and R2 score.
5. Forecasted sales for the next 30 days.
6. Created business-friendly charts and a short planning summary.

## Project Structure

```text
FUTURE_ML_01/
  data/
    retail_sales_history.csv
  outputs/
    actual_vs_predicted.png
    business_summary.md
    category_forecast.png
    cleaned_sales_data.csv
    forecast_next_30_days.png
    model_metrics.json
    sales_forecast_next_30_days.csv
  src/
    sales_forecasting.py
  README.md
  requirements.txt
```

## How to Run

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python src/sales_forecasting.py
```

If you already have the libraries installed globally, you can run:

```bash
python src/sales_forecasting.py
```

## Deliverables

- Forecasting model: `src/sales_forecasting.py`
- Cleaned dataset: `outputs/cleaned_sales_data.csv`
- 30-day forecast: `outputs/sales_forecast_next_30_days.csv`
- Model metrics: `outputs/model_metrics.json`
- Business explanation: `outputs/business_summary.md`
- Visual forecasts:
  - `outputs/forecast_next_30_days.png`
  - `outputs/actual_vs_predicted.png`
  - `outputs/category_forecast.png`

## Business Interpretation

The model predicts near-term demand using historical trends, promotions, holidays, and seasonality. Business teams can use the next 30-day forecast to plan inventory, adjust staffing, and prioritize category-level stock availability.

## Skills Demonstrated

- Time-series feature engineering
- Regression-based forecasting
- Model evaluation and error analysis
- Business-focused data visualization
- End-to-end ML project organization

