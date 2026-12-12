from pathlib import Path
import json
import math
from unittest import result

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.data_loader import load_sales_data


FEATURE_COLUMNS = [
    "store",
    "item",
    "day_of_week",
    "month",
    "day_of_year",
    "sales_lag_1",
    "sales_lag_7",
    "sales_lag_14",
    "sales_lag_28",
    "sales_mean_7",
    "sales_mean_28",
]


def add_features(data: pd.DataFrame) -> pd.DataFrame:
    """Add past-sales and calendar features for each store/item series."""
    result = data.copy()
    result = result.sort_values(["store", "item", "date"]).reset_index(drop=True)

    grouped_sales = result.groupby(["store", "item"])["sales"]

    for lag in (1, 7, 14, 28):
        result[f"sales_lag_{lag}"] = grouped_sales.shift(lag)

    result["sales_mean_7"] = grouped_sales.transform(
        lambda values: values.shift(1).rolling(window=7).mean()
    )
    result["sales_mean_28"] = grouped_sales.transform(
        lambda values: values.shift(1).rolling(window=28).mean()
    )

    result["day_of_week"] = result["date"].dt.day_of_week
    result["day_of_year"] = result["date"].dt.day_of_year
    result["month"] = result["date"].dt.month

    return result


def train_and_evaluate(data: pd.DataFrame) -> tuple[RandomForestRegressor, dict]:
    """Train on earlier dates and evaluate on the final 28 days."""
    featured = add_features(data).dropna(subset=FEATURE_COLUMNS + ["sales"])

    last_date = featured["date"].max()
    validation_start = last_date - pd.Timedelta(days=27)

    training_rows = featured[featured["date"] < validation_start]
    validation_rows = featured[featured["date"] >= validation_start]

    if training_rows.empty or validation_rows.empty:
        raise ValueError(
            "Not enough data for a 28-day time-based validation split."
        )

    model = RandomForestRegressor(
        n_estimators=80,
        max_depth=16,
        min_samples_leaf=2,
        max_features=0.8,
        n_jobs=-1,
        random_state=42,
    )

    model.fit(
        training_rows[FEATURE_COLUMNS],
        training_rows["sales"],
    )

    predictions = model.predict(validation_rows[FEATURE_COLUMNS])
    predictions = predictions.clip(min=0)

    baseline_predictions = validation_rows["sales_lag_7"].clip(lower=0)

    metrics = {
        "validation_start": str(validation_start.date()),
        "validation_end": str(last_date.date()),
        "training_rows": int(len(training_rows)),
        "validation_rows": int(len(validation_rows)),
        "model_mae": float(
            mean_absolute_error(validation_rows["sales"], predictions)
        ),
        "model_rmse": float(
            math.sqrt(mean_squared_error(validation_rows["sales"], predictions))
        ),
        "weekly_baseline_mae": float(
            mean_absolute_error(validation_rows["sales"], baseline_predictions)
        ),
        "weekly_baseline_rmse": float(
            math.sqrt(
                mean_squared_error(validation_rows["sales"], baseline_predictions)
            )
        ),
    }

    return model, metrics


def main() -> None:
    data = load_sales_data("data/raw/train.csv")
    model, metrics = train_and_evaluate(data)

    models_folder = Path("models")
    models_folder.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "model": model,
            "feature_columns": FEATURE_COLUMNS,
        },
        models_folder / "demand_random_forest.joblib",
    )

    with (models_folder / "validation_metrics.json").open(
        "w", encoding="utf-8"
    ) as metrics_file:
        json.dump(metrics, metrics_file, indent=2)

    print("\nTraining and validation complete")
    for name, value in metrics.items():
        print(f"{name}: {value}")

    print("\nSaved model to models/demand_random_forest.joblib")
    print("Saved metrics to models/validation_metrics.json")


if __name__ == "__main__":
    main()