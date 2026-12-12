import argparse
from pathlib import Path

import joblib
import pandas as pd

from src.data_loader import load_sales_data
from src.forecast_demo import FEATURE_COLUMNS, add_features


MODEL_FILE = Path("models/direct_horizon_models_compressed.joblib")
OUTPUT_FILE = Path("data/processed/user_forecasts.csv")
HORIZONS = (7, 15, 30)


def forecast_uploaded_sales(sales: pd.DataFrame) -> pd.DataFrame:
    """Forecast each uploaded store/product series."""
    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            "Trained models not found. Run "
            "'python -m src.forecast_demo' first."
        )

    model_bundle = joblib.load(MODEL_FILE)
    models = model_bundle["models"]

    results = []

    for (store_id, product_id), group in sales.groupby(
        ["store", "item"],
        dropna=False,
    ):
        daily_sales = (
            group.groupby("date")["sales"]
            .sum()
            .sort_index()
        )

        # This format treats a date with no row as zero sales.
        # The CSV should contain daily sales, not weekly or monthly totals.
        full_dates = pd.date_range(
            daily_sales.index.min(),
            daily_sales.index.max(),
            freq="D",
        )
        daily_sales = daily_sales.reindex(full_dates, fill_value=0)

        history = pd.DataFrame(
            {
                "date": full_dates,
                "store": store_id,
                "item": product_id,
                "sales": daily_sales.to_numpy(),
            }
        )

        history_days = len(history)

        if history_days >= 29:
            featured = add_features(history)
            usable = featured.dropna(subset=FEATURE_COLUMNS)

            if not usable.empty:
                latest = usable.iloc[[-1]]
                feature_row = latest[FEATURE_COLUMNS]

                for horizon in HORIZONS:
                    prediction = float(
                        models[horizon].predict(feature_row)[0]
                    )

                    results.append(
                        {
                            "store": store_id,
                            "product_id": product_id,
                            "horizon_days": horizon,
                            "forecast_units": round(max(0.0, prediction), 2),
                            "method": "Kaggle-trained Random Forest",
                            "history_days": history_days,
                            "confidence": (
                                "low" if history_days < 90 else "medium"
                            ),
                            "note": (
                                "Model was trained on Kaggle data; "
                                "check fit to this business."
                            ),
                        }
                    )

                continue

        # Short-history fallback: average the observed recent daily sales.
        recent_window = min(7, history_days)
        average_daily_sales = float(
            daily_sales.tail(recent_window).mean()
        )

        for horizon in HORIZONS:
            results.append(
                {
                    "store": store_id,
                    "product_id": product_id,
                    "horizon_days": horizon,
                    "forecast_units": round(
                        max(0.0, average_daily_sales * horizon),
                        2,
                    ),
                    "method": f"{recent_window}-day average fallback",
                    "history_days": history_days,
                    "confidence": "low",
                    "note": (
                        "Short history; this is a simple baseline, "
                        "not a trained-model forecast."
                    ),
                }
            )

    return pd.DataFrame(results)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Forecast products in a supported sales CSV."
    )
    parser.add_argument(
        "csv_path",
        help="Path to a CSV with date, product_id, units_sold "
        "(optional store_id), or Kaggle-style columns.",
    )
    args = parser.parse_args()

    sales = load_sales_data(args.csv_path)
    forecasts = forecast_uploaded_sales(sales)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    forecasts.to_csv(OUTPUT_FILE, index=False)

    print("\nForecasts:")
    print(forecasts.to_string(index=False))
    print(f"\nSaved results to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()