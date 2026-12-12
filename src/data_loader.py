from pathlib import Path

import pandas as pd


def load_sales_data(file_path) -> pd.DataFrame:
    """
    Load sales CSV data and normalize it to:
    date, store, item, sales

    Accepted input formats:

    Kaggle:
        date, store, item, sales

    User upload:
        date, product_id, units_sold
        Optional: store_id
    """
    if isinstance(file_path, (str, Path)):
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Could not find dataset: {path}")
        source = path
    else:
        # Also accepts file-like objects such as a Streamlit upload.
        source = file_path

    try:
        data = pd.read_csv(source)
    except Exception as error:
        raise ValueError(f"Could not read sales CSV: {error}") from error

    # Ignore accidental spaces around column names.
    data.columns = [str(column).strip() for column in data.columns]

    # Normalize the user upload names to the internal Kaggle-style names.
    rename_columns = {}

    if "product_id" in data.columns and "item" not in data.columns:
        rename_columns["product_id"] = "item"

    if "units_sold" in data.columns and "sales" not in data.columns:
        rename_columns["units_sold"] = "sales"

    if "store_id" in data.columns and "store" not in data.columns:
        rename_columns["store_id"] = "store"

    data = data.rename(columns=rename_columns)

    # A one-store CSV does not need a store_id column.
    if "store" not in data.columns:
        data["store"] = "Store 1"

    required_columns = {"date", "store", "item", "sales"}
    missing_columns = required_columns - set(data.columns)

    if missing_columns:
        raise ValueError(
            "Sales CSV is missing required columns: "
            + ", ".join(sorted(missing_columns))
            + ". Accepted formats are "
            "'date, store, item, sales' or "
            "'date, product_id, units_sold' with optional store_id."
        )

    data = data[["date", "store", "item", "sales"]].copy()

    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["sales"] = pd.to_numeric(data["sales"], errors="coerce")

    if data["date"].isna().any():
        count = int(data["date"].isna().sum())
        raise ValueError(f"{count} row(s) have an invalid or missing date.")

    if data["sales"].isna().any():
        count = int(data["sales"].isna().sum())
        raise ValueError(f"{count} row(s) have missing or non-numeric sales.")

    if data["store"].isna().any() or data["item"].isna().any():
        raise ValueError("Store and product IDs cannot be blank.")

    if (
        data["store"].astype("string").str.strip().eq("").any()
        or data["item"].astype("string").str.strip().eq("").any()
    ):
        raise ValueError("Store and product IDs cannot be blank.")

    if (data["sales"] < 0).any():
        raise ValueError("Sales values cannot be negative.")

    duplicate_count = int(
        data.duplicated(subset=["date", "store", "item"]).sum()
    )

    if duplicate_count:
        print(
            f"Notice: found {duplicate_count} duplicate "
            "date/store/product row(s); summing their sales."
        )
        data = (
            data.groupby(
                ["date", "store", "item"],
                as_index=False,
                dropna=False,
            )["sales"]
            .sum()
        )

    return data.sort_values(
        ["store", "item", "date"]
    ).reset_index(drop=True)


def main() -> None:
    data = load_sales_data("data/raw/train.csv")

    print("\nSales dataset loaded successfully")
    print(f"Rows: {len(data):,}")
    print(f"Stores: {data['store'].nunique()}")
    print(f"Products: {data['item'].nunique()}")
    print(
        f"Date range: {data['date'].min().date()} "
        f"to {data['date'].max().date()}"
    )
    print(f"Missing values:\n{data.isna().sum().to_string()}")
    print("\nFirst five rows:")
    print(data.head().to_string(index=False))


if __name__ == "__main__":
    main()