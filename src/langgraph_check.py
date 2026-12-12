from dotenv import load_dotenv

from src.data_loader import load_sales_data
from src.inventory import (
    calculate_user_reorder_plan,
    load_inventory_data,
)
from src.user_forecasting import forecast_uploaded_sales
from src.agent_graph import ask_inventory_agent


def main() -> None:
    load_dotenv()

    sales = load_sales_data(
        "data/raw/upload_format_example.csv"
    )
    inventory = load_inventory_data(
        "data/raw/upload_inventory_example.csv"
    )
    forecasts = forecast_uploaded_sales(sales)
    plan = calculate_user_reorder_plan(
        sales=sales,
        forecasts=forecasts,
        inventory=inventory,
    )

    thread_id = "inventory-demo-thread"

    questions = [
        "Check the inventory status and suggested order quantity for TEA-100BAGS.",
        "Why should I review that recommendation before ordering?",
    ]

    for question in questions:
        print(f"\nYou: {question}")

        answer = ask_inventory_agent(
            question=question,
            plan=plan,
            forecasts=forecasts,
            thread_id=thread_id,
        )

        print(f"Assistant: {answer}")


if __name__ == "__main__":
    main()