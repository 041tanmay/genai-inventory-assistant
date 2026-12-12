import os
import sys

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from src.agent_tools import build_inventory_tools
from src.data_loader import load_sales_data
from src.inventory import (
    calculate_user_reorder_plan,
    load_inventory_data,
)
from src.user_forecasting import forecast_uploaded_sales


def main() -> None:
    load_dotenv()

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY was not found. Check the .env file."
        )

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

    tools = build_inventory_tools(plan)
    tools_by_name = {item.name: item for item in tools}

    model = ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        api_key=api_key,
    )
    model_with_tools = model.bind_tools(tools)

    product_id = sys.argv[1] if len(sys.argv) > 1 else "TEA-100BAGS"
    question = (
        f"Use the inventory lookup tool to check product {product_id}. "
        "Tell me its status and suggested order quantity. "
        "Remind me that a person must review any order."
    )

    messages = [
        SystemMessage(
            content=(
                "You are an inventory assistant. Use the inventory tool "
                "for stock facts. Never invent quantities or claim to place "
                "an order."
            )
        ),
        HumanMessage(content=question),
    ]

    tool_request = model_with_tools.invoke(messages)

    if not tool_request.tool_calls:
        print("Gemini did not request a tool call this time.")
        print("Model response:", tool_request.content)
        return

    print("Tool call requested:")
    tool_messages = []

    for call in tool_request.tool_calls:
        print(f"- {call['name']}({call['args']})")

        selected_tool = tools_by_name[call["name"]]
        result = selected_tool.invoke(call["args"])

        tool_messages.append(
            ToolMessage(
                content=str(result),
                tool_call_id=call["id"],
            )
        )

    final_response = model.invoke(
        [
            *messages,
            tool_request,
            *tool_messages,
        ]
    )

    print("\nAssistant response:")
    print(final_response.content)


if __name__ == "__main__":
    main()