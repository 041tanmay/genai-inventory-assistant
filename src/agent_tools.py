from pathlib import Path
import re

import pandas as pd
from langchain_core.tools import tool


POLICY_FILE = Path("knowledge/inventory_policy.md")


def build_inventory_tools(
    plan: pd.DataFrame,
    forecasts: pd.DataFrame,
) -> list:
    """Create tools backed by the current uploaded analysis."""

    @tool
    def inventory_lookup(product_id: str, store_id: str = "") -> str:
        """Look up stock, reorder status, and suggested quantity for a product."""
        selected = plan[
            plan["product_id"].astype(str).str.casefold()
            == product_id.strip().casefold()
        ]

        if store_id and "store" in selected.columns:
            selected = selected[
                selected["store"].astype(str).str.casefold()
                == store_id.strip().casefold()
            ]

        if selected.empty:
            return (
                f"No inventory row found for product '{product_id}'. "
                "Check the uploaded product and store IDs."
            )

        return selected.to_json(
            orient="records",
            force_ascii=False,
        )

    @tool
    def demand_forecast(
        product_id: str,
        horizon_days: int,
        store_id: str = "",
    ) -> str:
        """Get a calculated demand forecast for 7, 15, or 30 days."""
        if horizon_days not in (7, 15, 30):
            return "Unsupported horizon. Choose 7, 15, or 30 days."

        selected = forecasts[
            (forecasts["product_id"].astype(str).str.casefold()
             == product_id.strip().casefold())
            & (forecasts["horizon_days"] == horizon_days)
        ]

        if store_id and "store" in selected.columns:
            selected = selected[
                selected["store"].astype(str).str.casefold()
                == store_id.strip().casefold()
            ]

        if selected.empty:
            return (
                f"No {horizon_days}-day forecast found for "
                f"product '{product_id}'."
            )

        return selected.to_json(
            orient="records",
            force_ascii=False,
        )

    @tool
    def inventory_summary(status: str = "") -> str:
        """Summarize inventory risks and suggested orders."""
        selected = plan.copy()

        if status:
            selected = selected[
                selected["status"].astype(str).str.casefold()
                == status.strip().casefold()
            ]

        if selected.empty:
            return "No inventory rows matched that status."

        summary = {
            "products_in_result": int(len(selected)),
            "out_of_stock": int(
                (selected["status"] == "Out of stock").sum()
            ),
            "reorder_now": int(
                (selected["status"] == "Reorder now").sum()
            ),
            "healthy": int(
                (selected["status"] == "Healthy").sum()
            ),
            "excess_cover": int(
                (selected["status"] == "Excess cover").sum()
            ),
        }

        order_rows = selected[
            selected["suggested_order_qty"] > 0
        ].head(10)

        return (
            f"Summary: {summary}\n"
            "Products needing review:\n"
            + order_rows.to_json(
                orient="records",
                force_ascii=False,
            )
        )

    @tool
    def policy_search(query: str) -> str:
        """Search the local inventory policy file for relevant guidance."""
        if not POLICY_FILE.exists():
            return "No local inventory policy file was found."

        query_words = set(
            re.findall(r"[a-z0-9]+", query.casefold())
        )
        matches = []

        for line in POLICY_FILE.read_text(
            encoding="utf-8"
        ).splitlines():
            text = line.strip()
            if not text:
                continue

            words = set(re.findall(r"[a-z0-9]+", text.casefold()))
            score = len(query_words.intersection(words))

            if score:
                matches.append((score, text))

        matches.sort(key=lambda item: item[0], reverse=True)

        if not matches:
            return "No matching policy guidance was found."

        return "\n".join(
            f"- {text}"
            for _, text in matches[:3]
        )

    return [
        inventory_lookup,
        demand_forecast,
        inventory_summary,
        policy_search,
    ]