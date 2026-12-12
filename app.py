import os
import uuid

from dotenv import load_dotenv

from src.agent_graph import ask_inventory_agent
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.data_loader import load_sales_data
from src.inventory import (
    calculate_user_reorder_plan,
    load_inventory_data,
)
from src.user_forecasting import forecast_uploaded_sales

from src.storage import (
    get_latest_approval,
    record_approval,
    save_recommendation_snapshot,
)

load_dotenv()
st.set_page_config(
    page_title="GenAI Inventory Assistant",
    page_icon="📦",
    layout="wide",
)

st.title("📦 GenAI Inventory Assistant")
st.caption(
    "Upload sales and inventory CSVs to generate demand forecasts "
    "and reorder recommendations for human review."
)

st.sidebar.header("Input data")

sales_file = st.sidebar.file_uploader(
    "Sales history CSV",
    type=["csv"],
    help="Required: date, product_id, units_sold. Optional: store_id.",
)
inventory_file = st.sidebar.file_uploader(
    "Inventory CSV",
    type=["csv"],
    help=(
        "Required: product_id, on_hand, lead_time_days. "
        "Optional: store_id, service_level, target_days, "
        "on_order, backorders."
    ),
)

sales_source = sales_file
inventory_source = inventory_file

st.markdown(
    """
**Accepted sales columns:** `date, product_id, units_sold`

Optional: `store_id`. If there is only one store, omit it from both files.

**Accepted inventory columns:** `product_id, on_hand, lead_time_days`

Optional: `store_id, service_level, target_days, on_order, backorders`.

Product IDs must match between the two files. Missing calendar dates are
treated as zero sales by the forecasting workflow.
"""
)

run_analysis = st.sidebar.button(
    "Analyze inventory",
    type="primary",
    disabled=sales_file is None or inventory_file is None,
)

if run_analysis:
    try:
        sales = load_sales_data(sales_source)
        inventory = load_inventory_data(inventory_source)
        forecasts = forecast_uploaded_sales(sales)
        plan = calculate_user_reorder_plan(
            sales=sales,
            forecasts=forecasts,
            inventory=inventory,
        )

        st.session_state["analysis_sales"] = sales
        st.session_state["analysis_inventory"] = inventory
        st.session_state["analysis_forecasts"] = forecasts
        st.session_state["analysis_plan"] = plan
        st.session_state["agent_thread_id"] = str(uuid.uuid4())
        st.session_state["agent_messages"] = []
        analysis_run_id = str(uuid.uuid4())
        save_recommendation_snapshot(analysis_run_id, plan)
        st.session_state["analysis_run_id"] = analysis_run_id

    except Exception as error:
        st.error(f"Could not analyze these files: {error}")

if "analysis_plan" not in st.session_state:
    st.info("Upload both CSVs, then select **Analyze inventory**.")
    st.stop()

sales = st.session_state["analysis_sales"]
forecasts = st.session_state["analysis_forecasts"]
plan = st.session_state["analysis_plan"]

if "note" in plan.columns and plan["note"].astype(str).str.contains(
    "Kaggle-trained|Short history",
    case=False,
    regex=True,
).any():
    st.warning(
        "Some forecasts use a short-history fallback or a model trained "
        "on Kaggle data. Review confidence and notes before acting."
    )

urgent_count = int(
    plan["status"].isin(["Out of stock", "Reorder now"]).sum()
)
excess_count = int((plan["status"] == "Excess cover").sum())
no_forecast_count = int(
    plan["status"].str.contains("No matching", na=False).sum()
)
total_30_day_forecast = forecasts.loc[
    forecasts["horizon_days"] == 30,
    "forecast_units",
].sum()

kpi_columns = st.columns(4)
kpi_columns[0].metric("Products", len(plan))
kpi_columns[1].metric("Out of stock / reorder", urgent_count)
kpi_columns[2].metric("Excess cover", excess_count)
kpi_columns[3].metric(
    "Total 30-day forecast",
    f"{total_30_day_forecast:,.0f} units",
)

if no_forecast_count:
    st.error(
        f"{no_forecast_count} inventory row(s) did not match a sales "
        "forecast. Check the product and store IDs in both files."
    )

overview_tab, forecast_tab, reorder_tab, data_tab, assistant_tab = st.tabs(
    [
        "Overview",
        "Demand forecasts",
        "Reorder recommendations",
        "Data",
        "Ask the assistant",
    ]
)

with overview_tab:
    left, right = st.columns(2)

    with left:
        st.subheader("Inventory status")
        status_counts = (
            plan["status"]
            .value_counts()
            .rename_axis("status")
            .reset_index(name="products")
        )
        st.plotly_chart(
            px.pie(
                status_counts,
                names="status",
                values="products",
                hole=0.4,
            ),
            use_container_width=True,
        )

    with right:
        st.subheader("Stock versus reorder point")
        if "reorder_point" in plan.columns:
            chart_data = plan.dropna(
                subset=["reorder_point"]
            ).sort_values(
                "suggested_order_qty",
                ascending=False,
            ).head(20)

            if not chart_data.empty:
                st.plotly_chart(
                    px.bar(
                        chart_data,
                        x="product_id",
                        y=["on_hand", "reorder_point"],
                        barmode="group",
                        labels={
                            "product_id": "Product",
                            "value": "Units",
                            "variable": "Measure",
                        },
                    ),
                    use_container_width=True,
                )

with forecast_tab:
    st.subheader("Demand forecast by product")

    product_options = (
        forecasts[["store", "product_id"]]
        .drop_duplicates()
        .to_dict("records")
    )

    if product_options:
        labels = {
            f"{row['store']} | {row['product_id']}": (
                str(row["store"]),
                str(row["product_id"]),
            )
            for row in product_options
        }

        chosen_label = st.selectbox(
            "Choose a store and product",
            list(labels.keys()),
        )
        chosen_store, chosen_product = labels[chosen_label]

        horizon = st.selectbox(
            "Forecast horizon",
            [7, 15, 30],
            index=1,
            format_func=lambda days: f"{days} days",
        )

        product_forecasts = forecasts[
            (forecasts["store"].astype(str) == chosen_store)
            & (forecasts["product_id"].astype(str) == chosen_product)
        ]

        selected_forecast = product_forecasts[
            product_forecasts["horizon_days"] == horizon
        ]

        if not selected_forecast.empty:
            forecast_row = selected_forecast.iloc[0]
            st.metric(
                f"Predicted demand over {horizon} days",
                f"{forecast_row['forecast_units']:.1f} units",
            )
            st.caption(
                f"Method: {forecast_row['method']} · "
                f"History: {forecast_row['history_days']} days · "
                f"Confidence: {forecast_row['confidence']}"
            )
            st.info(forecast_row["note"])

        matching_sales = sales[
            (sales["store"].astype(str) == chosen_store)
            & (sales["item"].astype(str) == chosen_product)
        ]

        if not matching_sales.empty:
            history = (
                matching_sales.groupby("date", as_index=False)["sales"]
                .sum()
                .sort_values("date")
                .tail(120)
            )
            st.plotly_chart(
                px.line(
                    history,
                    x="date",
                    y="sales",
                    title="Recent recorded daily sales",
                    labels={"date": "Date", "sales": "Units sold"},
                ),
                use_container_width=True,
            )

        st.subheader("All horizons for this product")
        st.dataframe(
            product_forecasts.sort_values("horizon_days"),
            use_container_width=True,
            hide_index=True,
        )

with reorder_tab:
    st.subheader("Recommendations for human review")
    st.caption(
        "The assistant recommends quantities only. It does not create "
        "or submit purchase orders."
    )

    status_options = ["All"] + sorted(
        plan["status"].dropna().unique().tolist()
    )
    selected_status = st.selectbox(
        "Filter by status",
        status_options,
    )

    visible_plan = plan.copy()
    if selected_status != "All":
        visible_plan = visible_plan[
            visible_plan["status"] == selected_status
        ]

    display_columns = [
        column
        for column in [
            "store",
            "product_id",
            "on_hand",
            "on_order",
            "backorders",
            "forecast_30_day_units",
            "lead_time_days",
            "safety_stock",
            "reorder_point",
            "suggested_order_qty",
            "days_of_cover",
            "status",
            "forecast_confidence",
        ]
        if column in visible_plan.columns
    ]

    st.dataframe(
        visible_plan[display_columns],
        use_container_width=True,
        hide_index=True,
    )

    recommendations = visible_plan[
        visible_plan["suggested_order_qty"] > 0
    ]

    st.markdown("#### Manager decision")
    st.caption(
        "Approve or reject a recommendation for this demo run. "
        "This records the decision in SQLite; it does not place an order."
    )

    for row in recommendations.to_dict("records"):
        store_id = str(row.get("store", ""))
        product_id = str(row["product_id"])
        quantity = int(row["suggested_order_qty"])

        latest = get_latest_approval(
            st.session_state["analysis_run_id"],
            store_id,
            product_id,
        )

        row_key = f"{store_id}_{product_id}".replace(" ", "_")

        if latest:
            st.info(
                f"{store_id} / {product_id}: **{latest['decision']}** "
                f"by {latest['actor']} at {latest['decided_at']} "
                f"(suggested quantity: {latest['suggested_order_qty']})"
            )
            continue

        st.write(
            f"{store_id} / {product_id}: "
            f"suggested quantity **{quantity}**"
        )

        approve_col, reject_col = st.columns(2)

        if approve_col.button(
            "Approve recommendation",
            key=f"approve_{row_key}",
        ):
            record_approval(
                run_id=st.session_state["analysis_run_id"],
                store_id=store_id,
                product_id=product_id,
                decision="approved",
                suggested_order_qty=quantity,
            )
            st.rerun()

        if reject_col.button(
            "Reject recommendation",
            key=f"reject_{row_key}",
        ):
            record_approval(
                run_id=st.session_state["analysis_run_id"],
                store_id=store_id,
                product_id=product_id,
                decision="rejected",
                suggested_order_qty=quantity,
            )
            st.rerun()

    st.download_button(
        "Download reorder plan",
        data=plan.to_csv(index=False).encode("utf-8"),
        file_name="user_reorder_plan.csv",
        mime="text/csv",
    )

    st.download_button(
        "Download forecasts",
        data=forecasts.to_csv(index=False).encode("utf-8"),
        file_name="user_forecasts.csv",
        mime="text/csv",
    )

with data_tab:
    st.subheader("Uploaded inventory plan")
    st.dataframe(
        plan,
        use_container_width=True,
        hide_index=True,
    )

with assistant_tab:
    st.subheader("Inventory assistant")
    st.caption(
        "The assistant uses inventory and forecast tools, plus the local "
        "inventory policy. When you ask a question, relevant tool results "
        "are sent to the Gemini API."
    )

    if "agent_thread_id" not in st.session_state:
        st.session_state["agent_thread_id"] = str(uuid.uuid4())

    if "agent_messages" not in st.session_state:
        st.session_state["agent_messages"] = []

    if st.button("Start a new chat"):
        st.session_state["agent_thread_id"] = str(uuid.uuid4())
        st.session_state["agent_messages"] = []
        st.rerun()

    for message in st.session_state["agent_messages"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    api_key_ready = bool(os.getenv("GEMINI_API_KEY"))

    if not api_key_ready:
        st.info(
            "Gemini is not configured. Check GEMINI_API_KEY in your "
            "project's .env file."
        )

    question = st.chat_input(
        "Ask about stock, forecasts, reorder risks, or policy…",
        disabled=not api_key_ready,
    )

    if question:
        st.session_state["agent_messages"].append(
            {"role": "user", "content": question}
        )

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Checking inventory data and policy…"):
                try:
                    answer = ask_inventory_agent(
                        question=question,
                        plan=plan,
                        forecasts=forecasts,
                        thread_id=st.session_state["agent_thread_id"],
                    )
                except Exception as error:
                    answer = f"Assistant error: {error}"

            st.markdown(answer)

        st.session_state["agent_messages"].append(
            {"role": "assistant", "content": answer}
        )