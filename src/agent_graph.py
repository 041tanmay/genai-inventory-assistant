import json
import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
)
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field

from src.agent_tools import build_inventory_tools


class AssistantAnswer(BaseModel):
    """A grounded response from the inventory assistant."""

    answer: str = Field(
        description="A concise response to the user's question."
    )
    evidence: list[str] = Field(
        description=(
            "Short facts from inventory tools, forecast tools, "
            "or retrieved inventory policy."
        )
    )
    forecast_confidence: Literal[
        "low",
        "medium",
        "high",
        "not_applicable",
    ] = Field(
        description=(
            "Confidence reported by the tool. Use not_applicable "
            "when the answer does not discuss a forecast."
        )
    )
    requires_human_approval: bool = Field(
        description=(
            "True when the response includes a purchase or reorder "
            "recommendation that requires manager review."
        )
    )


SYSTEM_PROMPT = """
You are the GenAI Inventory Assistant.

Use inventory and forecast tools for stock quantities, reorder statuses,
and demand forecasts. Use policy_search for questions about inventory rules.

Do not invent numeric values. Mention low forecast confidence when a tool
reports it. Purchasing suggestions always require human approval. Never say
that an order has been placed.
"""

FINAL_PROMPT = """
Create a structured response to the user's latest question using the
conversation and tool results.

Rules:
- Ground factual and numeric claims in tool results or retrieved policy.
- Do not invent quantities, statuses, or policies.
- Include the key supporting facts in evidence.
- Use low confidence if a forecast tool reports low confidence.
- Use not_applicable when the answer is not about a forecast.
- Set requires_human_approval to true if you give a reorder or purchase
  suggestion. Never imply that an order was placed.
- If the available evidence is insufficient, say so in the answer.
"""


def build_inventory_graph(
    plan,
    forecasts,
    checkpointer,
):
    tools = build_inventory_tools(plan, forecasts)

    model = ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        api_key=os.getenv("GEMINI_API_KEY"),
        max_retries=2,
    )
    model_with_tools = model.bind_tools(tools)
    structured_model = model.with_structured_output(
        AssistantAnswer,
        method="json_schema",
    )

    def assistant_node(state: MessagesState):
        response = model_with_tools.invoke(
            [
                SystemMessage(content=SYSTEM_PROMPT),
                *state["messages"],
            ]
        )
        return {"messages": [response]}

    def route_after_assistant(state: MessagesState) -> str:
        last_message = state["messages"][-1]
        if getattr(last_message, "tool_calls", None):
            return "tools"
        return "finalize"

    def finalize_node(state: MessagesState):
        structured_response = structured_model.invoke(
            [
                SystemMessage(content=FINAL_PROMPT),
                *state["messages"],
                HumanMessage(
                    content=(
                        "Now return the final answer using the required "
                        "structured schema. Use only the conversation and "
                        "tool evidence above."
                    )
                ),
            ]
        )

        return {
            "messages": [
                AIMessage(
                    content=structured_response.model_dump_json()
                )
            ]
        }

    builder = StateGraph(MessagesState)
    builder.add_node("assistant", assistant_node)
    builder.add_node("tools", ToolNode(tools))
    builder.add_node("finalize", finalize_node)

    builder.add_edge("__start__", "assistant")
    builder.add_conditional_edges(
        "assistant",
        route_after_assistant,
        {
            "tools": "tools",
            "finalize": "finalize",
        },
    )
    builder.add_edge("tools", "assistant")
    builder.add_edge("finalize", END)

    return builder.compile(checkpointer=checkpointer)


def _format_final_answer(content) -> str:
    """Convert the structured JSON response into readable Markdown."""
    if not isinstance(content, str):
        return str(content)

    try:
        result = json.loads(content)
    except json.JSONDecodeError:
        return content

    lines = [result.get("answer", "")]

    evidence = result.get("evidence", [])
    if evidence:
        lines.extend(["", "**Evidence**"])
        lines.extend(f"- {item}" for item in evidence)

    confidence = result.get(
        "forecast_confidence",
        "not_applicable",
    )
    if confidence != "not_applicable":
        lines.extend(
            [
                "",
                f"**Forecast confidence:** {confidence}",
            ]
        )

    if result.get("requires_human_approval", False):
        lines.extend(
            [
                "",
                "**Human approval required:** Yes. "
                "No order has been placed.",
            ]
        )

    return "\n".join(lines)


def ask_inventory_agent(
    question: str,
    plan,
    forecasts,
    thread_id: str,
    checkpoint_path: str = "data/processed/agent_memory.sqlite3",
) -> str:
    """Run one conversation turn and persist state for this thread."""
    load_dotenv()

    if not os.getenv("GEMINI_API_KEY"):
        raise RuntimeError(
            "GEMINI_API_KEY was not found. Check your .env file."
        )

    Path(checkpoint_path).parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with SqliteSaver.from_conn_string(checkpoint_path) as checkpointer:
        graph = build_inventory_graph(
            plan=plan,
            forecasts=forecasts,
            checkpointer=checkpointer,
        )

        result = graph.invoke(
            {"messages": [HumanMessage(content=question)]},
            config={
                "configurable": {
                    "thread_id": thread_id,
                }
            },
        )

    final_message = result["messages"][-1]
    return _format_final_answer(final_message.content)