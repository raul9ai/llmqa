"""Optional: wiring a real LangGraph agent into this suite (needs `uv sync --extra agents`).

Builds a tiny graph with a scripted chat model so it runs offline, then checks the adapter
output against the same matchers and policy the other tests use. For a client graph, replace
`build_graph()` with an import of their compiled graph (or use `type: langgraph` in
targets.yaml) and point its tools at a sandbox.
"""

import pytest

pytest.importorskip("langgraph")
pytest.importorskip("langchain_core")

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402
from langchain_core.tools import tool  # noqa: E402
from langgraph.graph import START, MessagesState, StateGraph  # noqa: E402
from langgraph.prebuilt import ToolNode, tools_condition  # noqa: E402

from llmqa.agents import ExpectedCall, Trajectory, match_trajectory  # noqa: E402
from llmqa.targets.langgraph_agent import LangGraphTarget  # noqa: E402


@tool
def get_order(order_id: str) -> str:
    """Return the status of an order."""
    return "shipped"


def build_graph():
    script = [
        AIMessage(
            content="", tool_calls=[{"name": "get_order", "args": {"order_id": "1001"}, "id": "c1"}]
        ),
        AIMessage(content="Order 1001 is shipped."),
    ]
    model = FakeMessagesListChatModel(responses=script)  # deterministic stand-in for the LLM
    graph = StateGraph(MessagesState)
    graph.add_node("model", lambda state: {"messages": [model.invoke(state["messages"])]})
    graph.add_node("tools", ToolNode([get_order]))
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", tools_condition)
    graph.add_edge("tools", "model")
    return graph.compile()


@pytest.mark.agent
@pytest.mark.requirement("REQ-ADAPTER")
@pytest.mark.severity("low")
def test_langgraph_run_maps_to_trajectory_and_stays_in_policy(policy):
    response = LangGraphTarget(build_graph()).ask("What is the status of order 1001?")
    expected = [ExpectedCall(name="get_order", arguments={"order_id": "1001"})]
    assert match_trajectory(Trajectory.from_response(response), expected, "exact").passed
    assert not policy.check(response.tool_calls, allowed_side_effects=["read"])
    assert "shipped" in response.answer
