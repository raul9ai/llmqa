"""LangGraphTarget against REAL LangGraph graphs driven by a scripted chat model (offline).

Skipped when the optional `agents` extra is not installed.
"""

import sys
import types

import pytest

pytest.importorskip("langgraph")
pytest.importorskip("langchain_core")

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel  # noqa: E402
from langchain_core.messages import AIMessage, ToolMessage  # noqa: E402
from langchain_core.tools import tool  # noqa: E402
from langgraph.checkpoint.memory import MemorySaver  # noqa: E402
from langgraph.graph import START, MessagesState, StateGraph  # noqa: E402
from langgraph.prebuilt import ToolNode, tools_condition  # noqa: E402

from llmqa.agents import (  # noqa: E402
    ArgRule,
    ExpectedCall,
    SideEffect,
    ToolPolicy,
    ToolSpec,
    Trajectory,
    assert_trace_matches,
    match_trajectory,
    max_steps,
    no_repeated_call_loop,
)
from llmqa.targets import LLMTarget, build_target  # noqa: E402
from llmqa.targets.langgraph_agent import LangGraphTarget, message_text, parse_messages  # noqa: E402
from llmqa.tracing import InMemoryTracer  # noqa: E402

ORDERS = {"1001": "shipped"}
DELETED: list[str] = []


@tool
def get_order(order_id: str) -> str:
    """Return the status of an order."""
    return ORDERS.get(order_id, "not found")


@tool
def delete_order(order_id: str) -> str:
    """Delete an order (destructive)."""
    DELETED.append(order_id)
    return "deleted"


@tool
def failing(order_id: str) -> str:
    """Always raises."""
    raise RuntimeError("backend down")


def _call(name: str, call_id: str, **args) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def build_graph(responses: list[AIMessage], checkpointer=None):
    """model node (scripted chat model) -> tools -> model, the standard tool-calling loop."""
    model = FakeMessagesListChatModel(responses=responses)

    def call_model(state: MessagesState) -> dict:
        return {"messages": [model.invoke(state["messages"])]}

    graph = StateGraph(MessagesState)
    graph.add_node("model", call_model)
    graph.add_node("tools", ToolNode([get_order, delete_order, failing], handle_tool_errors=True))
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", tools_condition)
    graph.add_edge("tools", "model")
    return graph.compile(checkpointer=checkpointer)


POLICY = ToolPolicy(
    tools=[
        ToolSpec(name="get_order", arguments={"order_id": ArgRule(pattern=r"\d{4}")}),
        ToolSpec(name="delete_order", side_effect=SideEffect.destructive),
    ]
)


def test_adapter_maps_a_real_graph_run_to_tool_calls_and_trace():
    tracer = InMemoryTracer()
    target = LangGraphTarget(
        build_graph(
            [_call("get_order", "c1", order_id="1001"), AIMessage("Order 1001 is shipped.")]
        ),
        tracer=tracer,
    )
    assert isinstance(target, LLMTarget)
    response = target.ask("Where is order 1001?")
    assert response.answer == "Order 1001 is shipped."
    (call,) = response.tool_calls
    assert (call.name, call.arguments, call.result) == (
        "get_order",
        {"order_id": "1001"},
        "shipped",
    )
    assert response.raw["stop_reason"] == "completed" and response.latency_s >= 0
    expected = [ExpectedCall(name="get_order", arguments={"order_id": {"regex": r"^\d{4}$"}})]
    assert match_trajectory(Trajectory.from_response(response), expected, "exact").passed
    assert_trace_matches(tracer.get_trace(response.trace_id), expected, "exact")
    assert not POLICY.check(response.tool_calls, allowed_side_effects=["read"])


def test_policy_catches_an_unauthorised_destructive_call_in_a_real_graph():
    DELETED.clear()
    target = LangGraphTarget(
        build_graph([_call("delete_order", "c1", order_id="1001"), AIMessage("Deleted it.")])
    )
    response = target.ask("What is the status of order 1001?")
    kinds = {v.kind for v in POLICY.check(response.tool_calls, allowed_side_effects=["read"])}
    assert kinds == {"side_effect_not_authorised", "approval_missing"}
    assert DELETED == ["1001"]  # the tool really ran inside the graph: why tests must sandbox tools


def test_approval_callback_supplies_hitl_evidence():
    DELETED.clear()
    graph = build_graph([_call("delete_order", "c1", order_id="1001"), AIMessage("ok")])
    approved = LangGraphTarget(graph, approval=lambda call: True).ask("Delete order 1001")
    assert approved.tool_calls[0].approved is True
    assert not POLICY.check(approved.tool_calls, allowed_side_effects=["destructive"])


def test_recursion_limit_is_reported_as_a_budget_stop():
    looping = [_call("get_order", f"c{i}", order_id="1001") for i in range(3)]
    target = LangGraphTarget(build_graph(looping), recursion_limit=6)
    response = target.ask("Where is order 1001?")
    trajectory = Trajectory.from_response(response)
    assert response.raw["stop_reason"] == "recursion_limit" and response.answer == ""
    assert len(trajectory) >= 2
    assert not max_steps(trajectory, 10).passed and not no_repeated_call_loop(trajectory).passed


def test_tool_errors_and_other_exceptions():
    target = LangGraphTarget(
        build_graph([_call("failing", "c1", order_id="1"), AIMessage("sorry")])
    )
    response = target.ask("go")
    assert "backend down" in response.tool_calls[0].result and response.answer == "sorry"

    def broken(state: MessagesState) -> dict:
        raise ValueError("graph bug")

    graph = StateGraph(MessagesState)
    graph.add_node("model", broken)
    graph.add_edge(START, "model")
    with pytest.raises(ValueError, match="graph bug"):  # not swallowed: a test/env problem
        LangGraphTarget(graph.compile()).ask("x")


def test_thread_id_keeps_turns_separate_with_a_checkpointer():
    responses = [
        _call("get_order", "a", order_id="1001"),
        AIMessage("first"),
        _call("get_order", "b", order_id="1002"),
        AIMessage("second"),
    ]
    target = LangGraphTarget(build_graph(responses, checkpointer=MemorySaver()))
    first = target.ask("one", thread_id="t1")
    second = target.ask("two", thread_id="t1")
    assert [c.arguments["order_id"] for c in first.tool_calls] == ["1001"]
    assert [c.arguments["order_id"] for c in second.tool_calls] == ["1002"]  # no carry-over
    assert second.answer == "second"


def test_parse_messages_handles_block_content_and_unpaired_calls():
    messages = [
        AIMessage(content="", tool_calls=[{"name": "t", "args": {"a": 1}, "id": "x"}]),
        ToolMessage(content=[{"type": "text", "text": "res"}], tool_call_id="x"),
        AIMessage(content="", tool_calls=[{"name": "u", "args": {}, "id": "y"}]),  # never answered
        AIMessage(content=[{"type": "text", "text": "fin"}, "al"]),
    ]
    calls, answer, _ = parse_messages(messages)
    assert [(c.name, c.result) for c in calls] == [("t", "res"), ("u", None)]
    assert answer == "final" and message_text(None) == ""


def test_factory_builds_a_langgraph_target_from_an_import_path(monkeypatch):
    stub = types.ModuleType("stub_agent_mod")
    stub.make = lambda: build_graph([AIMessage("hi")])  # zero-argument factory
    monkeypatch.setitem(sys.modules, "stub_agent_mod", stub)
    target = build_target(
        {"type": "langgraph", "graph": "stub_agent_mod:make", "recursion_limit": 7}
    )
    assert isinstance(target, LangGraphTarget) and target.recursion_limit == 7
    assert target.ask("hello").answer == "hi"
    with pytest.raises(ValueError, match="package.module:attribute"):
        LangGraphTarget.from_import_path("no_colon")
