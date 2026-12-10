from types import SimpleNamespace

import pytest

from llmqa.config import Settings
from llmqa.tracing import (
    InMemoryTracer,
    NoopTracer,
    Trace,
    TraceStep,
    assert_no_tool_called,
    assert_retrieval_happened,
    assert_step_order,
    assert_tool_called,
    build_tracer,
)
from llmqa.tracing.langfuse import LangfuseTracer
from llmqa.tracing.langsmith import LangSmithTracer

TRACE = Trace(
    trace_id="t1",
    steps=[
        TraceStep(name="retriever", kind="retrieval", outputs={"doc_ids": ["a", "b"]}),
        TraceStep(name="search_orders", kind="tool"),
        TraceStep(name="llm", kind="llm"),
    ],
)


def test_assertions_pass_on_expected_trace():
    assert_retrieval_happened(TRACE, min_docs=2)
    assert_tool_called(TRACE, "search_orders")
    assert_step_order(TRACE, ["retrieval", "tool", "llm"])


def test_assertions_fail_clearly():
    with pytest.raises(AssertionError, match="expected >= 3"):
        assert_retrieval_happened(TRACE, min_docs=3)
    with pytest.raises(AssertionError, match="not called"):
        assert_tool_called(TRACE, "delete_user")
    with pytest.raises(AssertionError, match="unexpected tool calls"):
        assert_no_tool_called(TRACE)
    with pytest.raises(AssertionError, match="step order"):
        assert_step_order(TRACE, ["llm", "retrieval"])
    with pytest.raises(AssertionError, match="unavailable"):
        assert_tool_called(None, "x")


def test_noop_and_memory_tracers():
    assert NoopTracer().get_trace("t1") is None
    memory = InMemoryTracer()
    memory.record(TRACE)
    assert memory.get_trace("t1") is TRACE


def test_build_tracer_is_noop_unless_live():
    assert isinstance(build_tracer(Settings(tracer="langsmith", live=False)), NoopTracer)


def test_langsmith_adapter_maps_runs_with_a_stub_client():
    child = SimpleNamespace(
        name="retriever", run_type="retriever", inputs={}, outputs={"docs": 1}, child_runs=[]
    )
    root = SimpleNamespace(
        name="chain", run_type="chain", inputs={}, outputs={}, child_runs=[child]
    )
    stub = SimpleNamespace(read_run=lambda run_id, load_child_runs=False: root)
    trace = LangSmithTracer(client=stub).get_trace("r1")
    assert [(s.name, s.kind) for s in trace.steps] == [("retriever", "retrieval")]

    def boom(*a, **k):
        raise RuntimeError("not found")

    assert LangSmithTracer(client=SimpleNamespace(read_run=boom)).get_trace("x") is None


def test_langfuse_adapter_maps_observations_with_a_stub_client():
    obs = [
        SimpleNamespace(name="gen", type="GENERATION", input="q", output="a", start_time=2),
        SimpleNamespace(name="ret", type="RETRIEVER", input={"q": 1}, output=None, start_time=1),
    ]
    stub = SimpleNamespace(
        api=SimpleNamespace(
            observations=SimpleNamespace(get_many=lambda **kw: SimpleNamespace(data=obs))
        )
    )
    trace = LangfuseTracer(client=stub).get_trace("t")
    assert [s.kind for s in trace.steps] == ["retrieval", "llm"]
    assert trace.steps[1].inputs == {"value": "q"}
