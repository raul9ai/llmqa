from __future__ import annotations

from llmqa.config import Settings
from llmqa.tracing.base import (
    InMemoryTracer,
    NoopTracer,
    Trace,
    Tracer,
    TraceStep,
    assert_no_tool_called,
    assert_retrieval_happened,
    assert_step_order,
    assert_tool_called,
)


def build_tracer(settings: Settings) -> Tracer:
    """No-op unless a backend is selected AND live mode is on (offline-first)."""
    if settings.tracer == "none" or not settings.live:
        return NoopTracer()
    if settings.tracer == "langsmith":
        from llmqa.tracing.langsmith import LangSmithTracer

        return LangSmithTracer()
    from llmqa.tracing.langfuse import LangfuseTracer

    return LangfuseTracer()


__all__ = [
    "InMemoryTracer",
    "NoopTracer",
    "Trace",
    "TraceStep",
    "Tracer",
    "assert_no_tool_called",
    "assert_retrieval_happened",
    "assert_step_order",
    "assert_tool_called",
    "build_tracer",
]
