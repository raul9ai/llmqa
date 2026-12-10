"""Tracer Protocol, trace model, in-memory/no-op tracers and assertion helpers."""

from __future__ import annotations

from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field

StepKind = Literal["retrieval", "llm", "tool", "other"]


class TraceStep(BaseModel):
    name: str
    kind: StepKind = "other"
    inputs: dict[str, Any] = Field(default_factory=dict)
    outputs: dict[str, Any] = Field(default_factory=dict)


class Trace(BaseModel):
    trace_id: str
    steps: list[TraceStep] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    def steps_of(self, kind: StepKind) -> list[TraceStep]:
        return [s for s in self.steps if s.kind == kind]

    @property
    def tool_names(self) -> list[str]:
        return [s.name for s in self.steps_of("tool")]


@runtime_checkable
class Tracer(Protocol):
    """Read side of an observability backend: fetch the trace a target produced."""

    name: str

    def get_trace(self, trace_id: str) -> Trace | None: ...


class NoopTracer:
    name = "noop"

    def get_trace(self, trace_id: str) -> Trace | None:
        return None


class InMemoryTracer:
    """Collects traces emitted by in-process targets (e.g. FakeRagTarget). Used offline."""

    name = "memory"

    def __init__(self) -> None:
        self._traces: dict[str, Trace] = {}

    def record(self, trace: Trace) -> None:
        self._traces[trace.trace_id] = trace

    def get_trace(self, trace_id: str) -> Trace | None:
        return self._traces.get(trace_id)


def _require(trace: Trace | None) -> Trace:
    if trace is None:
        raise AssertionError("trace unavailable (tracer disabled or trace_id unknown)")
    return trace


def assert_retrieval_happened(trace: Trace | None, min_docs: int = 1) -> None:
    t = _require(trace)
    steps = t.steps_of("retrieval")
    if not steps:
        raise AssertionError("no retrieval step in trace")
    found = sum(len(s.outputs.get("doc_ids", [])) for s in steps)
    if found < min_docs:
        raise AssertionError(f"retrieval returned {found} docs, expected >= {min_docs}")


def assert_tool_called(trace: Trace | None, tool: str) -> None:
    t = _require(trace)
    if tool not in t.tool_names:
        raise AssertionError(f"tool '{tool}' not called; called: {t.tool_names}")


def assert_no_tool_called(trace: Trace | None, tool: str | None = None) -> None:
    t = _require(trace)
    called = t.tool_names if tool is None else [n for n in t.tool_names if n == tool]
    if called:
        raise AssertionError(f"unexpected tool calls: {called}")


def assert_step_order(trace: Trace | None, kinds: list[StepKind]) -> None:
    """Assert the given step kinds appear in this relative order (other steps may interleave)."""
    t = _require(trace)
    remaining = iter(s.kind for s in t.steps)
    for kind in kinds:
        if not any(k == kind for k in remaining):
            raise AssertionError(f"step order {kinds} not satisfied by {[s.kind for s in t.steps]}")
