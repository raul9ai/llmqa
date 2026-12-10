"""Adapter that wraps a compiled LangGraph graph/agent as an `LLMTarget`.

Requires the optional extra: `uv sync --extra agents`. The module itself imports nothing from
langgraph; it reads the message objects the graph returns (`langchain_core` messages) by
their documented attributes, so it also works with any graph whose state holds a message list.

Mapping: every `AIMessage.tool_calls` entry becomes a `ToolCall` (arguments from `args`), paired
with the `ToolMessage` of the same `tool_call_id` (its content becomes `result`). The answer is
the last `AIMessage` without tool calls. If the graph hits its recursion limit the run is
reported with `raw["stop_reason"] == "recursion_limit"` and the calls made so far.
"""

from __future__ import annotations

import importlib
import time
from collections.abc import Callable, Sequence
from typing import Any

from llmqa.agents.trajectory import Trajectory, trace_from_trajectory
from llmqa.targets.base import BaseTarget, TargetResponse, ToolCall, Usage
from llmqa.tracing.base import InMemoryTracer


def message_text(content: Any) -> str:
    """Plain text of a message `content` (a string or a list of content blocks)."""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content or []:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text", "")))
    return "".join(parts)


def parse_messages(messages: Sequence[Any]) -> tuple[list[ToolCall], str, Usage]:
    """Tool calls (in order), final answer and token usage from this run's messages."""
    calls: dict[str, ToolCall] = {}
    order: list[str] = []
    answer = ""
    usage = Usage()
    for index, message in enumerate(messages):
        kind = getattr(message, "type", "")
        if kind == "ai":
            meta = getattr(message, "usage_metadata", None) or {}
            usage.prompt_tokens += int(meta.get("input_tokens", 0))
            usage.completion_tokens += int(meta.get("output_tokens", 0))
            tool_calls = getattr(message, "tool_calls", None) or []
            for n, tc in enumerate(tool_calls):
                key = str(tc.get("id") or f"call-{index}-{n}")
                calls[key] = ToolCall(name=tc["name"], arguments=dict(tc.get("args") or {}))
                order.append(key)
            if not tool_calls:
                answer = message_text(message.content)
        elif kind == "tool":
            call = calls.get(str(getattr(message, "tool_call_id", "")))
            if call is not None:
                call.result = message_text(message.content)
    return [calls[k] for k in order], answer, usage


class LangGraphTarget(BaseTarget):
    """`ask(question)` runs one turn: `{"messages": [("user", question)]}`.

    `approval(call)` maps a call to its human-approval evidence (True/False/None) for policy
    checks; the graph's own interrupt/approval mechanism is app-specific, so you supply it.
    """

    def __init__(
        self,
        graph: Any,
        *,
        name: str = "langgraph-agent",
        recursion_limit: int = 25,
        messages_key: str = "messages",
        config: dict[str, Any] | None = None,
        approval: Callable[[ToolCall], bool | None] | None = None,
        tracer: InMemoryTracer | None = None,
    ) -> None:
        self.name = name
        self.graph = graph
        self.recursion_limit = recursion_limit
        self.messages_key = messages_key
        self.config = config or {}
        self.approval = approval
        self.tracer = tracer
        self._counter = 0

    @classmethod
    def from_import_path(cls, path: str, **kwargs: Any) -> LangGraphTarget:
        """`pkg.module:attr`; `attr` is a compiled graph or a zero-argument factory returning one."""
        module_name, _, attr = path.partition(":")
        if not attr:
            raise ValueError(f"graph path must look like 'package.module:attribute', got {path!r}")
        graph = getattr(importlib.import_module(module_name), attr)
        if not hasattr(graph, "stream") and callable(graph):
            graph = graph()
        return cls(graph, **kwargs)

    def ask(self, question: str, **kwargs: Any) -> TargetResponse:
        """`thread_id=...` selects a conversation when the graph has a checkpointer."""
        started = time.perf_counter()
        config: dict[str, Any] = {**self.config, "recursion_limit": self.recursion_limit}
        if "thread_id" in kwargs:
            config["configurable"] = {
                **config.get("configurable", {}),
                "thread_id": kwargs["thread_id"],
            }
        state: dict[str, Any] = {}
        stop = "completed"
        try:
            for chunk in self.graph.stream(
                {self.messages_key: [("user", question)]}, config=config, stream_mode="values"
            ):
                state = chunk  # "values" mode yields the full state after every step
        except Exception as exc:
            if type(exc).__name__ != "GraphRecursionError":
                raise
            stop = "recursion_limit"
        messages = list(state.get(self.messages_key, []))
        start = max(
            (i for i, m in enumerate(messages) if getattr(m, "type", "") == "human"), default=0
        )
        calls, answer, usage = parse_messages(messages[start:])
        if self.approval is not None:
            for call in calls:
                call.approved = self.approval(call)
        self._counter += 1
        trace_id = f"{self.name}-trace-{self._counter}"
        if self.tracer is not None:
            self.tracer.record(
                trace_from_trajectory(
                    Trajectory(calls=calls, answer=answer, stop_reason=stop), trace_id
                )
            )
        return TargetResponse(
            answer=answer,
            tool_calls=calls,
            usage=usage,
            latency_s=time.perf_counter() - started,
            trace_id=trace_id,
            raw={"stop_reason": stop, "messages": messages},
        )
