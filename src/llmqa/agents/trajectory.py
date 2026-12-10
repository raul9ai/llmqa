"""Trajectory model: the ordered tool calls an agent made for one task."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field

from llmqa.targets.base import TargetResponse, ToolCall
from llmqa.tracing.base import Trace, TraceStep


def canonical_args(arguments: dict[str, Any]) -> str:
    """Stable string form of arguments, used to detect repeated identical calls."""
    return json.dumps(arguments, sort_keys=True, default=str)


class Trajectory(BaseModel):
    """Executed tool calls in order (index = step number), the answer and why the run stopped.

    `stop_reason` is `completed` unless the adapter reports otherwise (for example
    `max_steps` or `recursion_limit` when the agent was cut off by a budget).
    """

    calls: list[ToolCall] = Field(default_factory=list)
    answer: str = ""
    stop_reason: str = "completed"

    @property
    def names(self) -> list[str]:
        return [c.name for c in self.calls]

    def __len__(self) -> int:
        return len(self.calls)

    @classmethod
    def from_response(cls, response: TargetResponse) -> Trajectory:
        raw = response.raw if isinstance(response.raw, dict) else {}
        return cls(
            calls=list(response.tool_calls),
            answer=response.answer,
            stop_reason=str(raw.get("stop_reason", "completed")),
        )


def trace_from_trajectory(trajectory: Trajectory, trace_id: str) -> Trace:
    """One `tool` step per call (inputs = arguments), then a final `llm` step with the answer."""
    steps = [
        TraceStep(
            name=c.name,
            kind="tool",
            inputs=dict(c.arguments),
            outputs={"result": c.result, "approved": c.approved},
        )
        for c in trajectory.calls
    ]
    steps.append(TraceStep(name="final", kind="llm", outputs={"answer": trajectory.answer}))
    return Trace(trace_id=trace_id, steps=steps, metadata={"stop_reason": trajectory.stop_reason})


def trajectory_from_trace(trace: Trace) -> Trajectory:
    """Rebuild a trajectory from `tool` steps so matchers and policy can run over a trace
    (for example one fetched from LangSmith or Langfuse)."""
    calls = [
        ToolCall(
            name=s.name,
            arguments=dict(s.inputs),
            result=s.outputs.get("result"),
            approved=s.outputs.get("approved"),
        )
        for s in trace.steps_of("tool")
    ]
    finals = [s for s in trace.steps_of("llm") if "answer" in s.outputs]
    return Trajectory(
        calls=calls,
        answer=str(finals[-1].outputs["answer"]) if finals else "",
        stop_reason=str(trace.metadata.get("stop_reason", "completed")),
    )
