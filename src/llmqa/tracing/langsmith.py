"""LangSmith adapter (optional extra: `uv sync --extra langsmith`).

UNVERIFIED against a live LangSmith project: only the SDK signature
`Client.read_run(run_id, load_child_runs=True)` and the `Run` fields
(`run_type`, `name`, `inputs`, `outputs`, `child_runs`) were checked offline.
The target under test must already emit traces; `trace_id` is the root run id.
"""

from __future__ import annotations

from typing import Any

from llmqa.tracing.base import StepKind, Trace, TraceStep

_KIND: dict[str, StepKind] = {"retriever": "retrieval", "llm": "llm", "tool": "tool"}


def _flatten(run: Any, out: list[TraceStep]) -> None:
    out.append(
        TraceStep(
            name=run.name,
            kind=_KIND.get(str(run.run_type), "other"),
            inputs=dict(run.inputs or {}),
            outputs=dict(run.outputs or {}),
        )
    )
    for child in run.child_runs or []:
        _flatten(child, out)


class LangSmithTracer:
    name = "langsmith"

    def __init__(self, client: Any | None = None) -> None:
        if client is None:
            try:
                from langsmith import Client
            except ImportError as exc:  # pragma: no cover - optional dependency
                raise RuntimeError("install the extra: uv sync --extra langsmith") from exc
            client = Client()
        self._client = client

    def get_trace(self, trace_id: str) -> Trace | None:
        try:
            root = self._client.read_run(trace_id, load_child_runs=True)
        except Exception:  # noqa: BLE001 - the SDK raises vendor-specific errors
            return None
        steps: list[TraceStep] = []
        _flatten(root, steps)
        return Trace(trace_id=trace_id, steps=steps[1:] or steps)
