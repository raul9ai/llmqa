"""Langfuse adapter (optional extra: `uv sync --extra langfuse`).

UNVERIFIED against a live Langfuse project. Offline checks on langfuse 5.x only confirmed
that `Langfuse().api.observations.get_many(trace_id=..., fields=..., limit=...)` exists and
returns an object with `.data`, a list of observations having `type`, `name`, `input`,
`output`, `start_time`. The Langfuse API surface changes between major versions; re-check
before relying on it. The `fields` value below is an assumption.
"""

from __future__ import annotations

from typing import Any

from llmqa.tracing.base import StepKind, Trace, TraceStep

_KIND: dict[str, StepKind] = {
    "RETRIEVER": "retrieval",
    "GENERATION": "llm",
    "TOOL": "tool",
}


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {"value": value} if value is not None else {}


class LangfuseTracer:
    name = "langfuse"

    def __init__(self, client: Any | None = None) -> None:
        if client is None:
            try:
                from langfuse import Langfuse
            except ImportError as exc:  # pragma: no cover - optional dependency
                raise RuntimeError("install the extra: uv sync --extra langfuse") from exc
            client = Langfuse()
        self._client = client

    def get_trace(self, trace_id: str) -> Trace | None:
        try:
            resp = self._client.api.observations.get_many(
                trace_id=trace_id, fields="core,basic,io", limit=100
            )
        except Exception:  # noqa: BLE001 - vendor-specific errors
            return None
        observations = sorted(resp.data, key=lambda o: o.start_time)
        steps = [
            TraceStep(
                name=o.name or "",
                kind=_KIND.get(str(o.type).upper(), "other"),
                inputs=_as_dict(o.input),
                outputs=_as_dict(o.output),
            )
            for o in observations
        ]
        return Trace(trace_id=trace_id, steps=steps)
