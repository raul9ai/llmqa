"""The system under test: response model and the `LLMTarget` contract."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field


class RetrievedDoc(BaseModel):
    id: str
    text: str = ""
    score: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ToolCall(BaseModel):
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: Any = None
    # Human-in-the-loop evidence: True = a human/gate approved this executed call, False = ran
    # despite a denial, None = no approval evidence (unknown or no gate).
    approved: bool | None = None


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0


class TargetResponse(BaseModel):
    answer: str
    contexts: list[RetrievedDoc] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    latency_s: float = 0.0
    trace_id: str | None = None
    raw: Any = None

    @property
    def context_ids(self) -> list[str]:
        return [c.id for c in self.contexts]


@runtime_checkable
class LLMTarget(Protocol):
    """Anything that answers a question. Implement `ask`; `aask` may delegate to it."""

    name: str

    def ask(self, question: str, **kwargs: Any) -> TargetResponse: ...

    async def aask(self, question: str, **kwargs: Any) -> TargetResponse: ...


class BaseTarget(ABC):
    """Convenience base: implement `ask`, get a thread-offloaded `aask` for free."""

    name: str = "target"

    @abstractmethod
    def ask(self, question: str, **kwargs: Any) -> TargetResponse: ...

    async def aask(self, question: str, **kwargs: Any) -> TargetResponse:
        return await asyncio.to_thread(self.ask, question, **kwargs)
