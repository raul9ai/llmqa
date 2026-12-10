"""Generic REST chat-endpoint adapter configured from YAML (no code per client)."""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any

import httpx
import yaml
from pydantic import BaseModel, Field

from llmqa.targets.base import BaseTarget, RetrievedDoc, TargetResponse, ToolCall, Usage

_ENV = re.compile(r"\$\{(\w+)\}")


class ConfigError(ValueError):
    """Bad target configuration (classified as a DATA failure)."""


class ResponseMap(BaseModel):
    """Dotted paths into the JSON response, e.g. `data.answer` or `sources[0].text`."""

    answer: str = "answer"
    contexts: str | None = None
    context_id: str = "id"
    context_text: str = "text"
    context_score: str = "score"
    citations: str | None = None
    tool_calls: str | None = None
    trace_id: str | None = None
    prompt_tokens: str | None = None
    completion_tokens: str | None = None
    cost_usd: str | None = None


class HttpTargetConfig(BaseModel):
    name: str = "http-target"
    base_url: str
    path: str = "/chat"
    method: str = "POST"
    headers: dict[str, str] = Field(default_factory=dict)
    request_template: dict[str, Any] = Field(default_factory=lambda: {"message": "{question}"})
    response_map: ResponseMap = Field(default_factory=ResponseMap)
    timeout_s: float = 30.0


def expand_env(value: str) -> str:
    """Replace `${VAR}` from the environment; a missing variable is a configuration error."""

    def repl(match: re.Match[str]) -> str:
        key = match.group(1)
        if key not in os.environ:
            raise ConfigError(f"environment variable {key} is not set")
        return os.environ[key]

    return _ENV.sub(repl, value)


def get_path(obj: Any, path: str) -> Any:
    """Minimal dotted/indexed lookup. Returns None when any segment is missing."""
    cur = obj
    for part in re.findall(r"[^.\[\]]+", path):
        if isinstance(cur, list) and part.isdigit():
            idx = int(part)
            cur = cur[idx] if idx < len(cur) else None
        elif isinstance(cur, dict):
            cur = cur.get(part)
        else:
            return None
        if cur is None:
            return None
    return cur


def _render(template: Any, question: str) -> Any:
    if isinstance(template, str):
        return template.replace("{question}", question)
    if isinstance(template, dict):
        return {k: _render(v, question) for k, v in template.items()}
    if isinstance(template, list):
        return [_render(v, question) for v in template]
    return template


def _num(value: Any, cast: type[int] | type[float]) -> Any:
    try:
        return cast(value) if value is not None else cast(0)
    except (TypeError, ValueError):
        return cast(0)


def parse_response(payload: Any, cfg: ResponseMap) -> TargetResponse:
    answer = get_path(payload, cfg.answer)
    if answer is None:
        raise ValueError(f"answer not found at path '{cfg.answer}' in response")
    contexts: list[RetrievedDoc] = []
    for i, item in enumerate((get_path(payload, cfg.contexts) if cfg.contexts else None) or []):
        if isinstance(item, dict):
            score = item.get(cfg.context_score)
            contexts.append(
                RetrievedDoc(
                    id=str(item.get(cfg.context_id, i)),
                    text=str(item.get(cfg.context_text, "")),
                    score=float(score) if score is not None else None,
                    metadata={
                        k: v
                        for k, v in item.items()
                        if k not in {cfg.context_id, cfg.context_text, cfg.context_score}
                    },
                )
            )
        else:
            contexts.append(RetrievedDoc(id=str(i), text=str(item)))
    raw_citations = (get_path(payload, cfg.citations) if cfg.citations else None) or []
    citations = [
        str(c.get(cfg.context_id, c)) if isinstance(c, dict) else str(c) for c in raw_citations
    ]
    calls = [
        ToolCall(
            name=str(t.get("name", "")), arguments=t.get("arguments") or {}, result=t.get("result")
        )
        for t in ((get_path(payload, cfg.tool_calls) if cfg.tool_calls else None) or [])
        if isinstance(t, dict)
    ]
    trace_id = get_path(payload, cfg.trace_id) if cfg.trace_id else None
    return TargetResponse(
        answer=str(answer),
        contexts=contexts,
        citations=citations,
        tool_calls=calls,
        usage=Usage(
            prompt_tokens=_num(
                get_path(payload, cfg.prompt_tokens) if cfg.prompt_tokens else None, int
            ),
            completion_tokens=_num(
                get_path(payload, cfg.completion_tokens) if cfg.completion_tokens else None, int
            ),
            cost_usd=_num(get_path(payload, cfg.cost_usd) if cfg.cost_usd else None, float),
        ),
        trace_id=str(trace_id) if trace_id is not None else None,
        raw=payload,
    )


class HttpTarget(BaseTarget):
    def __init__(
        self, config: HttpTargetConfig, transport: httpx.BaseTransport | None = None
    ) -> None:
        self.config = config
        self.name = config.name
        self._transport = transport

    @classmethod
    def from_yaml(
        cls, path: str | Path, transport: httpx.BaseTransport | None = None
    ) -> HttpTarget:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls(HttpTargetConfig.model_validate(data), transport=transport)

    def _request_args(self, question: str) -> dict[str, Any]:
        cfg = self.config
        return {
            "method": cfg.method,
            "url": expand_env(cfg.base_url).rstrip("/") + "/" + cfg.path.lstrip("/"),
            "headers": {k: expand_env(v) for k, v in cfg.headers.items()},
            "json": _render(cfg.request_template, question),
        }

    def ask(self, question: str, **kwargs: Any) -> TargetResponse:
        args = self._request_args(question)
        started = time.perf_counter()
        with httpx.Client(timeout=self.config.timeout_s, transport=self._transport) as client:
            resp = client.request(**args)
        latency = time.perf_counter() - started
        resp.raise_for_status()
        out = parse_response(resp.json(), self.config.response_map)
        out.latency_s = latency
        return out

    async def aask(self, question: str, **kwargs: Any) -> TargetResponse:
        args = self._request_args(question)
        started = time.perf_counter()
        async with httpx.AsyncClient(
            timeout=self.config.timeout_s, transport=self._transport
        ) as client:
            resp = await client.request(**args)
        latency = time.perf_counter() - started
        resp.raise_for_status()
        out = parse_response(resp.json(), self.config.response_map)
        out.latency_s = latency
        return out
