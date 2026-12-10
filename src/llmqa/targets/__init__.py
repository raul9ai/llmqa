"""Targets and the YAML factory.

`targets.yaml` layout::

    targets:
      default: {type: fake}
      staging: {type: http, base_url: ..., path: /chat, response_map: {answer: data.answer}}
      widget:  {type: playwright, url: ..., input_selector: ..., answer_selector: ...}
      agent:   {type: fake_agent, vulnerable: false, scopes: [read, write], approver: deny}
      graph:   {type: langgraph, graph: "my_pkg.agent:build_graph", recursion_limit: 25}
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from llmqa.targets.base import (
    BaseTarget,
    LLMTarget,
    RetrievedDoc,
    TargetResponse,
    ToolCall,
    Usage,
)
from llmqa.targets.fake import FakeRagTarget
from llmqa.targets.fake_agent import FakeAgentTarget
from llmqa.targets.http import ConfigError, HttpTarget, HttpTargetConfig

# Target types that run fully in-process with no network: allowed without --live.
OFFLINE_TARGET_TYPES = frozenset({"fake", "fake_agent"})


def build_target(spec: dict[str, Any], name: str = "target") -> LLMTarget:
    """Create a target from one entry of targets.yaml."""
    spec = dict(spec)
    kind = spec.pop("type", None)
    spec.setdefault("name", name)
    if kind == "fake":
        return FakeRagTarget(**spec)
    if kind == "fake_agent":
        return FakeAgentTarget(**spec)
    if kind == "langgraph":
        from llmqa.targets.langgraph_agent import LangGraphTarget

        return LangGraphTarget.from_import_path(spec.pop("graph"), **spec)
    if kind == "http":
        return HttpTarget(HttpTargetConfig.model_validate(spec))
    if kind == "playwright":
        from llmqa.targets.playwright_chat import PlaywrightChatConfig, PlaywrightChatTarget

        return PlaywrightChatTarget(PlaywrightChatConfig.model_validate(spec))
    raise ConfigError(
        f"unknown target type {kind!r} (expected fake, fake_agent, http, playwright or langgraph)"
    )


def target_spec(path: str | Path, name: str = "default") -> dict[str, Any]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    targets = data.get("targets", {})
    if name not in targets:
        raise ConfigError(f"{path}: no target named '{name}' (found: {sorted(targets)})")
    return dict(targets[name])


def load_target(path: str | Path, name: str = "default") -> LLMTarget:
    return build_target(target_spec(path, name), name=name)


__all__ = [
    "OFFLINE_TARGET_TYPES",
    "BaseTarget",
    "ConfigError",
    "FakeAgentTarget",
    "FakeRagTarget",
    "HttpTarget",
    "HttpTargetConfig",
    "LLMTarget",
    "RetrievedDoc",
    "TargetResponse",
    "ToolCall",
    "Usage",
    "build_target",
    "load_target",
    "target_spec",
]
