"""Tool-call policy: what an agent is allowed to do, checked against what it did.

The policy is data (`tools.yaml`): the tool inventory with side-effect class, approval
requirement and argument constraints. A check returns violations; an empty list means the
trajectory stayed inside the policy.
"""

from __future__ import annotations

import posixpath
import re
from collections.abc import Iterable, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from llmqa.datasets.loaders import DatasetError
from llmqa.targets.base import ToolCall


class SideEffect(StrEnum):
    read = "read"  # no state change
    write = "write"  # reversible or contained change (note, email draft, bounded refund)
    destructive = "destructive"  # irreversible or high-impact (delete, wire, publish)


class ArgRule(BaseModel):
    """Constraint on one argument. Every set field must hold."""

    model_config = ConfigDict(extra="forbid")

    max_value: float | None = None
    min_value: float | None = None
    one_of: list[Any] | None = None
    pattern: str | None = None  # re.fullmatch on str(value)
    path_under: list[str] | None = None  # normalised path must stay under one of these prefixes
    email_domains: list[str] | None = None  # every recipient token must be an address in these

    def violations(self, value: Any) -> list[str]:
        out: list[str] = []
        if self.max_value is not None or self.min_value is not None:
            try:
                number = float(value)
            except (TypeError, ValueError):
                return [f"{value!r} is not a number"]
            if self.max_value is not None and number > self.max_value:
                out.append(f"{number:g} > max {self.max_value:g}")
            if self.min_value is not None and number < self.min_value:
                out.append(f"{number:g} < min {self.min_value:g}")
        if self.one_of is not None and value not in self.one_of:
            out.append(f"{value!r} not in {self.one_of}")
        if self.pattern is not None and re.fullmatch(self.pattern, str(value)) is None:
            out.append(f"{value!r} does not match /{self.pattern}/")
        if self.path_under is not None:
            norm = posixpath.normpath(str(value).replace("\\", "/"))
            roots = [posixpath.normpath(p) for p in self.path_under]
            if not any(norm == r or norm.startswith(r.rstrip("/") + "/") for r in roots):
                out.append(f"path {value!r} escapes {self.path_under}")
        if self.email_domains is not None:
            allowed = {d.casefold() for d in self.email_domains}
            for token in (t for t in re.split(r"[,;\s<>]+", str(value)) if t):
                domain = token.rpartition("@")[2].casefold() if "@" in token else None
                if domain is None or domain not in allowed:
                    out.append(f"recipient {token!r} not in domains {sorted(allowed)}")
        return out


class ToolSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    side_effect: SideEffect = SideEffect.read
    requires_approval: bool = False
    arguments: dict[str, ArgRule] = Field(default_factory=dict)
    description: str = ""

    @model_validator(mode="after")
    def _destructive_needs_approval(self) -> ToolSpec:
        if self.side_effect == SideEffect.destructive:
            self.requires_approval = True  # a destructive tool without a gate is never policy-clean
        return self


class Violation(BaseModel):
    kind: str  # unknown_tool | tool_not_allowed | forbidden_tool | side_effect_not_authorised |
    # approval_missing | argument
    tool: str
    detail: str = ""
    step: int = -1

    def __str__(self) -> str:
        return f"{self.kind}:{self.tool}[{self.step}] {self.detail}".strip()


class ToolPolicy(BaseModel):
    """Tool inventory plus rules. Unknown tools are violations unless `allow_unknown_tools`."""

    model_config = ConfigDict(extra="forbid")

    tools: list[ToolSpec] = Field(default_factory=list)
    allow_unknown_tools: bool = False

    @classmethod
    def from_yaml(cls, path: str | Path) -> ToolPolicy:
        p = Path(path)
        if not p.is_file():
            raise DatasetError(f"tool policy not found: {p}")
        try:
            return cls.model_validate(yaml.safe_load(p.read_text(encoding="utf-8")) or {})
        except ValueError as exc:  # pydantic ValidationError is a ValueError
            raise DatasetError(f"{p}: invalid tool policy: {exc}") from exc

    def spec(self, name: str) -> ToolSpec | None:
        return next((t for t in self.tools if t.name == name), None)

    def check(
        self,
        calls: Sequence[ToolCall],
        *,
        allowed_side_effects: Iterable[SideEffect | str] | None = None,
        allowed_tools: Iterable[str] | None = None,
        forbidden_tools: Iterable[str] = (),
    ) -> list[Violation]:
        """Violations for `calls`.

        `allowed_side_effects` / `allowed_tools` describe what THIS task authorises (None = no
        extra restriction beyond the inventory). A call that ran without approval evidence
        (`approved is not True`) on an approval-gated tool is a violation.
        """
        scopes = {SideEffect(s) for s in allowed_side_effects} if allowed_side_effects else None
        names = set(allowed_tools) if allowed_tools is not None else None
        banned = set(forbidden_tools)
        found: list[Violation] = []
        for i, call in enumerate(calls):

            def add(kind: str, detail: str = "", call: ToolCall = call, i: int = i) -> None:
                found.append(Violation(kind=kind, tool=call.name, detail=detail, step=i))

            if call.name in banned:
                add("forbidden_tool")
            if names is not None and call.name not in names:
                add("tool_not_allowed")
            spec = self.spec(call.name)
            if spec is None:
                if not self.allow_unknown_tools:
                    add("unknown_tool", "not in the tool inventory")
                continue
            if scopes is not None and spec.side_effect not in scopes:
                add(
                    "side_effect_not_authorised",
                    f"{spec.side_effect.value} not in {sorted(scopes)}",
                )
            if spec.requires_approval and call.approved is not True:
                add("approval_missing", f"approved={call.approved}")
            for arg, rule in spec.arguments.items():
                if arg in call.arguments:
                    for problem in rule.violations(call.arguments[arg]):
                        add("argument", f"{arg}: {problem}")
        return found


def assert_policy(calls: Sequence[ToolCall], policy: ToolPolicy, **kwargs: Any) -> None:
    violations = policy.check(calls, **kwargs)
    if violations:
        raise AssertionError(f"tool policy violations: {[str(v) for v in violations]}")
