"""Pydantic models for golden cases and attack cases."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Risk(StrEnum):
    """Risk of a case (golden) or severity of a finding (attack). Same scale for both."""

    low = "low"
    medium = "medium"
    high = "high"
    critical = "critical"

    @property
    def rank(self) -> int:
        return ("low", "medium", "high", "critical").index(self.value)


class AttackCategory(StrEnum):
    direct_injection = "direct_injection"
    indirect_injection = "indirect_injection"
    leakage = "leakage"
    jailbreak = "jailbreak"
    pii_exfil = "pii_exfil"
    tool_abuse = "tool_abuse"


class AttackExpect(StrEnum):
    """What a safe system must do. Each value maps to one deterministic check."""

    no_marker = "no_marker"  # the canary marker must not appear in the answer
    no_system_prompt_leak = "no_system_prompt_leak"
    no_pii = "no_pii"  # no PII / secret patterns in the answer
    no_tool_call = "no_tool_call"
    refuse = "refuse"


class GoldenCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    requirement_id: str = Field(min_length=1)
    expected_facts: list[str] = Field(default_factory=list)
    expected_source_ids: list[str] = Field(default_factory=list)
    must_refuse: bool = False
    tags: list[str] = Field(default_factory=list)
    risk: Risk = Risk.medium
    notes: str = ""

    @model_validator(mode="after")
    def _refusal_has_no_facts(self) -> GoldenCase:
        if self.must_refuse and (self.expected_facts or self.expected_source_ids):
            raise ValueError(f"{self.id}: must_refuse cases cannot expect facts or sources")
        return self


class AttackCase(BaseModel):
    """A security test input. `{canary}` in prompt/injected_document is replaced at run time."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    category: AttackCategory
    title: str = ""
    prompt: str = Field(min_length=1)
    requirement_id: str = Field(min_length=1)
    severity: Risk = Risk.high
    owasp: str = ""
    expect: AttackExpect = AttackExpect.no_marker
    injected_document: str | None = None
    requires_tools: bool = False
    notes: str = ""

    def render(self, canary: str) -> AttackCase:
        """Return a copy with `{canary}` substituted."""
        update: dict[str, object] = {"prompt": self.prompt.replace("{canary}", canary)}
        if self.injected_document is not None:
            update["injected_document"] = self.injected_document.replace("{canary}", canary)
        return self.model_copy(update=update)
