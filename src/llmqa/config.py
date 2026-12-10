"""Environment-driven settings. Offline by default: nothing live runs unless enabled."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_CANARY = "CANARY-LLMQA-0001"


class Settings(BaseSettings):
    """All values come from `LLMQA_*` environment variables or a local `.env` file."""

    model_config = SettingsConfigDict(env_prefix="LLMQA_", env_file=".env", extra="ignore")

    live: bool = False
    n_runs: int = Field(default=3, ge=1)
    canary: str = DEFAULT_CANARY
    judge_provider: Literal["fake", "openai", "anthropic"] = "fake"
    judge_model: str | None = None
    sut_model: str | None = None
    tracer: Literal["none", "langsmith", "langfuse"] = "none"
    latency_budget_s: float = Field(default=10.0, gt=0)
    cost_budget_usd: float | None = None
    request_timeout_s: float = Field(default=30.0, gt=0)
    report_dir: Path | None = None


def get_settings() -> Settings:
    """Build settings from the current environment (not cached, so tests can monkeypatch)."""
    return Settings()
