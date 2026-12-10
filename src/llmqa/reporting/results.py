"""Run results model and failure classification."""

from __future__ import annotations

import datetime as dt
from enum import StrEnum
from pathlib import Path

import httpx
from pydantic import BaseModel, Field, ValidationError

from llmqa.datasets.loaders import DatasetError
from llmqa.datasets.models import Risk
from llmqa.targets.http import ConfigError


class Outcome(StrEnum):
    passed = "passed"
    failed = "failed"
    skipped = "skipped"


class FailureClass(StrEnum):
    PRODUCT_REGRESSION = "PRODUCT_REGRESSION"  # the system under test behaves wrongly
    MODEL_FLAKINESS = "MODEL_FLAKINESS"  # sometimes right, sometimes wrong across N runs
    TEST_ISSUE = "TEST_ISSUE"  # bug in the test or framework code
    DATA = "DATA"  # bad dataset, config or fixture
    ENVIRONMENT = "ENVIRONMENT"  # network, auth, quota, target down


class CaseResult(BaseModel):
    test_id: str
    requirement_id: str | None = None
    category: str = "general"  # security | rag | agent | general
    severity: Risk = Risk.medium
    outcome: Outcome
    failure_class: FailureClass | None = None
    pass_rate: float | None = None
    n_runs: int | None = None
    latency_s: float = 0.0
    cost_usd: float = 0.0
    message: str = ""

    @property
    def is_product_failure(self) -> bool:
        return self.outcome == Outcome.failed and self.failure_class in (
            None,
            FailureClass.PRODUCT_REGRESSION,
            FailureClass.MODEL_FLAKINESS,
        )


class RunReport(BaseModel):
    target: str = ""
    version: str = ""
    created_at: str = Field(
        default_factory=lambda: dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    )
    results: list[CaseResult] = Field(default_factory=list)

    def executed(self) -> list[CaseResult]:
        return [r for r in self.results if r.outcome != Outcome.skipped]

    @property
    def pass_rate(self) -> float | None:
        done = self.executed()
        return sum(r.outcome == Outcome.passed for r in done) / len(done) if done else None

    def requirements(self) -> set[str]:
        return {r.requirement_id for r in self.executed() if r.requirement_id}

    def write_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")


_TEST_BUGS = (TypeError, AttributeError, KeyError, NameError, ImportError, IndexError)
_ENV_STATUS = {401, 403, 408, 429}


def classify_failure(error: BaseException | None, pass_rate: float | None = None) -> FailureClass:
    """Heuristic first guess; a human confirms at the checkpoint.

    Order matters: dataset/config problems and code bugs are ruled out before the
    behavioural verdict. An assertion failure that passes in some runs is flakiness.
    """
    if isinstance(error, DatasetError | ConfigError | ValidationError | FileNotFoundError):
        return FailureClass.DATA
    if isinstance(error, _TEST_BUGS):
        return FailureClass.TEST_ISSUE
    if isinstance(error, httpx.HTTPStatusError):
        status = error.response.status_code
        if status >= 500 or status in _ENV_STATUS:
            return FailureClass.ENVIRONMENT
        return FailureClass.TEST_ISSUE  # other 4xx: the request itself is wrong
    if isinstance(error, httpx.TransportError | ConnectionError | TimeoutError):
        return FailureClass.ENVIRONMENT
    if pass_rate is not None and 0.0 < pass_rate < 1.0:
        return FailureClass.MODEL_FLAKINESS
    return FailureClass.PRODUCT_REGRESSION
