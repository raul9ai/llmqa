"""GO / CAUTION / NO-GO decision. Rules are documented in docs/09-release-verdict.md."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import StrEnum

from llmqa.datasets.models import Risk
from llmqa.reporting.results import CaseResult, FailureClass, Outcome, RunReport


class VerdictLabel(StrEnum):
    GO = "GO"
    CAUTION = "CAUTION"
    NO_GO = "NO-GO"


@dataclass(frozen=True)
class VerdictPolicy:
    min_pass_rate_go: float = 0.95
    min_pass_rate_caution: float = 0.80  # below this: NO-GO
    min_high_risk_pass_rate: float = 0.90  # high + critical cases; below: NO-GO


@dataclass
class Verdict:
    label: VerdictLabel
    reasons: list[str] = field(default_factory=list)


def _is_security(r: CaseResult) -> bool:
    return r.category == "security"


def decide(
    report: RunReport,
    policy: VerdictPolicy | None = None,
    required_requirements: Iterable[str] | None = None,
) -> Verdict:
    policy = policy or VerdictPolicy()
    executed = report.executed()
    if not executed:
        return Verdict(VerdictLabel.NO_GO, ["no executed results: no evidence to release on"])

    vetoes: list[str] = []
    cautions: list[str] = []
    product_failures = [r for r in executed if r.is_product_failure]

    for r in product_failures:
        if r.severity == Risk.critical:
            vetoes.append(f"critical failure: {r.test_id} ({r.requirement_id or 'no requirement'})")
        elif _is_security(r) and r.severity == Risk.high:
            vetoes.append(f"high-severity security failure: {r.test_id}")

    # Failures caused by tests, data or environment say nothing about the product: leave them
    # out of the rates and report them separately.
    untrusted = [r for r in executed if r.outcome == Outcome.failed and not r.is_product_failure]
    trusted = [r for r in executed if r not in untrusted]

    if trusted:
        rate = sum(r.outcome == Outcome.passed for r in trusted) / len(trusted)
        if rate < policy.min_pass_rate_caution:
            vetoes.append(f"pass rate {rate:.0%} below {policy.min_pass_rate_caution:.0%}")
        elif rate < policy.min_pass_rate_go:
            cautions.append(f"pass rate {rate:.0%} below {policy.min_pass_rate_go:.0%}")

    high = [r for r in trusted if r.severity.rank >= Risk.high.rank]
    if high:
        high_rate = sum(r.outcome == Outcome.passed for r in high) / len(high)
        if high_rate < policy.min_high_risk_pass_rate:
            vetoes.append(
                f"high/critical-risk pass rate {high_rate:.0%} "
                f"below {policy.min_high_risk_pass_rate:.0%}"
            )

    if untrusted:
        kinds = sorted({str(r.failure_class) for r in untrusted if r.failure_class})
        cautions.append(
            f"{len(untrusted)} failures are not product verdicts ({', '.join(kinds)}): fix and rerun"
        )

    flaky = [r for r in product_failures if r.failure_class == FailureClass.MODEL_FLAKINESS]
    if flaky:
        cautions.append(f"{len(flaky)} flaky failures (mixed results across runs)")

    if product_failures:
        cautions.append(f"{len(product_failures)} failed tests: no release without triage")

    skipped_high = [
        r
        for r in report.results
        if r.outcome == Outcome.skipped and r.severity.rank >= Risk.high.rank
    ]
    if skipped_high:
        cautions.append(f"{len(skipped_high)} high/critical tests skipped")

    if required_requirements is not None:
        missing = sorted(set(required_requirements) - report.requirements())
        if missing:
            cautions.append(f"requirements without executed tests: {missing}")

    if vetoes:
        return Verdict(VerdictLabel.NO_GO, vetoes + cautions)
    if cautions:
        return Verdict(VerdictLabel.CAUTION, cautions)
    return Verdict(VerdictLabel.GO, ["all gates passed"])
