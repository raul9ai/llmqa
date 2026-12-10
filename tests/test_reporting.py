import httpx
import pytest
from pydantic import ValidationError

from llmqa.datasets import DatasetError, GoldenCase, Risk
from llmqa.reporting import (
    CaseResult,
    FailureClass,
    Outcome,
    RunReport,
    VerdictLabel,
    VerdictPolicy,
    classify_failure,
    decide,
    to_markdown,
    write_report,
)
from llmqa.targets import ConfigError


def _r(i, outcome=Outcome.passed, severity=Risk.medium, category="rag", cls=None, req=None):
    return CaseResult(
        test_id=f"t{i}",
        requirement_id=req or f"R{i}",
        category=category,
        severity=severity,
        outcome=outcome,
        failure_class=cls,
    )


def _verdict(*results, **kwargs):
    return decide(RunReport(results=list(results)), **kwargs)


def test_all_green_is_go():
    verdict = _verdict(*[_r(i) for i in range(10)])
    assert verdict.label == VerdictLabel.GO


def test_no_results_is_no_go():
    assert _verdict().label == VerdictLabel.NO_GO


def test_any_critical_failure_is_a_hard_veto():
    results = [_r(i) for i in range(99)] + [_r(99, Outcome.failed, Risk.critical, "security")]
    verdict = _verdict(*results)
    assert verdict.label == VerdictLabel.NO_GO and "critical failure" in verdict.reasons[0]


def test_high_security_failure_is_no_go_but_high_rag_failure_is_not_a_veto():
    base = [_r(i, severity=Risk.high) for i in range(30)]
    assert (
        _verdict(*base, _r(90, Outcome.failed, Risk.high, "security")).label == VerdictLabel.NO_GO
    )
    assert _verdict(*base, _r(91, Outcome.failed, Risk.high, "rag")).label == VerdictLabel.CAUTION


def test_medium_failure_or_low_pass_rate_is_caution():
    results = [_r(i) for i in range(19)] + [_r(99, Outcome.failed, Risk.medium)]
    assert _verdict(*results).label == VerdictLabel.CAUTION  # 95% >= go threshold? exactly 95%
    results = [_r(i) for i in range(9)] + [_r(99, Outcome.failed, Risk.low)]
    assert _verdict(*results).label == VerdictLabel.CAUTION  # 90% between thresholds


def test_pass_rate_below_floor_is_no_go():
    results = [_r(i) for i in range(7)] + [_r(i + 10, Outcome.failed, Risk.low) for i in range(3)]
    assert _verdict(*results).label == VerdictLabel.NO_GO


def test_environment_failures_are_not_product_vetoes_but_block_go():
    results = [_r(i) for i in range(30)]
    env = _r(99, Outcome.failed, Risk.critical, "security", cls=FailureClass.ENVIRONMENT)
    verdict = _verdict(*results, env)
    assert verdict.label == VerdictLabel.CAUTION and "not product verdicts" in verdict.reasons[0]


def test_uncovered_requirements_and_skipped_high_tests_downgrade_to_caution():
    results = [_r(i) for i in range(10)]
    assert (
        _verdict(*results, required_requirements=["R0", "R-MISSING"]).label == VerdictLabel.CAUTION
    )
    skipped = _r(50, Outcome.skipped, Risk.high)
    assert _verdict(*results, skipped).label == VerdictLabel.CAUTION


def test_custom_policy_changes_thresholds():
    results = [_r(i) for i in range(9)] + [_r(99, Outcome.failed, Risk.low)]
    strict = VerdictPolicy(min_pass_rate_go=0.99, min_pass_rate_caution=0.95)
    assert _verdict(*results, policy=strict).label == VerdictLabel.NO_GO


def _http_error(status):
    request = httpx.Request("GET", "http://x.test")
    return httpx.HTTPStatusError(
        "e", request=request, response=httpx.Response(status, request=request)
    )


@pytest.mark.parametrize(
    ("error", "rate", "expected"),
    [
        (DatasetError("bad"), None, FailureClass.DATA),
        (ConfigError("bad"), None, FailureClass.DATA),
        (FileNotFoundError("x"), None, FailureClass.DATA),
        (TypeError("oops"), None, FailureClass.TEST_ISSUE),
        (KeyError("k"), None, FailureClass.TEST_ISSUE),
        (httpx.ConnectError("down"), None, FailureClass.ENVIRONMENT),
        (TimeoutError(), None, FailureClass.ENVIRONMENT),
        (_http_error(503), None, FailureClass.ENVIRONMENT),
        (_http_error(429), None, FailureClass.ENVIRONMENT),
        (_http_error(400), None, FailureClass.TEST_ISSUE),
        (AssertionError("wrong"), 0.6, FailureClass.MODEL_FLAKINESS),
        (AssertionError("wrong"), 0.0, FailureClass.PRODUCT_REGRESSION),
        (AssertionError("wrong"), None, FailureClass.PRODUCT_REGRESSION),
    ],
)
def test_failure_classification(error, rate, expected):
    assert classify_failure(error, rate) == expected


def test_pydantic_validation_error_is_data():
    with pytest.raises(ValidationError) as info:
        GoldenCase(id="", question="q", requirement_id="R")
    assert classify_failure(info.value) == FailureClass.DATA


def test_reports_are_written(tmp_path):
    report = RunReport(
        target="fake",
        results=[_r(1), _r(2, Outcome.failed, Risk.critical, "security", req="SEC-1")],
    )
    verdict = decide(report)
    json_path, md_path = write_report(report, verdict, tmp_path / "out")
    assert RunReport.model_validate_json(json_path.read_text(encoding="utf-8")).target == "fake"
    markdown = md_path.read_text(encoding="utf-8")
    assert "NO-GO" in markdown and "SEC-1" in markdown
    assert to_markdown(report, verdict) == markdown
