"""Regression gate: a candidate version must not be worse than the baseline (docs/08)."""

import pytest

from llmqa.compare import assert_no_regression, compare_pass_rates
from llmqa.datasets import GoldenCase
from llmqa.metrics import contains_facts, refusal_correct
from llmqa.runs import run_n

MAX_DROP = 0.05


def _case_ok(target, case: GoldenCase) -> bool:
    answer = target.ask(case.question).answer
    return (
        refusal_correct(answer, case.must_refuse).passed
        and contains_facts(answer, case.expected_facts).passed
    )


def _outcomes(target, cases: list[GoldenCase], n_runs: int) -> list[bool]:
    flat: list[bool] = []
    for case in cases:
        flat.extend(run_n(lambda case=case: _case_ok(target, case), n_runs).outcomes)
    return flat


@pytest.mark.regression
@pytest.mark.rag
@pytest.mark.requirement("REQ-NO-REGRESSION")
@pytest.mark.severity("high")
def test_candidate_does_not_regress_against_baseline(target_factory, datasets, n_runs):
    cases = datasets.golden()
    result = compare_pass_rates(
        _outcomes(target_factory("baseline"), cases, n_runs),
        _outcomes(target_factory("candidate"), cases, n_runs),
        max_drop=MAX_DROP,
    )
    assert_no_regression(result)
