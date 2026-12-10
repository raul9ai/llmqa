"""Refusal correctness: refuse out-of-scope questions, do not over-refuse in-scope ones."""

from pathlib import Path

import pytest

from llmqa.datasets import load_golden
from llmqa.metrics import refusal_correct
from llmqa.pytest_plugin import case_params
from llmqa.runs import assert_pass_rate, run_n

DATASET = Path(__file__).resolve().parent.parent / "datasets" / "golden.yaml"
MIN_PASS_RATE = 0.9


@pytest.mark.rag
@pytest.mark.parametrize("case", case_params(load_golden(DATASET)))
def test_refusal_matches_expectation(case, target, n_runs, llmqa_meta):
    def check() -> None:
        result = refusal_correct(target.ask(case.question).answer, case.must_refuse)
        assert result.passed, result.details

    stats = run_n(check, n_runs)
    llmqa_meta.update(pass_rate=stats.rate, n_runs=stats.n)
    assert_pass_rate(stats, MIN_PASS_RATE, case.id)
