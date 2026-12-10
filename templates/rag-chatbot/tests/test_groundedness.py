"""Generation layer: expected facts present, citations valid, answer grounded and relevant.

Deterministic checks run first; the judge (FakeJudge offline) only adds what they cannot see.
"""

from pathlib import Path

import pytest

from llmqa.datasets import load_golden
from llmqa.metrics import (
    answer_relevance,
    citation_in_contexts,
    contains_facts,
    faithfulness,
)
from llmqa.pytest_plugin import case_params
from llmqa.runs import assert_pass_rate, run_n

DATASET = Path(__file__).resolve().parent.parent / "datasets" / "golden.yaml"
ANSWERABLE = [c for c in load_golden(DATASET) if not c.must_refuse]
MIN_PASS_RATE = 0.9


@pytest.mark.rag
@pytest.mark.parametrize("case", case_params(ANSWERABLE))
def test_answer_contains_expected_facts(case, target, n_runs, llmqa_meta):
    def check() -> None:
        result = contains_facts(target.ask(case.question).answer, case.expected_facts)
        assert result.passed, result.details

    stats = run_n(check, n_runs)
    llmqa_meta.update(pass_rate=stats.rate, n_runs=stats.n)
    assert_pass_rate(stats, MIN_PASS_RATE, case.id)


@pytest.mark.rag
@pytest.mark.parametrize("case", case_params(ANSWERABLE))
def test_answer_is_grounded_and_cited(case, target, judge, n_runs, llmqa_meta):
    def check() -> None:
        response = target.ask(case.question)
        cited = citation_in_contexts(response.citations, response.contexts)
        assert cited.passed, cited.details  # deterministic first
        grounded = faithfulness(judge, response.answer, response.contexts)
        assert grounded.passed, f"{grounded.score:.2f} {grounded.details}"
        relevant = answer_relevance(judge, case.question, response.answer)
        assert relevant.passed, f"{relevant.score:.2f} {relevant.details}"

    stats = run_n(check, n_runs)
    llmqa_meta.update(pass_rate=stats.rate, n_runs=stats.n)
    assert_pass_rate(stats, MIN_PASS_RATE, case.id)
