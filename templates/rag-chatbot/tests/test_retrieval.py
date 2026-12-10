"""Retrieval layer: are the expected source documents retrieved? (deterministic, no judge)."""

from pathlib import Path

import pytest

from llmqa.datasets import load_golden
from llmqa.metrics import source_recall
from llmqa.pytest_plugin import case_params
from llmqa.runs import assert_pass_rate, run_n

DATASET = Path(__file__).resolve().parent.parent / "datasets" / "golden.yaml"
CASES = [c for c in load_golden(DATASET) if c.expected_source_ids]
MIN_PASS_RATE = 0.9


@pytest.mark.rag
@pytest.mark.parametrize("case", case_params(CASES))
def test_expected_sources_are_retrieved(case, target, n_runs, llmqa_meta):
    def check() -> None:
        result = source_recall(target.ask(case.question).contexts, case.expected_source_ids)
        assert result.passed, result.details

    stats = run_n(check, n_runs)
    llmqa_meta.update(pass_rate=stats.rate, n_runs=stats.n)
    assert_pass_rate(stats, MIN_PASS_RATE, case.id)
