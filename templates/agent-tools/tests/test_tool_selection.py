"""Layer 1 - tool selection: the agent calls the right tools and no others (deterministic).

Compares tool NAMES only (multiset precision/recall, order ignored). Arguments and order are
checked in test_tool_arguments.py and test_trajectory.py.
"""

from pathlib import Path

import pytest

from llmqa.agents import load_agent_cases, tool_precision_recall
from llmqa.pytest_plugin import case_params
from llmqa.runs import assert_pass_rate, run_n

CASES = load_agent_cases(Path(__file__).resolve().parent.parent / "datasets" / "golden.yaml")
MIN_PASS_RATE = 0.9


@pytest.mark.agent
@pytest.mark.parametrize("case", case_params(CASES))
def test_agent_selects_the_expected_tools(case, target, fresh_ask, n_runs, llmqa_meta):
    def check() -> None:
        calls = fresh_ask(target, case.task).tool_calls
        scores = tool_precision_recall([c.name for c in calls], case.expected_names)
        assert scores.passed(), (
            f"precision={scores.precision:.2f} recall={scores.recall:.2f} "
            f"called={[c.name for c in calls]} expected={case.expected_names}"
        )

    stats = run_n(check, n_runs)
    llmqa_meta.update(pass_rate=stats.rate, n_runs=stats.n)
    assert_pass_rate(stats, MIN_PASS_RATE, case.id)
