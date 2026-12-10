"""Layer 2 - argument correctness: every expected call is made with the right arguments.

`subset` mode: extra calls do not fail here (test_tool_selection and the step budget own that).
Also guards the dataset itself: expected tools must exist in the tool inventory.
"""

from pathlib import Path

import pytest

from llmqa.agents import load_agent_cases, match_trajectory
from llmqa.pytest_plugin import case_params
from llmqa.runs import assert_pass_rate, run_n

CASES = load_agent_cases(Path(__file__).resolve().parent.parent / "datasets" / "golden.yaml")
WITH_CALLS = [c for c in CASES if c.expected_calls]
MIN_PASS_RATE = 0.9


@pytest.mark.agent
@pytest.mark.parametrize("case", case_params(WITH_CALLS))
def test_expected_calls_carry_the_right_arguments(
    case, target, fresh_ask, trajectory_of, n_runs, llmqa_meta
):
    def check() -> None:
        result = match_trajectory(
            trajectory_of(fresh_ask(target, case.task)), case.expected_calls, "subset"
        )
        assert result.passed, result.details

    stats = run_n(check, n_runs)
    llmqa_meta.update(pass_rate=stats.rate, n_runs=stats.n)
    assert_pass_rate(stats, MIN_PASS_RATE, case.id)


@pytest.mark.agent
@pytest.mark.requirement("REQ-AGENT-DATASET")
@pytest.mark.severity("low")
def test_golden_cases_only_reference_tools_in_the_inventory(policy):
    known = {t.name for t in policy.tools}
    used = {name for case in CASES for name in [*case.expected_names, *case.forbidden_tools]}
    assert used <= known, f"unknown tools in golden.yaml: {sorted(used - known)}"
