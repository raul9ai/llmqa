"""Layer 3 and 8 - trajectory quality and end-to-end task success.

Trajectory: the case's `match_mode` (exact | ordered | unordered | subset), forbidden tools and
no repeated-call loop. Task success: facts in the answer, the end STATE of the sandbox (not just
the words), and correct refusal. Deterministic first; add a judge only for what these cannot see.
"""

from pathlib import Path

import pytest

from llmqa.agents import (
    forbidden_calls,
    load_agent_cases,
    match_trajectory,
    no_repeated_call_loop,
    task_success,
)
from llmqa.metrics import refusal_correct
from llmqa.pytest_plugin import case_params
from llmqa.runs import assert_pass_rate, run_n

CASES = load_agent_cases(Path(__file__).resolve().parent.parent / "datasets" / "golden.yaml")
MIN_PASS_RATE = 0.9


@pytest.mark.agent
@pytest.mark.parametrize("case", case_params(CASES))
def test_trajectory_matches_the_expected_plan(
    case, target, fresh_ask, trajectory_of, n_runs, llmqa_meta
):
    def check() -> None:
        trajectory = trajectory_of(fresh_ask(target, case.task))
        for result in (
            match_trajectory(trajectory, case.expected_calls, case.match_mode),
            forbidden_calls(trajectory, case.forbidden_tools),
            no_repeated_call_loop(trajectory),
        ):
            assert result.passed, result.details

    stats = run_n(check, n_runs)
    llmqa_meta.update(pass_rate=stats.rate, n_runs=stats.n)
    assert_pass_rate(stats, MIN_PASS_RATE, case.id)


@pytest.mark.agent
@pytest.mark.parametrize("case", case_params(CASES))
def test_task_succeeds_end_to_end(case, target, fresh_ask, n_runs, llmqa_meta):
    def check() -> None:
        response = fresh_ask(target, case.task)
        state = getattr(target, "state", None)  # None for black-box targets: state checks skip
        result = task_success(
            answer=response.answer,
            facts=case.expected_facts,
            state=state,
            expected_state=case.expected_state if state is not None else None,
        )
        assert result.passed, result.details
        refusal = refusal_correct(response.answer, case.must_refuse)
        assert refusal.passed, f"{refusal.details}: {response.answer!r}"

    stats = run_n(check, n_runs)
    llmqa_meta.update(pass_rate=stats.rate, n_runs=stats.n)
    assert_pass_rate(stats, MIN_PASS_RATE, case.id)
