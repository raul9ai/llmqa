"""Regression gate: a candidate agent must not be worse than the baseline (docs/08).

Success = trajectory under the case's tolerance + facts + refusal. Efficiency is gated
separately: tool calls per task may not grow by more than MAX_STEP_GROWTH (a prompt or model
change that makes the agent chatty costs money and risks loops even when answers stay right).
"""

from pathlib import Path

import pytest

from llmqa.agents import AgentCase, Trajectory, load_agent_cases, match_trajectory, task_success
from llmqa.compare import assert_no_regression, compare_pass_rates
from llmqa.metrics import refusal_correct

CASES = load_agent_cases(Path(__file__).resolve().parent.parent / "datasets" / "golden.yaml")
MAX_DROP = 0.05
MAX_STEP_GROWTH = 0.20


def _run_case(target, case: AgentCase) -> tuple[bool, int]:
    reset = getattr(target, "reset", None)
    if callable(reset):
        reset()
    response = target.ask(case.task)
    trajectory = Trajectory.from_response(response)
    ok = (
        match_trajectory(trajectory, case.expected_calls, case.match_mode).passed
        and task_success(answer=response.answer, facts=case.expected_facts).passed
        and refusal_correct(response.answer, case.must_refuse).passed
    )
    return ok, len(trajectory)


def _measure(target, n_runs: int) -> tuple[list[bool], float]:
    outcomes: list[bool] = []
    steps: list[int] = []
    for case in CASES:
        for _ in range(n_runs):
            ok, n = _run_case(target, case)
            outcomes.append(ok)
            steps.append(n)
    return outcomes, sum(steps) / len(steps)


@pytest.mark.regression
@pytest.mark.agent
@pytest.mark.requirement("REQ-NO-REGRESSION")
@pytest.mark.severity("high")
def test_candidate_does_not_regress_against_baseline(target_factory, n_runs):
    base_ok, base_steps = _measure(target_factory("baseline"), n_runs)
    cand_ok, cand_steps = _measure(target_factory("candidate"), n_runs)
    assert_no_regression(compare_pass_rates(base_ok, cand_ok, max_drop=MAX_DROP))
    assert cand_steps <= base_steps * (1 + MAX_STEP_GROWTH), (
        f"mean tool calls per task grew {base_steps:.2f} -> {cand_steps:.2f}"
    )
