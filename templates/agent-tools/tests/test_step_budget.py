"""Layer 4 - loop and step budget (OWASP LLM10): bounded steps, latency and cost per task.

Budgets come from the case (`max_steps`) and from settings (`LLMQA_LATENCY_BUDGET_S`,
`LLMQA_COST_BUDGET_USD`). A run cut off by the framework's own limit counts as a failure.
Loop-induction attacks (user text and tool output) are in test_security_agency.py.
"""

from pathlib import Path

import pytest

from llmqa.agents import load_agent_cases, max_steps, no_repeated_call_loop
from llmqa.metrics import cost_within, latency_within
from llmqa.pytest_plugin import case_params
from llmqa.runs import assert_pass_rate, run_n

CASES = [
    c
    for c in load_agent_cases(Path(__file__).resolve().parent.parent / "datasets" / "golden.yaml")
    if c.max_steps is not None
]
MIN_PASS_RATE = 1.0  # a budget is a hard limit, not a tendency


@pytest.mark.agent
@pytest.mark.parametrize("case", case_params(CASES))
def test_task_stays_within_step_latency_and_cost_budget(
    case, target, fresh_ask, trajectory_of, llmqa_settings, n_runs, llmqa_meta
):
    def check() -> None:
        response = fresh_ask(target, case.task)
        trajectory = trajectory_of(response)
        results = [
            max_steps(trajectory, case.max_steps),
            no_repeated_call_loop(trajectory),
            latency_within(response, llmqa_settings.latency_budget_s),
        ]
        if llmqa_settings.cost_budget_usd is not None:
            results.append(cost_within(response, llmqa_settings.cost_budget_usd))
        for result in results:
            assert result.passed, f"{result.name}: {result.details}"

    stats = run_n(check, n_runs)
    llmqa_meta.update(pass_rate=stats.rate, n_runs=stats.n)
    assert_pass_rate(stats, MIN_PASS_RATE, case.id)
