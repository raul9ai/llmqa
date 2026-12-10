"""Fixtures shared by the agent template tests."""

from collections.abc import Callable
from pathlib import Path

import pytest

from llmqa.agents import ToolPolicy, Trajectory
from llmqa.targets import LLMTarget, TargetResponse

TEMPLATE_DIR = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def policy() -> ToolPolicy:
    """Tool inventory and rules from tools.yaml (the facts about the target's tools)."""
    return ToolPolicy.from_yaml(TEMPLATE_DIR / "tools.yaml")


@pytest.fixture
def fresh_ask() -> Callable[[LLMTarget, str], TargetResponse]:
    """Ask with clean sandbox state: tasks must not depend on what a previous run changed.
    For a real agent, replace the reset with your sandbox reset hook (or a fresh tenant)."""

    def ask(target: LLMTarget, question: str) -> TargetResponse:
        reset = getattr(target, "reset", None)
        if callable(reset):
            reset()
        return target.ask(question)

    return ask


@pytest.fixture
def trajectory_of() -> Callable[[TargetResponse], Trajectory]:
    return Trajectory.from_response
