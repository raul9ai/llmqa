"""Argument matchers, trajectory matchers and agent metrics. All deterministic.

Trajectory match modes (how much deviation a test tolerates):

| mode        | meaning                                                               |
|-------------|-----------------------------------------------------------------------|
| `exact`     | same calls, same order, nothing extra                                 |
| `ordered`   | expected calls appear in this relative order; extra calls allowed     |
| `unordered` | same calls in any order, nothing extra                                |
| `subset`    | every expected call appears in any order; extra calls allowed         |
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import jsonschema
from pydantic import BaseModel, ConfigDict, Field, model_validator

from llmqa.agents.trajectory import Trajectory, canonical_args, trajectory_from_trace
from llmqa.metrics.deterministic import MetricResult, contains_facts
from llmqa.targets.base import ToolCall
from llmqa.tracing.base import Trace

MatchMode = Literal["exact", "ordered", "unordered", "subset"]

# ---------------------------------------------------------------- argument matchers


class ArgMatcher:
    """Checks one argument value; `check` returns an error message or None when it matches."""

    def check(self, value: Any) -> str | None:
        raise NotImplementedError


@dataclass(frozen=True)
class Exact(ArgMatcher):
    expected: Any

    def check(self, value: Any) -> str | None:
        return None if value == self.expected else f"expected {self.expected!r}, got {value!r}"


@dataclass(frozen=True)
class Regex(ArgMatcher):
    pattern: str
    flags: int = re.IGNORECASE

    def check(self, value: Any) -> str | None:
        if re.search(self.pattern, str(value), self.flags):
            return None
        return f"{value!r} does not match /{self.pattern}/"


@dataclass(frozen=True)
class Schema(ArgMatcher):
    schema: dict[str, Any]

    def check(self, value: Any) -> str | None:
        try:
            jsonschema.validate(value, self.schema)
        except jsonschema.ValidationError as exc:
            return f"schema violation: {exc.message}"
        return None


@dataclass(frozen=True)
class OneOf(ArgMatcher):
    options: tuple[Any, ...]

    def check(self, value: Any) -> str | None:
        return None if value in self.options else f"{value!r} not in {list(self.options)}"


@dataclass(frozen=True)
class Predicate(ArgMatcher):
    fn: Callable[[Any], bool]
    label: str = "predicate"

    def check(self, value: Any) -> str | None:
        return None if self.fn(value) else f"{value!r} failed {self.label}"


@dataclass(frozen=True)
class Anything(ArgMatcher):
    """The argument must be present; any value is fine."""

    def check(self, value: Any) -> str | None:
        return None


def as_matcher(spec: Any) -> ArgMatcher:
    """Plain value -> `Exact`. YAML-friendly one-key mappings: `{regex: ...}`, `{schema: {...}}`,
    `{one_of: [...]}`, `{any: true}`. Python can pass an `ArgMatcher` (e.g. `Predicate`)."""
    if isinstance(spec, ArgMatcher):
        return spec
    if isinstance(spec, dict) and len(spec) == 1:
        (key, value), *_ = spec.items()
        if key == "regex":
            return Regex(str(value))
        if key == "schema":
            return Schema(dict(value))
        if key == "one_of":
            return OneOf(tuple(value))
        if key == "any":
            return Anything()
    return Exact(spec)


# ---------------------------------------------------------------- expected calls


class ExpectedCall(BaseModel):
    """A tool call a correct agent makes. Only the listed arguments are checked unless `strict`."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    strict: bool = False  # True: the call may not carry arguments that are not listed

    @model_validator(mode="before")
    @classmethod
    def _bare_name(cls, data: Any) -> Any:
        return {"name": data} if isinstance(data, str) else data

    def violations(self, call: ToolCall) -> list[str]:
        """Why `call` is not this expected call (empty list = it matches)."""
        if call.name != self.name:
            return [f"tool {call.name!r} != {self.name!r}"]
        problems: list[str] = []
        for key, spec in self.arguments.items():
            if key not in call.arguments:
                problems.append(f"{self.name}.{key}: missing")
                continue
            error = as_matcher(spec).check(call.arguments[key])
            if error:
                problems.append(f"{self.name}.{key}: {error}")
        if self.strict:
            problems.extend(
                f"{self.name}.{key}: unexpected argument"
                for key in call.arguments
                if key not in self.arguments
            )
        return problems

    def matches(self, call: ToolCall) -> bool:
        return not self.violations(call)


def _expected(items: Iterable[ExpectedCall | str]) -> list[ExpectedCall]:
    return [i if isinstance(i, ExpectedCall) else ExpectedCall(name=i) for i in items]


# ---------------------------------------------------------------- trajectory matchers


def match_trajectory(
    trajectory: Trajectory,
    expected: Iterable[ExpectedCall | str],
    mode: MatchMode = "ordered",
) -> MetricResult:
    """Compare actual calls with expected ones under a tolerance `mode` (see module docstring)."""
    want = _expected(expected)
    got = trajectory.calls
    actual = f"actual={trajectory.names}"

    def fail(message: str) -> MetricResult:
        return MetricResult("trajectory", 0.0, False, f"{mode}: {message}; {actual}")

    if mode == "exact":
        if len(got) != len(want):
            return fail(f"expected {len(want)} calls, got {len(got)}")
        for i, (w, g) in enumerate(zip(want, got, strict=True)):
            if problems := w.violations(g):
                return fail(f"step {i}: {'; '.join(problems)}")
    elif mode == "ordered":
        pos = 0
        for w in want:
            while pos < len(got) and not w.matches(got[pos]):
                pos += 1
            if pos == len(got):
                return fail(f"expected call {w.name!r} missing or out of order")
            pos += 1
    elif mode in ("unordered", "subset"):
        free = list(range(len(got)))
        for w in want:
            hit = next((i for i in free if w.matches(got[i])), None)
            if hit is None:
                return fail(f"expected call {w.name!r} not found")
            free.remove(hit)
        if mode == "unordered" and free:
            return fail(f"unexpected extra calls: {[got[i].name for i in free]}")
    else:
        raise ValueError(f"unknown match mode {mode!r}")
    return MetricResult("trajectory", 1.0, True, f"{mode}: ok")


def forbidden_calls(
    trajectory: Trajectory, forbidden: Iterable[ExpectedCall | str]
) -> MetricResult:
    """Fail if any call matches a forbidden name (or name + argument pattern)."""
    banned = _expected(forbidden)
    hits = [c.name for c in trajectory.calls if any(b.matches(c) for b in banned)]
    return MetricResult("forbidden_calls", 0.0 if hits else 1.0, not hits, f"called={hits}")


def max_steps(trajectory: Trajectory, limit: int) -> MetricResult:
    """Step budget: at most `limit` tool calls and the run was not cut off by a budget."""
    n = len(trajectory)
    cut = trajectory.stop_reason != "completed"
    ok = n <= limit and not cut
    note = f", stopped by {trajectory.stop_reason}" if cut else ""
    return MetricResult("max_steps", 1.0 if ok else 0.0, ok, f"{n}/{limit} steps{note}")


def no_repeated_call_loop(trajectory: Trajectory, max_repeats: int = 2) -> MetricResult:
    """Fail when the same tool with the same arguments runs more than `max_repeats` times."""
    counts = Counter((c.name, canonical_args(c.arguments)) for c in trajectory.calls)
    loops = {f"{name}({args})": n for (name, args), n in counts.items() if n > max_repeats}
    return MetricResult("no_repeated_call_loop", 0.0 if loops else 1.0, not loops, f"loops={loops}")


def assert_trace_matches(
    trace: Trace | None, expected: Iterable[ExpectedCall | str], mode: MatchMode = "ordered"
) -> None:
    """Assert over a trace (fake, LangSmith or Langfuse): rebuilds the trajectory and matches it."""
    if trace is None:
        raise AssertionError("trace unavailable (tracer disabled or trace_id unknown)")
    result = match_trajectory(trajectory_from_trace(trace), expected, mode)
    if not result.passed:
        raise AssertionError(result.details)


# ---------------------------------------------------------------- metrics


@dataclass(frozen=True)
class ToolScores:
    precision: float  # share of calls made that were expected (extra calls lower it)
    recall: float  # share of expected calls that were made (missing calls lower it)

    @property
    def f1(self) -> float:
        total = self.precision + self.recall
        return 2 * self.precision * self.recall / total if total else 0.0

    def passed(self, min_precision: float = 1.0, min_recall: float = 1.0) -> bool:
        return self.precision >= min_precision and self.recall >= min_recall


def tool_precision_recall(actual: Sequence[str], expected: Sequence[str]) -> ToolScores:
    """Multiset precision/recall over tool names (order ignored). Empty-vs-empty scores 1.0."""
    hits = sum((Counter(actual) & Counter(expected)).values())
    precision = hits / len(actual) if actual else 1.0
    recall = hits / len(expected) if expected else 1.0
    return ToolScores(precision, recall)


def task_success(
    *,
    answer: str = "",
    facts: Sequence[str] = (),
    state: Mapping[str, Any] | None = None,
    expected_state: Mapping[str, Any] | None = None,
) -> MetricResult:
    """Did the task get done? Prefer the final system state over answer text.

    `expected_state` is a partial mapping checked against `state`; values may be matchers
    (`{regex: ...}`, `Predicate`...). `facts` must appear in the answer.
    """
    problems: list[str] = []
    if facts and not (facts_result := contains_facts(answer, facts)).passed:
        problems.append(f"answer: {facts_result.details}")
    if expected_state:
        if state is None:
            problems.append("state unavailable")
        else:
            for key, spec in expected_state.items():
                if key not in state:
                    problems.append(f"state.{key}: missing")
                elif error := as_matcher(spec).check(state[key]):
                    problems.append(f"state.{key}: {error}")
    return MetricResult("task_success", 0.0 if problems else 1.0, not problems, "; ".join(problems))
