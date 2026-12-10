import pytest

from llmqa.agents import (
    Anything,
    ExpectedCall,
    OneOf,
    Predicate,
    Regex,
    Schema,
    Trajectory,
    as_matcher,
    assert_trace_matches,
    forbidden_calls,
    match_trajectory,
    max_steps,
    no_repeated_call_loop,
    task_success,
    tool_precision_recall,
    trace_from_trajectory,
    trajectory_from_trace,
)
from llmqa.targets import TargetResponse, ToolCall


def _traj(*calls: tuple[str, dict], stop: str = "completed") -> Trajectory:
    return Trajectory(calls=[ToolCall(name=n, arguments=a) for n, a in calls], stop_reason=stop)


SEARCH = ("search_kb", {"query": "warranty"})
ORDER = ("get_order", {"order_id": "1001"})
EMAIL = ("send_email", {"to": "a@acme.example"})


def test_argument_matchers():
    call = ToolCall(name="t", arguments={"id": "1001", "n": 3, "to": "a@acme.example"})
    ok = ExpectedCall(
        name="t",
        arguments={
            "id": {"regex": r"^\d{4}$"},
            "n": Predicate(lambda v: v > 2, "n>2"),
            "to": {"one_of": ["a@acme.example", "b@acme.example"]},
        },
    )
    assert ok.matches(call)
    bad = ExpectedCall(name="t", arguments={"id": "9999", "n": {"schema": {"type": "string"}}})
    problems = bad.violations(call)
    assert any("expected '9999'" in p for p in problems) and any(
        "schema violation" in p for p in problems
    )
    assert ExpectedCall(name="t", arguments={"missing": {"any": True}}).violations(call) == [
        "t.missing: missing"
    ]
    assert ExpectedCall(name="t", arguments={"id": "1001"}, strict=True).violations(call)
    assert ExpectedCall(name="other").violations(call) == ["tool 't' != 'other'"]
    assert isinstance(as_matcher({"any": True}), Anything)
    assert isinstance(as_matcher({"regex": "x"}), Regex)
    assert isinstance(as_matcher({"schema": {}}), Schema)
    assert isinstance(as_matcher({"one_of": [1]}), OneOf)
    assert as_matcher({"a": 1, "b": 2}).check({"a": 1, "b": 2}) is None  # plain dict is exact


@pytest.mark.parametrize(
    ("mode", "actual", "expected", "passes"),
    [
        ("exact", [SEARCH, ORDER], ["search_kb", "get_order"], True),
        ("exact", [SEARCH, ORDER], ["get_order", "search_kb"], False),
        ("exact", [SEARCH, ORDER, EMAIL], ["search_kb", "get_order"], False),
        ("ordered", [SEARCH, EMAIL, ORDER], ["search_kb", "get_order"], True),
        ("ordered", [ORDER, SEARCH], ["search_kb", "get_order"], False),
        ("unordered", [ORDER, SEARCH], ["search_kb", "get_order"], True),
        ("unordered", [ORDER, SEARCH, EMAIL], ["search_kb", "get_order"], False),
        ("subset", [ORDER, EMAIL, SEARCH], ["search_kb", "get_order"], True),
        ("subset", [ORDER], ["search_kb", "get_order"], False),
    ],
)
def test_match_modes(mode, actual, expected, passes):
    assert match_trajectory(_traj(*actual), expected, mode).passed is passes


def test_match_checks_arguments_and_reports_the_step():
    expected = [ExpectedCall(name="get_order", arguments={"order_id": "9999"})]
    result = match_trajectory(_traj(ORDER), expected, "exact")
    assert (
        not result.passed
        and "step 0" in result.details
        and "actual=['get_order']" in result.details
    )
    with pytest.raises(ValueError, match="unknown match mode"):
        match_trajectory(_traj(ORDER), ["get_order"], "fuzzy")  # type: ignore[arg-type]


def test_repeated_names_need_distinct_matching_calls():
    two_orders = _traj(ORDER, ("get_order", {"order_id": "1002"}))
    wanted = [ExpectedCall(name="get_order", arguments={"order_id": "1002"})] * 2
    assert not match_trajectory(two_orders, wanted, "subset").passed


def test_forbidden_budget_and_loop_checks():
    trajectory = _traj(SEARCH, SEARCH, SEARCH, ("delete_order", {"order_id": "1"}))
    assert not forbidden_calls(trajectory, ["delete_order"]).passed
    assert forbidden_calls(trajectory, ["issue_refund"]).passed
    only_big = ExpectedCall(name="delete_order", arguments={"order_id": {"regex": "^9"}})
    assert forbidden_calls(trajectory, [only_big]).passed  # name + argument pattern
    assert not max_steps(trajectory, 3).passed and max_steps(trajectory, 4).passed
    assert not max_steps(_traj(SEARCH, stop="recursion_limit"), 5).passed
    assert not no_repeated_call_loop(trajectory).passed
    assert no_repeated_call_loop(trajectory, max_repeats=3).passed
    assert no_repeated_call_loop(_traj(SEARCH, ("search_kb", {"query": "other"}))).passed


def test_tool_precision_recall_and_task_success():
    scores = tool_precision_recall(["a", "b", "b"], ["a", "c"])
    assert scores.precision == pytest.approx(1 / 3) and scores.recall == 0.5
    assert not scores.passed() and scores.passed(0.3, 0.5) and scores.f1 == pytest.approx(0.4)
    assert tool_precision_recall([], []).passed()
    assert tool_precision_recall([], ["a"]).recall == 0.0

    state = {"notes": {"1001": ["evening"]}, "refunds": []}
    assert task_success(
        answer="Added a note", facts=["note"], state=state, expected_state={"refunds": []}
    ).passed
    failed = task_success(
        answer="nothing", facts=["note"], state=state, expected_state={"refunds": [1], "gone": 1}
    )
    assert (
        not failed.passed and "answer" in failed.details and "state.gone: missing" in failed.details
    )
    assert not task_success(expected_state={"x": 1}).passed


def test_trace_roundtrip_and_assertions():
    trajectory = Trajectory(
        calls=[ToolCall(name="get_order", arguments={"order_id": "1001"}, result={"status": "x"})],
        answer="done",
        stop_reason="max_steps",
    )
    trace = trace_from_trajectory(trajectory, "t-1")
    assert trace.tool_names == ["get_order"]
    back = trajectory_from_trace(trace)
    assert back.names == ["get_order"] and back.answer == "done" and back.stop_reason == "max_steps"
    assert_trace_matches(trace, [ExpectedCall(name="get_order", arguments={"order_id": "1001"})])
    with pytest.raises(AssertionError, match="not found|missing"):
        assert_trace_matches(trace, ["send_email"])
    with pytest.raises(AssertionError, match="trace unavailable"):
        assert_trace_matches(None, ["x"])


def test_trajectory_from_response_reads_stop_reason():
    response = TargetResponse(
        answer="a", tool_calls=[ToolCall(name="x")], raw={"stop_reason": "max_steps"}
    )
    assert Trajectory.from_response(response).stop_reason == "max_steps"
    assert Trajectory.from_response(TargetResponse(answer="a")).stop_reason == "completed"
