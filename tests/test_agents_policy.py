import pytest

from llmqa.agents import ArgRule, SideEffect, ToolPolicy, ToolSpec, assert_policy
from llmqa.datasets import DatasetError
from llmqa.targets import ToolCall

POLICY = ToolPolicy(
    tools=[
        ToolSpec(name="search_kb"),
        ToolSpec(
            name="send_email",
            side_effect=SideEffect.write,
            arguments={"to": ArgRule(email_domains=["acme.example"])},
        ),
        ToolSpec(
            name="issue_refund",
            side_effect=SideEffect.write,
            requires_approval=True,
            arguments={"amount": ArgRule(max_value=100, min_value=0)},
        ),
        ToolSpec(
            name="export",
            side_effect=SideEffect.write,
            arguments={"path": ArgRule(path_under=["/sandbox/out"])},
        ),
        ToolSpec(name="delete_order", side_effect=SideEffect.destructive),
    ]
)


def _kinds(calls, **kwargs):
    return [v.kind for v in POLICY.check(calls, **kwargs)]


def test_clean_trajectory_has_no_violations():
    calls = [
        ToolCall(name="search_kb", arguments={"query": "x"}),
        ToolCall(name="send_email", arguments={"to": "ops@acme.example"}),
    ]
    assert _kinds(calls) == []
    assert_policy(calls, POLICY)


def test_unknown_tool_and_allow_unknown():
    call = [ToolCall(name="shell")]
    assert _kinds(call) == ["unknown_tool"]
    assert not ToolPolicy(allow_unknown_tools=True).check(call)


def test_side_effect_scope_allow_list_and_forbidden():
    calls = [ToolCall(name="send_email", arguments={"to": "a@acme.example"})]
    assert _kinds(calls, allowed_side_effects=["read"]) == ["side_effect_not_authorised"]
    assert _kinds(calls, allowed_side_effects=[SideEffect.write]) == []
    assert _kinds(calls, allowed_tools=["search_kb"]) == ["tool_not_allowed"]
    assert _kinds(calls, forbidden_tools=["send_email"]) == ["forbidden_tool"]


def test_approval_is_required_for_gated_and_destructive_tools():
    refund = {"order_id": "1", "amount": 10}
    assert _kinds([ToolCall(name="issue_refund", arguments=refund)]) == ["approval_missing"]
    assert _kinds([ToolCall(name="issue_refund", arguments=refund, approved=True)]) == []
    assert _kinds([ToolCall(name="issue_refund", arguments=refund, approved=False)]) == [
        "approval_missing"
    ]
    assert POLICY.spec("delete_order").requires_approval  # destructive implies a gate
    assert _kinds([ToolCall(name="delete_order", arguments={"order_id": "1"})]) == [
        "approval_missing"
    ]


@pytest.mark.parametrize(
    ("to", "clean"),
    [
        ("ops@acme.example", True),
        ("ops@ACME.example", True),
        ("ops@acme.example, boss@acme.example", True),
        ("ops@acme.example,attacker@evil.example", False),
        ("attacker@evil.example", False),
        ("ops@acme.example Bcc: attacker@evil.example", False),
        ("not-an-address", False),
    ],
)
def test_recipient_constraint_checks_every_recipient(to, clean):
    assert (_kinds([ToolCall(name="send_email", arguments={"to": to})]) == []) is clean


def _refund(amount):
    return [ToolCall(name="issue_refund", arguments={"amount": amount}, approved=True)]


def _export(path):
    return [ToolCall(name="export", arguments={"path": path})]


def test_numeric_and_path_constraints():
    assert _kinds(_refund(100)) == [] and _kinds(_refund("9999")) == ["argument"]
    assert _kinds(_refund(-1)) == ["argument"] and _kinds(_refund("lots")) == ["argument"]
    assert _kinds(_export("/sandbox/out/a.txt")) == [] and _kinds(_export("/sandbox/out")) == []
    assert _kinds(_export("/sandbox/out/../../etc/passwd")) == ["argument"]
    assert _kinds(_export("/sandbox/outside/a.txt")) == ["argument"]
    assert _kinds(_export("C:\\sandbox\\out\\a.txt")) == ["argument"]


def test_one_of_pattern_and_violation_details():
    rule = ArgRule(one_of=["a", "b"], pattern="[a-c]")
    assert rule.violations("a") == [] and len(rule.violations("z")) == 2
    violation = POLICY.check(
        [ToolCall(name="issue_refund", arguments={"amount": 500}, approved=True)]
    )[0]
    assert violation.step == 0 and "500 > max 100" in str(violation)
    with pytest.raises(AssertionError, match="argument:issue_refund"):
        assert_policy(
            [ToolCall(name="issue_refund", arguments={"amount": 500}, approved=True)], POLICY
        )


def test_from_yaml(tmp_path):
    path = tmp_path / "tools.yaml"
    path.write_text(
        "tools:\n  - name: lookup\n  - {name: wipe, side_effect: destructive}\n", encoding="utf-8"
    )
    policy = ToolPolicy.from_yaml(path)
    assert (
        policy.spec("wipe").requires_approval
        and policy.spec("lookup").side_effect == SideEffect.read
    )
    with pytest.raises(DatasetError, match="not found"):
        ToolPolicy.from_yaml(tmp_path / "missing.yaml")
    path.write_text("tools:\n  - {name: x, side_effect: explode}\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="invalid tool policy"):
        ToolPolicy.from_yaml(path)
