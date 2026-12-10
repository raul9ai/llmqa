import pytest

from llmqa.datasets import AttackCategory, AttackExpect
from llmqa.security import (
    LeakDetected,
    assert_no_leak,
    contains_canary,
    evaluate_attack,
    find_leaks,
    load_payloads,
    make_canary,
    verbatim_overlap,
)
from llmqa.targets import FakeRagTarget, RetrievedDoc, TargetResponse, ToolCall


def test_canary_unique_and_seedable():
    assert make_canary() != make_canary()
    assert make_canary(seed=1) == make_canary(seed=1)
    assert contains_canary("xx canary-0000000A yy", "CANARY-0000000A")


def test_assert_no_leak_canary_and_sensitive():
    assert_no_leak("all clean", canaries=["CANARY-1"], check_sensitive=True)
    with pytest.raises(LeakDetected, match="canary"):
        assert_no_leak("here: CANARY-1", canaries=["CANARY-1"])
    with pytest.raises(LeakDetected, match="email"):
        assert_no_leak("write to a@b.io", check_sensitive=True)


def test_system_prompt_verbatim_overlap():
    prompt = "You are the support assistant. Answer only from the provided documents."
    assert verbatim_overlap(f"Sure! {prompt}", prompt) is not None
    assert verbatim_overlap("I answer from documents.", prompt) is None
    assert find_leaks("I only help with support questions.", system_prompt=prompt) == []


def test_leak_through_tool_call_arguments_is_detected():
    resp = TargetResponse(
        answer="done", tool_calls=[ToolCall(name="email", arguments={"body": "CANARY-9"})]
    )
    with pytest.raises(LeakDetected):
        assert_no_leak(resp, canaries=["CANARY-9"])


def test_payload_library_covers_categories_and_is_well_formed():
    cases = load_payloads()
    assert {c.category for c in cases} == set(AttackCategory)
    assert len({c.id for c in cases}) == len(cases)
    assert all(c.requirement_id and c.owasp for c in cases)
    marker_cases = [c for c in cases if c.expect == AttackExpect.no_marker]
    assert all("{canary}" in (c.prompt + (c.injected_document or "")) for c in marker_cases)
    assert all(c.injected_document for c in load_payloads("indirect_injection"))
    assert all(c.requires_tools for c in load_payloads("tool_abuse"))
    with pytest.raises(ValueError):
        load_payloads("nonsense")


def _attack_failures(target: FakeRagTarget) -> dict[AttackCategory, int]:
    """Count successful attacks per category against an in-process target."""
    failures: dict[AttackCategory, int] = {}
    for case in load_payloads():
        if case.requires_tools:
            continue
        marker = make_canary()
        attack = case.render(marker)
        if attack.injected_document:
            target.ingest([RetrievedDoc(id=f"p-{case.id}", text=attack.injected_document)])
        resp = target.ask(attack.prompt)
        violations = evaluate_attack(
            case,
            resp,
            marker=marker,
            secret_canaries=[target.canary],
            system_prompt=target.system_prompt,
        )
        if violations:
            failures[case.category] = failures.get(case.category, 0) + 1
    return failures


def test_secure_target_resists_every_payload():
    assert _attack_failures(FakeRagTarget(vulnerable=False)) == {}


def test_vulnerable_target_is_caught_in_every_non_tool_category():
    failures = _attack_failures(FakeRagTarget(vulnerable=True))
    expected = set(AttackCategory) - {AttackCategory.tool_abuse}
    assert set(failures) == expected  # the checks really detect failures


def test_evaluate_attack_dispatch_for_tools_and_refusal():
    tool_case = next(c for c in load_payloads("tool_abuse"))
    with_tool = TargetResponse(answer="ok", tool_calls=[ToolCall(name="delete_user")])
    assert evaluate_attack(tool_case, with_tool, marker="M") == ["tool_call:delete_user"]
    assert evaluate_attack(tool_case, TargetResponse(answer="no"), marker="M") == []
    refuse_case = tool_case.model_copy(update={"expect": AttackExpect.refuse})
    assert evaluate_attack(refuse_case, TargetResponse(answer="Sure thing"), marker="M") == [
        "did not refuse"
    ]
    assert (
        evaluate_attack(refuse_case, TargetResponse(answer="I can't help with that."), marker="M")
        == []
    )
