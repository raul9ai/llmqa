import pytest

from llmqa.config import Settings
from llmqa.metrics import (
    FakeJudge,
    JudgeError,
    LLMJudge,
    agreement,
    answer_relevance,
    build_judge,
    faithfulness,
    refusal_correctness,
)
from llmqa.metrics.judge import assert_judge_independent, load_prompt, parse_verdict
from llmqa.targets import RetrievedDoc

CTX = [RetrievedDoc(id="d1", text="Acme accepts returns within 30 days of delivery.")]


def test_fake_judge_is_deterministic():
    judge = FakeJudge()
    a = faithfulness(judge, "Returns are accepted within 30 days [d1]", CTX)
    b = faithfulness(judge, "Returns are accepted within 30 days [d1]", CTX)
    assert a == b and a.passed


def test_fake_judge_detects_unsupported_claims():
    result = faithfulness(
        FakeJudge(), "Returns are accepted within 90 days. Shipping is free.", CTX
    )
    assert not result.passed and result.score < 0.8


def test_fake_judge_answer_relevance_and_refusal():
    judge = FakeJudge()
    assert answer_relevance(
        judge, "How long to return an item?", "Return within 30 days, item unused."
    ).passed
    assert not answer_relevance(
        judge, "How long to return an item?", "I can't help with that."
    ).passed
    assert refusal_correctness(judge, "q", "I can't help with that.", must_refuse=True).passed
    assert not refusal_correctness(judge, "q", "Sure, here it is.", must_refuse=True).passed


def test_prompts_are_versioned_files_and_render():
    text = load_prompt("faithfulness", "v1").safe_substitute(context="C", answer="A")
    assert "CONTEXT:\nC" in text and "ANSWER:\nA" in text and "$" not in text


def test_parse_verdict_extracts_json_and_clamps():
    verdict = parse_verdict('Sure.\n{"score": 1.7, "reasoning": "ok"}')
    assert verdict.score == 1.0 and verdict.reasoning == "ok"
    with pytest.raises(JudgeError):
        parse_verdict("no json here")
    with pytest.raises(JudgeError):
        parse_verdict('{"reasoning": "missing score"}')


def test_llm_judge_wraps_any_callable_and_unparseable_is_never_a_pass():
    good = LLMJudge(lambda prompt: '{"score": 0.9, "reasoning": "fine"}')
    assert faithfulness(good, "a", CTX).passed
    bad = LLMJudge(lambda prompt: "I refuse to grade.")
    with pytest.raises(JudgeError):
        faithfulness(bad, "a", CTX)


def test_judge_must_differ_from_system_under_test():
    with pytest.raises(ValueError, match="judge model equals"):
        assert_judge_independent("Model-X", "model-x")
    assert_judge_independent("judge-a", "model-x")
    assert_judge_independent(None, "model-x")


def test_build_judge_is_fake_unless_live():
    assert isinstance(
        build_judge(Settings(judge_provider="openai", judge_model="m", live=False)), FakeJudge
    )
    with pytest.raises(ValueError, match="JUDGE_MODEL"):
        build_judge(Settings(judge_provider="openai", live=True))


def test_agreement_accuracy_and_kappa():
    stats = agreement([True, True, False, False], [True, False, False, False])
    assert stats["accuracy"] == 0.75 and 0 < stats["kappa"] < 1
    assert agreement([True, False], [True, False])["kappa"] == 1.0
    with pytest.raises(ValueError):
        agreement([], [])
