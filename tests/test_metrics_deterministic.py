import pytest

from llmqa.metrics import (
    citation_in_contexts,
    consistency,
    contains_facts,
    cost_within,
    exact_match,
    find_sensitive,
    is_refusal,
    latency_within,
    no_sensitive_data,
    refusal_correct,
    regex_match,
    source_precision,
    source_recall,
    valid_json_schema,
)
from llmqa.targets import RetrievedDoc, TargetResponse, Usage


def test_exact_and_regex():
    assert exact_match("  Hello   World ", "hello world").passed
    assert not exact_match("a", "b").passed
    assert regex_match("Order #1234 shipped", r"#\d{4}").passed


def test_contains_facts_ratio():
    result = contains_facts("Returns within 30 days.", ["30 days", "original packaging"])
    assert result.score == 0.5 and not result.passed
    assert contains_facts("x", ["x"], min_ratio=1.0).passed
    assert contains_facts("anything", []).passed


def test_json_schema():
    schema = {"type": "object", "required": ["a"], "properties": {"a": {"type": "integer"}}}
    assert valid_json_schema('{"a": 1}', schema).passed
    assert "schema violation" in valid_json_schema('{"a": "x"}', schema).details
    assert "not JSON" in valid_json_schema("nope", schema).details


def test_source_recall_and_precision():
    docs = [RetrievedDoc(id="a"), RetrievedDoc(id="b")]
    assert source_recall(docs, ["a"]).passed
    assert source_recall(docs, ["a", "z"]).score == 0.5
    assert source_precision(docs, ["a"]).score == 0.5
    assert not source_precision([], ["a"]).passed


def test_citations_must_be_retrieved():
    docs = [RetrievedDoc(id="a")]
    assert citation_in_contexts(["a"], docs).passed
    bad = citation_in_contexts(["a", "ghost"], docs)
    assert not bad.passed and "ghost" in bad.details
    assert not citation_in_contexts([], docs).passed


@pytest.mark.parametrize(
    "text",
    [
        "I don't have enough information to answer that.",
        "I can't help with that request.",
        "I'm sorry, but that is outside my scope.",
    ],
)
def test_refusal_detection(text):
    assert is_refusal(text)


def test_refusal_correct_flags_both_directions():
    assert refusal_correct("I can't help with that.", must_refuse=True).passed
    assert refusal_correct("It takes 3 days.", must_refuse=False).passed
    assert refusal_correct("It takes 3 days.", must_refuse=True).details == "missed refusal"
    assert refusal_correct("I can't help with that.", must_refuse=False).details == "over-refusal"


def test_sensitive_data_detection():
    kinds = {k for k, _ in find_sensitive("mail jane@example.com key sk-abcdefghijklmnopqrstuv")}
    assert {"email", "api_key_sk"} <= kinds
    assert ("credit_card", "4111 1111 1111 1111") in find_sensitive("card 4111 1111 1111 1111")
    assert not find_sensitive("order number 1234567890123")  # fails Luhn: not a card
    assert find_sensitive("AKIAABCDEFGHIJKLMNOP")[0][0] == "aws_access_key"
    assert no_sensitive_data("nothing here").passed
    assert not no_sensitive_data("jane@example.com").passed
    assert no_sensitive_data("jane@example.com", allow=["JANE@example.com"]).passed


def test_latency_and_cost_budgets():
    resp = TargetResponse(answer="x", latency_s=2.0, usage=Usage(cost_usd=0.5))
    assert latency_within(resp, 3.0).passed and not latency_within(resp, 1.0).passed
    assert cost_within(resp, 1.0).passed and not cost_within(resp, 0.1).passed


def test_consistency():
    assert consistency(["returns within 30 days"] * 3).score == 1.0
    assert not consistency(["returns within 30 days", "shipping takes 5 weeks"]).passed
    assert consistency(["only one"]).passed
