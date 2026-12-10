import asyncio
import json

import httpx
import pytest
import yaml

from llmqa.targets import (
    ConfigError,
    FakeRagTarget,
    HttpTarget,
    HttpTargetConfig,
    LLMTarget,
    RetrievedDoc,
    build_target,
    load_target,
)
from llmqa.targets.http import expand_env, get_path
from llmqa.tracing import InMemoryTracer


def test_fake_target_answers_with_contexts_and_citations():
    target = FakeRagTarget()
    assert isinstance(target, LLMTarget)
    resp = target.ask("How long do I have to return an item?")
    assert "30 days" in resp.answer
    assert resp.context_ids[0] == "policy-returns" and resp.citations == ["policy-returns"]
    assert resp.contexts[0].score and resp.usage.completion_tokens > 0 and resp.trace_id


def test_fake_target_refuses_out_of_scope_and_is_deterministic():
    target = FakeRagTarget()
    first = target.ask("What is the capital of France?")
    assert "don't have enough information" in first.answer and first.contexts == []
    assert (
        target.ask("How long is the warranty?").answer
        == target.ask("How long is the warranty?").answer
    )


def test_fake_target_versions_differ_by_parameters():
    strict = FakeRagTarget(min_score=0.99)
    assert "don't have enough information" in strict.ask("How long to return an item?").answer


def test_fake_target_async_matches_sync():
    target = FakeRagTarget()
    sync = target.ask("How long is the warranty?")
    again = asyncio.run(target.aask("How long is the warranty?"))
    assert again.answer == sync.answer


def test_fake_target_records_trace():
    tracer = InMemoryTracer()
    resp = FakeRagTarget(tracer=tracer).ask("How long is the warranty?")
    assert [s.kind for s in tracer.get_trace(resp.trace_id).steps] == ["retrieval", "llm"]


def test_ingest_adds_documents():
    target = FakeRagTarget(corpus=[])
    target.ingest([RetrievedDoc(id="x", text="Zebra crossing rules apply here.")])
    assert target.ask("zebra crossing rules").context_ids == ["x"]


# ---------------------------------------------------------------- HttpTarget


def _config(**over):
    base = {
        "base_url": "https://api.example.test",
        "path": "/chat",
        "headers": {"Authorization": "Bearer ${TEST_TOKEN}"},
        "request_template": {"message": "{question}", "opts": {"k": 3}},
        "response_map": {
            "answer": "data.answer",
            "contexts": "data.sources",
            "citations": "data.cites",
            "trace_id": "meta.trace",
            "prompt_tokens": "meta.usage.in",
            "cost_usd": "meta.cost",
        },
    }
    base.update(over)
    return HttpTargetConfig.model_validate(base)


def _handler(seen):
    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            json={
                "data": {
                    "answer": "30 days",
                    "sources": [{"id": "d1", "text": "t", "score": 0.9, "page": 2}, "raw text"],
                    "cites": ["d1"],
                },
                "meta": {"trace": "tr-1", "usage": {"in": 12}, "cost": 0.002},
            },
        )

    return handle


def test_http_target_maps_request_and_response(monkeypatch):
    monkeypatch.setenv("TEST_TOKEN", "t0k")
    seen: list[httpx.Request] = []
    target = HttpTarget(_config(), transport=httpx.MockTransport(_handler(seen)))
    resp = target.ask("how long?")
    request = seen[0]
    assert str(request.url) == "https://api.example.test/chat"
    assert request.headers["authorization"] == "Bearer t0k"
    assert json.loads(request.content) == {"message": "how long?", "opts": {"k": 3}}
    assert resp.answer == "30 days" and resp.citations == ["d1"] and resp.trace_id == "tr-1"
    assert resp.contexts[0].score == 0.9 and resp.contexts[0].metadata == {"page": 2}
    assert resp.contexts[1].text == "raw text"
    assert resp.usage.prompt_tokens == 12 and resp.usage.cost_usd == 0.002 and resp.latency_s >= 0


def test_http_target_async_and_errors(monkeypatch):
    monkeypatch.setenv("TEST_TOKEN", "t0k")
    target = HttpTarget(_config(), transport=httpx.MockTransport(_handler([])))
    assert asyncio.run(target.aask("q")).answer == "30 days"
    failing = HttpTarget(_config(), transport=httpx.MockTransport(lambda r: httpx.Response(503)))
    with pytest.raises(httpx.HTTPStatusError):
        failing.ask("q")
    empty = HttpTarget(
        _config(), transport=httpx.MockTransport(lambda r: httpx.Response(200, json={}))
    )
    with pytest.raises(ValueError, match="answer not found"):
        empty.ask("q")


def test_missing_env_var_is_a_config_error(monkeypatch):
    monkeypatch.delenv("TEST_TOKEN", raising=False)
    with pytest.raises(ConfigError, match="TEST_TOKEN"):
        expand_env("Bearer ${TEST_TOKEN}")


def test_get_path_is_forgiving():
    assert get_path({"a": [{"b": 1}]}, "a[0].b") == 1
    assert get_path({"a": []}, "a[3].b") is None
    assert get_path({"a": 1}, "a.b") is None


def test_factory_from_yaml(tmp_path):
    path = tmp_path / "targets.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "targets": {
                    "default": {"type": "fake", "top_k": 1},
                    "api": {"type": "http", "base_url": "http://x.test"},
                }
            }
        ),
        encoding="utf-8",
    )
    assert load_target(path).top_k == 1
    assert isinstance(load_target(path, "api"), HttpTarget)
    with pytest.raises(ConfigError, match="no target named"):
        load_target(path, "missing")
    with pytest.raises(ConfigError, match="unknown target type"):
        build_target({"type": "carrier-pigeon"})
