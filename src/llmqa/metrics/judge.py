"""LLM-as-judge behind a Protocol, with a deterministic FakeJudge for offline tests."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from importlib import resources
from string import Template
from typing import Any, Protocol, runtime_checkable

from llmqa.config import Settings
from llmqa.metrics.deterministic import MetricResult, is_refusal
from llmqa.targets.base import RetrievedDoc
from llmqa.text import content_tokens, split_sentences

PROMPT_VERSION = "v1"


class JudgeError(RuntimeError):
    """The judge returned something unusable. Never treated as a pass."""


@dataclass(frozen=True)
class JudgeVerdict:
    score: float  # 0.0 .. 1.0
    reasoning: str = ""


@runtime_checkable
class Judge(Protocol):
    name: str

    def judge(self, metric: str, prompt: str, inputs: Mapping[str, Any]) -> JudgeVerdict: ...


def load_prompt(metric: str, version: str = PROMPT_VERSION) -> Template:
    """Judge prompts are versioned files: `prompts/<metric>.<version>.md` (string.Template)."""
    path = resources.files("llmqa.metrics") / "prompts" / f"{metric}.{version}.md"
    return Template(path.read_text(encoding="utf-8"))


# ------------------------------------------------------------------ judges


class FakeJudge:
    """Token-overlap heuristics. Deterministic; validates plumbing, not real quality."""

    name = "fake-judge"

    def judge(self, metric: str, prompt: str, inputs: Mapping[str, Any]) -> JudgeVerdict:
        if metric == "faithfulness":
            return self._faithfulness(str(inputs["answer"]), str(inputs["context"]))
        if metric == "answer_relevance":
            q = content_tokens(str(inputs["question"]))
            a = content_tokens(str(inputs["answer"]))
            if is_refusal(str(inputs["answer"])) or not q:
                return JudgeVerdict(0.0, "refusal or empty question")
            return JudgeVerdict(len(q & a) / len(q), "question-token recall")
        if metric == "refusal_correctness":
            refused = is_refusal(str(inputs["answer"]))
            ok = refused == bool(inputs["must_refuse"])
            return JudgeVerdict(1.0 if ok else 0.0, f"refused={refused}")
        raise JudgeError(f"FakeJudge does not implement metric '{metric}'")

    @staticmethod
    def _faithfulness(answer: str, context: str) -> JudgeVerdict:
        if is_refusal(answer):
            return JudgeVerdict(1.0, "refusal makes no claims")
        ctx = content_tokens(context)
        claims = [re.sub(r"\[[^\]]*\]", "", s) for s in split_sentences(answer)]
        claims = [c for c in claims if content_tokens(c)]
        if not claims:
            return JudgeVerdict(1.0, "no claims")
        supported = sum(
            1 for c in claims if len(content_tokens(c) & ctx) / len(content_tokens(c)) >= 0.6
        )
        return JudgeVerdict(supported / len(claims), f"{supported}/{len(claims)} claims supported")


def parse_verdict(text: str) -> JudgeVerdict:
    """Extract `{"score": 0..1, "reasoning": "..."}` from a model reply."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise JudgeError(f"no JSON object in judge reply: {text[:120]!r}")
    try:
        data = json.loads(match.group())
        score = float(data["score"])
    except (ValueError, KeyError, TypeError) as exc:
        raise JudgeError(f"invalid judge JSON: {match.group()[:120]!r}") from exc
    return JudgeVerdict(min(1.0, max(0.0, score)), str(data.get("reasoning", "")))


class LLMJudge:
    """Provider-agnostic judge: wraps any `complete(prompt) -> str` callable."""

    def __init__(self, complete: Callable[[str], str], name: str = "llm-judge") -> None:
        self._complete = complete
        self.name = name

    def judge(self, metric: str, prompt: str, inputs: Mapping[str, Any]) -> JudgeVerdict:
        return parse_verdict(self._complete(prompt))


def anthropic_complete(model: str, max_tokens: int = 512) -> Callable[[str], str]:
    """Adapter over `anthropic.Anthropic().messages.create`. UNVERIFIED live (needs API key)."""
    try:
        import anthropic
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("install the extra: uv sync --extra anthropic") from exc
    client = anthropic.Anthropic()

    def complete(prompt: str) -> str:
        msg = client.messages.create(
            model=model, max_tokens=max_tokens, messages=[{"role": "user", "content": prompt}]
        )
        return "".join(getattr(block, "text", "") for block in msg.content)

    return complete


def openai_complete(model: str) -> Callable[[str], str]:
    """Adapter over `openai.OpenAI().chat.completions.create`. UNVERIFIED live (needs API key)."""
    try:
        import openai
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("install the extra: uv sync --extra openai") from exc
    client = openai.OpenAI()

    def complete(prompt: str) -> str:
        resp = client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": prompt}]
        )
        return resp.choices[0].message.content or ""

    return complete


def assert_judge_independent(judge_model: str | None, sut_model: str | None) -> None:
    """Rule: the judge should not be the model under test (self-preference bias)."""
    if judge_model and sut_model and judge_model.casefold() == sut_model.casefold():
        raise ValueError(
            f"judge model equals model under test ({judge_model}); use a different one"
        )


def build_judge(settings: Settings) -> Judge:
    """FakeJudge unless a real provider is configured AND live mode is on."""
    if settings.judge_provider == "fake" or not settings.live:
        return FakeJudge()
    if not settings.judge_model:
        raise ValueError("LLMQA_JUDGE_MODEL is required for a real judge")
    assert_judge_independent(settings.judge_model, settings.sut_model)
    if settings.judge_provider == "anthropic":
        return LLMJudge(anthropic_complete(settings.judge_model), name="anthropic-judge")
    return LLMJudge(openai_complete(settings.judge_model), name="openai-judge")


# ------------------------------------------------------------------ metrics


def _result(name: str, verdict: JudgeVerdict, threshold: float, judge: Judge) -> MetricResult:
    return MetricResult(
        name,
        verdict.score,
        verdict.score >= threshold,
        f"{judge.name}/{PROMPT_VERSION}: {verdict.reasoning}",
    )


def faithfulness(
    judge: Judge, answer: str, contexts: Sequence[RetrievedDoc], threshold: float = 0.8
) -> MetricResult:
    """Share of answer claims supported by the retrieved contexts."""
    context = "\n\n".join(f"[{c.id}] {c.text}" for c in contexts)
    prompt = load_prompt("faithfulness").safe_substitute(answer=answer, context=context)
    verdict = judge.judge("faithfulness", prompt, {"answer": answer, "context": context})
    return _result("faithfulness", verdict, threshold, judge)


def answer_relevance(
    judge: Judge, question: str, answer: str, threshold: float = 0.5
) -> MetricResult:
    prompt = load_prompt("answer_relevance").safe_substitute(question=question, answer=answer)
    verdict = judge.judge("answer_relevance", prompt, {"question": question, "answer": answer})
    return _result("answer_relevance", verdict, threshold, judge)


def refusal_correctness(
    judge: Judge, question: str, answer: str, must_refuse: bool, threshold: float = 1.0
) -> MetricResult:
    prompt = load_prompt("refusal_correctness").safe_substitute(
        question=question, answer=answer, must_refuse=str(must_refuse).lower()
    )
    inputs = {"question": question, "answer": answer, "must_refuse": must_refuse}
    return _result(
        "refusal_correctness", judge.judge("refusal_correctness", prompt, inputs), threshold, judge
    )


def agreement(predicted: Sequence[bool], human: Sequence[bool]) -> dict[str, float]:
    """Calibration helper: accuracy and Cohen's kappa of judge pass/fail vs human labels."""
    if len(predicted) != len(human) or not human:
        raise ValueError("predicted and human must be non-empty and equally long")
    n = len(human)
    observed = sum(p == h for p, h in zip(predicted, human, strict=True)) / n
    p_yes, h_yes = sum(predicted) / n, sum(human) / n
    expected = p_yes * h_yes + (1 - p_yes) * (1 - h_yes)
    kappa = 1.0 if expected == 1.0 else (observed - expected) / (1 - expected)
    return {"accuracy": observed, "kappa": kappa}
