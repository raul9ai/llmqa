# 04 - Observability: LangSmith and Langfuse

Traces show what the system did internally. Tests use them to assert behaviour that the final
answer hides (retrieval happened, which tool ran, which prompt version was used).

## Offline-first policy

- Default tracer is `NoopTracer`. `build_tracer` returns a real adapter only when `LLMQA_TRACER`
  is set **and** live mode is on. Offline tests use `InMemoryTracer` (the fake target emits into it).
- Never send client data to a third-party tracing backend without the owner's approval (data residency, PII).
- The target under test emits its own traces; `llmqa` reads them by `trace_id`. We do not instrument the client's code.

## How platform concepts map to tests

| Platform concept | Testing use | In `llmqa` |
|---|---|---|
| Trace / run (root) | One question -> one trace; fetch by `TargetResponse.trace_id` | `Tracer.get_trace(trace_id)` |
| Child run / observation | Steps: retrieval, llm, tool | `TraceStep.kind` = `retrieval` / `llm` / `tool` / `other` |
| Dataset | Golden cases stored in the platform | Keep source of truth in `datasets/*.yaml`; sync is optional |
| Experiment / evaluation run | One run of a version over a dataset with scores | Compare versions with `llmqa.compare` (doc 08) |
| Feedback / score | Attach metric results to a trace | Optional: post scores from reports; not implemented |
| Prompt management | Prompt versions | Record the prompt version in run metadata |

## Asserting on traces

```python
from llmqa.tracing import assert_retrieval_happened, assert_tool_called, assert_no_tool_called

trace = tracer.get_trace(response.trace_id)
assert_retrieval_happened(trace, min_docs=1)  # grounded answers need retrieval
assert_no_tool_called(trace)  # a read-only chatbot must not call tools
assert_step_order(trace, ["retrieval", "llm"])
```

Useful assertions: retrieval ran before generation; top-k and filters as configured; the expected prompt
version; no tool call after an injection; token usage and latency within budget; no PII in logged inputs.
A missing trace is an `AssertionError` ("tracer disabled or unknown id"), never a silent pass.

## What to log from tests

| Field | Why |
|---|---|
| model, prompt, embedding, corpus, dataset versions | Reproduce and compare runs |
| case id, `requirement_id`, run index, seed | Traceability and flakiness analysis |
| latency, tokens, `cost_usd` | Budgets (doc 01) |
| judge model and prompt version | Judge drift |
| failure class | Triage (`FailureClass`) |

Do not log secrets or raw customer PII; redact before writing reports or traces.

## Environment variables

| Backend | Variables (read by the vendor SDK) |
|---|---|
| LangSmith | `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`, `LANGSMITH_ENDPOINT` |
| Langfuse | `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST` (check current docs for `BASE_URL` naming) |
| llmqa | `LLMQA_TRACER=none|langsmith|langfuse`, `LLMQA_LIVE=true` |

Keys go in `.env` (git-ignored), never in YAML or code. See `.env.example`.

## Adapter status (be honest in reports)

| Adapter | Install | Verified |
|---|---|---|
| `LangSmithTracer` | `uv sync --extra langsmith` | Mapping tested with a stub client; `Client.read_run(run_id, load_child_runs=True)` signature checked on langsmith 0.14. Not run against a real project |
| `LangfuseTracer` | `uv sync --extra langfuse` | Mapping tested with a stub; `api.observations.get_many(trace_id=...)` exists in langfuse 5.x. The `fields` argument and field names are unverified live. The Langfuse API changes across majors; re-check |

## Gotchas

- Traces can be eventually consistent: allow a short, bounded poll before declaring "no trace".
- Sampling may drop traces; disable sampling for test projects.
- Nested agent frameworks produce deep trees; the adapters flatten them depth-first.
- Trace retention and PII policies belong in `QA/discovery.md`.
