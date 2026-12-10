# Knowledge base index

Rules for the agent live in `../AGENTS.md`. These docs are short, actionable references.

| # | Doc | Use it when |
|---|---|---|
| 01 | [LLM QA principles](01-llm-qa-principles.md) | Choosing how to assert on non-deterministic output; setting thresholds and budgets |
| 02 | [Prompt security rules](02-prompt-security-rules.md) | Writing or reviewing any security test |
| 03 | [Evaluation metrics](03-evaluation-metrics.md) | Picking metrics and calibrating an LLM judge |
| 04 | [Observability](04-observability-langsmith-langfuse.md) | Asserting on traces; wiring LangSmith or Langfuse |
| 05 | [RAG testing strategy](05-rag-testing-strategy.md) | Planning tests for a RAG chatbot, layer by layer |
| 06 | [Agent testing strategy](06-agent-testing-strategy.md) | Planning tests for a tool-using agent: trajectory, tool policy, approval gates, agent security |
| 07 | [Project discovery guide](07-project-discovery-guide.md) | First contact with a client system: classify it, pick a template |
| 08 | [Comparing versions](08-comparing-versions.md) | A/B of prompts, models, embeddings, retrievers; regression gates |
| 09 | [Release verdict](09-release-verdict.md) | Turning results into GO / CAUTION / NO-GO |

## Reading order for a new engagement

07 (discover) -> 01 (principles) -> 05 (strategy for RAG) or 06 (strategy for agents) -> 02 (security) -> 03 (metrics) -> 04 (traces) -> 08 -> 09.

## Core QA concepts and where they live

| Concept | Where it lives here |
|---|---|
| Requirement -> test traceability | `requirement_id` on every case, `@pytest.mark.requirement`, `--strict-trace` |
| Risk-based prioritisation | `risk` / `severity` fields, weighted in the verdict |
| GO / CAUTION / NO-GO verdict | `llmqa.reporting.verdict`, doc 09 |
| Failure classification | `FailureClass` in `llmqa.reporting` |
| Human checkpoints | `AGENTS.md` workflow |
| Instructions / facts / variables / state | `AGENTS.md` table |
| Company docs override general docs | `Companies/<co>/` precedence rule |
