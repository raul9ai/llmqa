# llmqa

A reusable framework and knowledge base for testing LLM-powered applications: RAG chatbots and
tool-using agents (LangGraph first). Everything is Python, offline by default, and driven by written rules
(`AGENTS.md`) that an AI agent follows.

## Quickstart

```bash
uv sync                                  # base install, no API keys needed
uv run pytest                            # framework self-tests + both templates, offline
uv run pytest templates/rag-chatbot/tests --strict-trace --llmqa-report-dir reports
uv run pytest templates/agent-tools/tests --strict-trace   # agent template, offline
uv run pytest templates/agent-tools/tests --llmqa-target vulnerable   # detection proof: must fail
uv run ruff check && uv run ruff format --check
```

Live tests and real targets run only with `--live` (or `LLMQA_LIVE=true`). Optional extras:
`uv sync --extra playwright|langsmith|langfuse|openai|anthropic|agents|evals`. The `agents` extra
(LangGraph) enables the adapter tests; without it they are skipped and everything else still passes.

## Layout

| Path | Purpose |
|---|---|
| `AGENTS.md` / `CLAUDE.md` | Rules the AI must follow (CLAUDE.md just points to AGENTS.md) |
| `docs/` | Knowledge base: principles, security rules, metrics, RAG and agent strategies, discovery, verdicts |
| `src/llmqa/targets/` | System under test: `LLMTarget`, `FakeRagTarget`, `FakeAgentTarget`, `HttpTarget`, `PlaywrightChatTarget`, `LangGraphTarget` |
| `src/llmqa/agents/` | Agent testing: trajectory, argument/trajectory matchers, tool policy, agent cases and attack evaluator |
| `src/llmqa/datasets/` | Golden-case and attack-case models plus YAML/JSONL loaders |
| `src/llmqa/metrics/` | Deterministic metrics, `Judge` protocol, `FakeJudge`, versioned judge prompts |
| `src/llmqa/security/` | Payload library (YAML), canary tokens, leak checks |
| `src/llmqa/tracing/` | `Tracer` protocol, no-op/in-memory, LangSmith and Langfuse adapters, trace assertions |
| `src/llmqa/reporting/` | Results, failure classification, GO/CAUTION/NO-GO verdict, Markdown/JSON reports |
| `src/llmqa/pytest_plugin.py` | Fixtures, markers, `--live`, `--n-runs`, `--strict-trace`, report output |
| `templates/rag-chatbot/` | Copy-able RAG test project, runnable offline |
| `templates/agent-tools/` | Copy-able tool-using agent test project (tools policy, trajectories, agent attacks), runnable offline |
| `Companies/` | One folder per client (git-ignored except `_template/`); see `Companies/README.md` |
| `tests/` | Offline self-tests of the framework |

## Start a company project

1. `Companies/<company>/`: copy `Companies/_template/`. Put client material in `inputs/` (documents in
   `inputs/docs/`, URLs in `inputs/links.md`, the client's repo cloned into `inputs/repo/`).
2. Ask the agent to run discovery (`docs/07-project-discovery-guide.md`) and fill `QA/discovery.md`.
3. Agree the strategy in `QA/strategy.md`, copy the matching template's `datasets/`, `targets.yaml`
   and `tests/` into `Companies/<company>/QA/`, and adapt them.
4. Run offline, then live with approval: `uv run pytest Companies/<company>/QA/tests --strict-trace`.

Start reading at `docs/00-INDEX.md`.
