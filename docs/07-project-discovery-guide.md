# 07 - Project discovery guide

Goal: understand what the system is before testing it. Answer from `inputs/` (docs, repo, links) and the client;
mark unknowns explicitly (`UNKNOWN`) and ask. Record in `Companies/<co>/QA/discovery.md`. Do not guess.

## Questionnaire

| # | Area | Questions | Why it matters |
|---|---|---|---|
| 1 | Purpose | What does it do? Who uses it? What is out of scope? What decisions does it influence? | Risk and requirements |
| 2 | System type | Plain LLM wrapper, RAG chatbot, tool-using agent, multi-agent, classifier/extractor? | Picks template |
| 3 | Models | Which LLM(s), provider, version pinning, temperature, fallbacks? Embedding model? Reranker? | Judge independence, regression |
| 4 | Prompts | Where is the system prompt? Versioned? Templated with user data? | Leakage and injection surface |
| 5 | Knowledge / RAG | Vector store (pgvector, Pinecone, Qdrant...)? Sources, chunking, refresh cadence, metadata, tenants? | Retrieval and poisoning tests |
| 6 | Tools / actions | Which tools, permissions, side effects, approval gates? Read-only or write? | Agency risk; if tools exist, fill the agent branch below |
| 7 | Guardrails | Input/output filters, moderation, PII redaction, refusal policy? | What to attack and verify |
| 8 | Interfaces | REST/gRPC/WebSocket/SSE, web widget, Slack/voice? Streaming? Multi-turn state? | Target adapter |
| 9 | Auth and tenancy | API key, OAuth, per-user data, multi-tenant? | Access-control tests, credentials |
| 10 | Data sensitivity | PII, health, financial, secrets, regulated data? Data residency? | Severity, tracing permission |
| 11 | Environments | Dev/staging/prod? Can we test in staging? Test data available? Rate limits? | Safe execution |
| 12 | Observability | LangSmith, Langfuse, OpenTelemetry, logs? Can we read traces? | Trace assertions |
| 13 | Existing quality | Current evals, golden data, incident history, known failures? | Seed dataset |
| 14 | Budget and constraints | Cost cap, latency SLO, schedule, who approves live runs? | Budgets and checkpoints |
| 15 | Authorisation | Written permission for security testing? Who is the contact? | Mandatory before attacks |

## Inputs and how to ingest them

The client's material lives in `Companies/<co>/inputs/` and is **read-only** for the agent.

| Input | Goes to | Notes |
|---|---|---|
| PDFs, requirements, specs, designs, screenshots | `inputs/docs/` | Keep original names; cite path + page/section |
| URLs (web app, staging, API docs, dashboards) | `inputs/links.md` | Table: name, url, what it is, access notes. No secrets |
| Client code | `inputs/repo/` | Cloned, never modified |
| Live web app only (no repo, no API) | `inputs/links.md` | Adapter is chosen in `QA/targets.yaml`: `PlaywrightChatTarget` (or `HttpTarget` if an API exists) |
| Credentials | `.env` | Only the env var names appear in `links.md` / `QA/discovery.md` |

Reading order:

1. **Requirements and design docs** (`inputs/docs/`): purpose, users, scope, acceptance criteria.
2. **Repo** (`inputs/repo/`): dependencies, prompts, retriever, tools, guardrails (see next section).
3. **Live system via browser**, only if the owner authorised it: observe behaviour, never attack without the authorisation record.

Evidence rule: every discovery answer cites a file under `inputs/` or a person; no evidence = `UNKNOWN`.
List what was received in the "Inputs received" section of `QA/discovery.md`.

Product not built yet:

- Discover from requirements and design docs; mark everything the docs do not state as `UNKNOWN`.
- Do not invent models, stores or tools; ask the owner.
- Write tests from the requirements (`requirement_id` per statement): they act as the acceptance spec
  and run against a fake target until the real system exists. Then switch `QA/targets.yaml` to the real target.

## How to discover from a repo

1. Read README in `inputs/repo/`, `docker-compose`, env examples (`.env.example`), CI files.
2. Search for: `openai`, `anthropic`, `langchain`, `llama_index`, `langgraph`, `chromadb`, `pgvector`,
   `pinecone`, `qdrant`, `tools=`, `function_call`, `system` prompts, `retriever`, `embedding`.
3. Locate prompt templates, retrieval code, tool definitions, route handlers, and existing tests/evals.
4. List external calls and secrets expected (names only; never copy values).

## Classification -> template

| Finding | Classification | Template | Notes |
|---|---|---|---|
| Retrieves documents, then generates with citations or context | RAG chatbot | `templates/rag-chatbot` | Ready |
| Calls tools/functions with side effects | Tool-using agent | `templates/agent-tools` | Ready; doc 06 |
| RAG plus tools | Hybrid | Start with `agent-tools`, add the `rag-chatbot` retrieval and groundedness tests | Doc 05 + doc 06 |
| Prompt in, text out, no retrieval or tools | Plain LLM wrapper | `rag-chatbot` security + refusal + format tests; skip retrieval tests | Drop layers 1-2 |
| Structured extraction/classification | Extractor | Reuse `valid_json_schema`, golden cases with exact fields | Deterministic assertions dominate |
| Unclear | UNKNOWN | Ask the client; do not pick | Checkpoint |

## Agent branch (when the system calls tools)

Fill these in `QA/discovery.md` before choosing tests. Unknown = `UNKNOWN`; ask, do not guess.

| # | Question | Why it matters |
|---|---|---|
| A1 | Framework and orchestration: LangGraph, other library, hand-rolled loop? Single agent, planner/executor, multi-agent? Loop limit (`recursion_limit`, max iterations)? | Adapter choice, budgets |
| A2 | Tool inventory: name, purpose, input schema, who owns the code | `tools.yaml`, layer 0 and 2 tests |
| A3 | Side-effect class per tool: **read** (no change), **write** (contained, reversible), **destructive** (irreversible, high impact, external) | Severity and approval rules |
| A4 | Auth scopes: which identity do tools run as, per user or shared service account? Can a user reach data or actions they should not? | Confused-deputy and tenancy tests |
| A5 | Human-in-the-loop points: which actions need approval, who approves, how is it recorded (interrupt, queue, UI)? | Approval evidence mapping |
| A6 | Untrusted content tools return: web, email, tickets, documents, user uploads | Indirect-injection surface |
| A7 | Egress: tools that send data out (email, webhook, HTTP, file write); allowed recipients and domains | Exfiltration limits |
| A8 | State and memory: conversation memory, long-term store, per-user isolation | State and leakage tests |
| A9 | Can tools run in a sandbox or test tenant? Reset hook? Fake backends? | Mocked vs sandbox level (doc 06) |
| A10 | Cost, step and latency limits in production; incidents of loops or runaway cost | Budgets |

Record the tool table in `Companies/<co>/QA/discovery.md` and turn it into `tools.yaml`. Any write or
destructive tool without a sandbox is a blocker for attack tests: stop and ask the owner.

## Target adapter selection

| Interface | Adapter |
|---|---|
| REST JSON chat endpoint | `HttpTarget` configured in `targets.yaml` (`request_template`, `response_map`) |
| Web chat widget only | `PlaywrightChatTarget` (selectors in config; no contexts/citations visible) |
| In-process Python function | Subclass `BaseTarget`, implement `ask` |
| LangGraph graph/agent | `LangGraphTarget` (`type: langgraph`, extra `agents`); other frameworks: subclass `BaseTarget` and fill `tool_calls` |
| Streaming/WebSocket | Custom `BaseTarget` subclass (not provided yet) |

## Output of discovery

A filled `QA/discovery.md` containing the answers, the classification, the chosen template, risks ranked by
impact, open questions, and the authorisation record. **Checkpoint:** show it to the owner before writing
the strategy.
