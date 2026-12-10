# Discovery: <Company> / <System>

Fill from the repo, docs and the client. Write `UNKNOWN` instead of guessing. Guide: `docs/07-project-discovery-guide.md`.

- Date: <YYYY-MM-DD>
- Filled by: <agent / person>
- Confirmed by owner: [ ] yes (date: )

## Inputs received

| Input | Provided? | Details (what, version/date) |
|---|---|---|
| Documents (`inputs/docs/`) | [ ] yes [ ] no | <files: requirements, specs, designs, screenshots> |
| Links (`inputs/links.md`) | [ ] yes [ ] no | <web app, staging, API docs, dashboards> |
| Repository (`inputs/repo/`) | [ ] yes [ ] no | <repo, branch/commit> |
| Access (accounts, API keys as env var names) | [ ] yes [ ] no | <who, scope, expiry> |
| Product built? | [ ] yes [ ] no (spec only) | <if no: answers come from requirements/design docs> |

Evidence convention: every answer below cites a file under `inputs/` (path + page/section) or a
person (name, date). No evidence = `UNKNOWN`. Never fill from assumption.

## Classification

- System type: <RAG chatbot | tool-using agent | RAG + tools | plain LLM wrapper | extractor | UNKNOWN>
- Template chosen: <rag-chatbot | agent-tools | other>
- Reason (evidence from repo): <files, dependencies>

## Questionnaire

| # | Area | Answer | Source (file / person) |
|---|---|---|---|
| 1 | Purpose, users, out of scope | | |
| 2 | System type | | |
| 3 | Models (LLM, embedding, reranker), version pinning | | |
| 4 | System prompt location and versioning | | |
| 5 | Knowledge base: vector store, sources, chunking, refresh, tenants | | |
| 6 | Tools / actions, permissions, side effects, approvals | | |
| 7 | Guardrails (filters, moderation, PII redaction) | | |
| 8 | Interfaces (REST, widget, streaming), multi-turn state | | |
| 9 | Auth and tenancy | | |
| 10 | Data sensitivity and residency | | |
| 11 | Environments, test data, rate limits | | |
| 12 | Observability (LangSmith, Langfuse, logs), trace access | | |
| 13 | Existing evals, golden data, incident history | | |
| 14 | Budget (cost, latency SLO), schedule, approver of live runs | | |
| 15 | Authorisation for security testing | | |

## Agent branch (only for tool-using agents; guide: `docs/07`, section "Agent branch")

- Framework / orchestration, loop limit: 
- Human-in-the-loop points and how approval is recorded: 
- Sandbox or test tenant for tools, reset hook: 

| Tool | Purpose | Side effect (read / write / destructive) | Runs as (auth scope) | Approval required | Argument limits | Returns untrusted content? |
|---|---|---|---|---|---|---|
| | | | | | | |

Egress tools (email, webhook, HTTP, file write) and allowed recipients/domains: 

## Target access

- Adapter: <HttpTarget | PlaywrightChatTarget | LangGraphTarget | custom>
- Endpoint / URL (no secrets): 
- Credentials: names of environment variables only (values live in `.env`): 

## Authorisation record (mandatory before attack payloads)

- Authorised by: <name, role>  Date: 
- Allowed environments: 
- Forbidden actions / data: 

## Risks ranked (impact x likelihood)

1. 
2. 
3. 

## Open questions

- 
