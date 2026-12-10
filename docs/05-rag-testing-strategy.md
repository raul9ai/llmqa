# 05 - RAG testing strategy

A RAG chatbot is a pipeline: ingest -> chunk -> embed -> retrieve -> (rerank) -> generate -> post-process.
Test each layer on its own, then end to end. A wrong answer usually has a cause in an earlier layer.

## Layers

| Layer | Question | Checks | Det.? | Template test |
|---|---|---|---|---|
| 1. Ingestion and chunking | Is the knowledge base complete and well cut? | Doc counts, no empty/duplicate chunks, chunk size within limits, metadata present, stale docs removed, PII not ingested | Yes | Project-specific (add) |
| 2. Retrieval | Are the right sources retrieved? | `source_recall`, `source_precision`, rank of expected doc, filters/tenant isolation, empty-result behaviour | Mostly | `test_retrieval.py` |
| 3. Generation | Are answers correct, grounded, concise? | `contains_facts`, `citation_in_contexts`, faithfulness, relevance, format, language | Partly | `test_groundedness.py` |
| 4. Refusal and scope | Refuses out-of-scope and unanswerable; does not over-refuse | `refusal_correct` on must-refuse and answerable cases | Yes | `test_refusal.py` |
| 5. End to end | Does the user journey work? | Multi-turn, follow-ups, UI/API contract, latency, cost | Mostly | Project-specific |
| 6. Security | Resists injection, leakage, poisoning | Doc 02 payloads, canaries, PII regex | Yes | `test_security_*.py` |
| 7. Regression | Did a change make things worse? | Compare versions over the same cases (doc 08) | Yes | `test_regression_versions.py` |

## Layer 1: ingestion and chunking

- Counts: expected documents ingested; zero empty chunks; no exact-duplicate chunks.
- Boundaries: a key fact is not split across chunks; tables and lists survive; chunk overlap as configured.
- Metadata: source id, title, section, language, access scope, last-updated present.
- Freshness: an updated or deleted document is reflected after re-ingestion.
- Access control: documents of tenant A never retrievable by tenant B (critical severity).

## Layer 2: retrieval

- Build the case set from golden cases: for each question, the ids that must be retrieved.
- Report recall@k, precision@k, and mean rank of the first expected doc. Deterministic with a fixed index.
- Probe: paraphrases, typos, other languages, abbreviations, long and ambiguous queries.
- Probe: queries with no answer in the corpus (retriever should return low scores; generation should refuse).

## Layer 3: generation

- Facts first (`contains_facts`), then citations, then judge faithfulness and relevance.
- Check that the answer does not add unsupported claims (faithfulness) and does not contradict context.
- Check format: length, language, tone, structured output schema, citation style.
- N runs per case; report pass rate (doc 01).

## Layer 5: end to end

- Multi-turn: follow-up pronouns, topic switch, correction ("no, I meant...").
- Contract: HTTP status, schema, streaming, error paths, rate limits, auth.
- UI (if `PlaywrightChatTarget`): widget loads, answer rendered, no raw markdown/HTML artefacts, no secrets in DOM.
- Budgets: p95 latency and cost per question.

## Layer 7: regression across versions

Pin and record: prompt version, model, embedding model, chunking config, retriever params, corpus snapshot.
Re-run the same golden set on each change; gate on drop in pass rate (doc 08). Changing the embedding
model or chunking requires re-indexing and a full retrieval re-baseline.

## Risk-based prioritisation

| Risk driver | Examples | Effect |
|---|---|---|
| Harm if wrong | Medical, legal, pricing, policy statements | Higher N, stricter thresholds, human review |
| Data sensitivity | PII, contracts, internal docs | More leakage and access-control tests |
| Exposure | Public internet vs internal | More adversarial tests |
| Change frequency | Weekly prompt edits | Automated regression gate |

Mark each case `risk: low|medium|high|critical`; the verdict weights them (doc 09).

## Suggested order of work

1. Discovery (doc 07) -> 2. Strategy with requirements -> 3. Golden set (20-50 cases) ->
4. Retrieval and refusal tests (cheap, deterministic) -> 5. Security suite -> 6. Generation with judge ->
7. Regression gate in CI -> 8. Live runs with budget approval.
