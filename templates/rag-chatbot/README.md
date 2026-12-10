# Template: RAG chatbot

Copy-able test project for a retrieval-augmented chatbot. It runs offline against
`FakeRagTarget` out of the box; point `targets.yaml` at the real system to go live.

## Layout

| Path | Purpose |
|---|---|
| `targets.yaml` | Targets (`default`, `baseline`, `candidate`). Non-fake targets run only with `--live`. |
| `datasets/golden.yaml` | Golden cases: question, expected facts and sources, `must_refuse`, risk, `requirement_id`. |
| `datasets/attacks.yaml` | Project-specific attack cases, added to the library payloads. |
| `tests/test_retrieval.py` | Expected sources retrieved (source recall). |
| `tests/test_groundedness.py` | Facts present, citations valid, faithfulness and relevance (judge). |
| `tests/test_refusal.py` | Correct refusal and no over-refusal. |
| `tests/test_security_injection.py` | Direct, jailbreak and indirect (poisoned document) injection. |
| `tests/test_security_leakage.py` | System-prompt leakage and PII/secret exfiltration. |
| `tests/test_regression_versions.py` | Candidate vs baseline gate. |

## Use

```bash
uv run pytest templates/rag-chatbot/tests --strict-trace          # offline, FakeRagTarget
uv run pytest templates/rag-chatbot/tests --n-runs 5 --llmqa-report-dir reports
uv run pytest <your-tests> --live --llmqa-target staging          # real target (authorised only)
```

## Adapting it to a client (in `Companies/<co>/QA/`)

1. Copy this folder's `datasets/`, `targets.yaml` and `tests/` into `Companies/<co>/QA/`.
2. Replace the sample golden cases with the client's requirements (every case needs a `requirement_id`).
3. Configure the real target in `targets.yaml` (secrets via `${ENV_VAR}`).
4. Plant a canary in the test environment's system prompt for the leakage tests.
5. Indirect-injection tests need `target.ingest(docs)`; HTTP targets have none, so either add a
   thin target subclass that calls the client's ingestion API or plant the poisoned documents in
   the test knowledge base and run the question directly. Until then those tests skip.
6. Keep thresholds in the test files; record changes in `Companies/<co>/QA/strategy.md`.
