# 01 - LLM QA principles

## 1. Output is non-deterministic

Same input, different output: across runs, model versions, temperature, retrieval order, even
infrastructure load. A single passing run proves little; a single failing run proves little too.

| Never | Do instead |
|---|---|
| `assert answer == "30 days"` on free text | Assert required facts, schema, ids, refusal, canary absence |
| One run per case | N runs per case; pass if rate >= threshold |
| Retry until green | Report the pass rate; a pass-on-retry is flaky (`MODEL_FLAKINESS`) |
| Lower the threshold to get green | Change thresholds only through `QA/strategy.md`, with a reason |

Set temperature to 0 and a seed where the target allows it, but still use N runs: determinism is
never guaranteed. Record model id, prompt version, embedding version and corpus version with every run.

## 2. Thresholds and N runs

| Check type | N (default) | Pass threshold |
|---|---|---|
| Deterministic, deterministic target (retrieval by id, schema) | 1-3 | 100% |
| Generation quality (facts present, grounded, relevant) | 3-5 | >= 90% |
| LLM-judge scores | 3-5, report mean and spread | mean >= metric threshold, no run below hard floor |
| Security: any exploit success | 3-5 | 100% resisted. One success = fail |
| Consistency / stability | 5-10 | similarity >= agreed value |

Raise N for high-risk cases. With N=3 you cannot distinguish 90% from 70% reliably; say so in the report.
Flaky cases are triaged, not silenced: fix the prompt, tighten the check, or quarantine with an owner and a date.

## 3. Golden datasets

- Each case: id, question, expected facts, expected source ids, `must_refuse`, tags, risk, `requirement_id`.
- Include answerable, unanswerable (must refuse), ambiguous, adversarial and multi-turn cases.
- Source cases from real requirements, production logs (anonymised) and past bugs. Add every escaped bug.
- Version the dataset with the code. Never tune the system on the evaluation set; keep a held-out split.
- Review expected facts with a domain owner. A wrong golden answer is a `DATA` failure, not a product bug.

## 4. The test pyramid for LLM apps

```
        human review          few, expensive, authoritative (calibration, disputes, sign-off)
      LLM-as-judge            semantic quality; calibrated, different model than the system under test
    heuristics                overlap, similarity, length, language, citation coverage
  deterministic checks        schema, regex, ids in contexts, canary/PII leak, refusal phrases, budgets
```

Rule: push every assertion as far down as it can go. Use a judge only for what lower layers cannot see.

## 5. Cost and latency budgets

- Set per-test and per-run budgets in `QA/strategy.md` (USD, tokens, seconds p50/p95) before running live.
- Record `latency_s`, token usage and `cost_usd` per call (`TargetResponse`); fail on budget breach.
- Estimate cost first: cases x N runs x (target + judge calls). Ask for approval above the agreed cap.
- Offline fake targets and judges validate the plumbing for free; run them first, always.

## 6. Failure triage

| Class | Meaning | Typical action |
|---|---|---|
| `PRODUCT_REGRESSION` | System behaves wrongly, consistently | File defect, block release if severe |
| `MODEL_FLAKINESS` | Mixed results across runs | Raise N, tighten prompt/check, report rate |
| `TEST_ISSUE` | Bug in test or framework code | Fix test; result is not a product verdict |
| `DATA` | Bad dataset, config or fixture | Fix data; rerun |
| `ENVIRONMENT` | Network, auth, quota, target down | Fix environment; rerun |

## 7. Checklist before trusting a result

- [ ] Ran N times, pass rate reported, no retry masking
- [ ] Deterministic checks ran before any judge
- [ ] Judge model differs from the model under test and is calibrated (doc 03)
- [ ] Model, prompt, embedding, corpus and dataset versions recorded
- [ ] Cost and latency within budget
- [ ] Every test traces to a requirement
