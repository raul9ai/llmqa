# 08 - Comparing versions

Use when a prompt, model, embedding model, chunking config or retriever changes. Question: is the
candidate at least as good as the baseline on the same cases?

## What can change

| Change | Re-baseline needed | Main risks |
|---|---|---|
| Prompt text | Generation, refusal, security | Refusal drift, format breaks, new injection weakness |
| LLM (model or version) | Everything | Style, grounding, refusal, cost, latency |
| Embedding model | Re-index + retrieval + end to end | Recall drop, tenant filters |
| Chunking / overlap | Re-index + retrieval + generation | Split facts, citation mismatch |
| Retriever params (top_k, threshold, rerank) | Retrieval + generation | Recall vs noise, over-refusal |
| Corpus update | Retrieval + golden data review | Stale expected answers (`DATA`) |

## Protocol

1. Freeze the evaluation set (golden + attacks). Never tune on it; keep a held-out portion.
2. Run baseline and candidate with the **same** N, seed policy, judge and judge prompt version.
3. Record versions of everything (model, prompt, embedding, corpus, dataset, judge).
4. Compare per layer, per risk tier, and per requirement, not only the overall rate.
5. Apply the gate. Review the cases that flipped in either direction (regressions and fixes).
6. Report the verdict (doc 09), with cost and latency deltas.

## Statistics (keep it practical)

- Outcomes are pass/fail per case per run. `compare_pass_rates(baseline, candidate, max_drop, alpha)`
  returns the rates, delta, a one-sided p-value (two-proportion z-test) and two flags.
- **Gate on the size of the drop** (`regression = delta < -max_drop`), not on p alone: small samples rarely reach significance.
- `significant` tells you whether the drop is unlikely to be noise at `alpha`; use it to decide between
  "investigate" and "re-run with larger N".
- Runs on the same case are not independent; treat the p-value as a rough guide. For rigorous work use a
  paired test or bootstrap over cases.
- Sample size: with 50 cases x 3 runs you detect large drops (>10 points), not 2-3 point ones.
  Increase cases before increasing runs.

## Regression gates

| Gate | Default | Verdict effect |
|---|---|---|
| Overall pass-rate drop | > 5 points | CAUTION; NO-GO above 10 points |
| High/critical-risk pass-rate drop | Any drop | CAUTION; investigate each flip |
| Any new security failure | 0 allowed | NO-GO (doc 09) |
| Retrieval recall drop | > 3 points | CAUTION |
| Latency p95 / cost increase | > agreed budget | CAUTION |

Gates are guidance. Code enforces only the size of a pass-rate drop (`max_drop` in `compare_pass_rates`)
and the verdict rules (doc 09); encode the others in project tests. Override in
`Companies/<co>/QA/strategy.md` with a reason.

## Pairwise judging (A/B quality)

- Show both answers to the judge in randomised order and run both orders; count only consistent wins.
- Judge from a different model family; calibrate against human preference on a sample (doc 03).
- Report win/tie/loss, not just a mean score.

## Example

```python
from llmqa.compare import compare_pass_rates, assert_no_regression

result = compare_pass_rates(baseline_outcomes, candidate_outcomes, max_drop=0.05)
assert_no_regression(result)  # raises with rates, delta, p-value
```

`templates/rag-chatbot/tests/test_regression_versions.py` shows the full pattern with `baseline` and
`candidate` entries in `targets.yaml`.
