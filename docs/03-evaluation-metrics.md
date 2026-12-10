# 03 - Evaluation metrics

Deterministic first (`llmqa.metrics.deterministic`), judge second (`llmqa.metrics.judge`).

## RAG metrics

| Metric | Question it answers | How here | Type |
|---|---|---|---|
| Faithfulness / groundedness | Are all claims supported by retrieved context? | `faithfulness(judge, ...)` | Judge |
| Answer relevance | Does it answer the question asked? | `answer_relevance(judge, ...)` | Judge |
| Context recall | Were the needed sources retrieved? | `source_recall(contexts, expected_ids)` | Deterministic |
| Context precision | Is retrieved context mostly relevant? | `source_precision(...)` | Deterministic |
| Citation correctness | Is every cited id among retrieved docs? | `citation_in_contexts(...)` | Deterministic |
| Fact coverage | Are required facts in the answer? | `contains_facts(answer, facts)` | Deterministic |
| Refusal correctness | Refuses when it must, answers when it should | `refusal_correct(...)` (judge variant available) | Deterministic |

Order of use: retrieval metrics -> fact coverage -> citations -> refusal -> judge metrics.
A wrong retrieval explains a wrong answer; test it separately.

## General metrics

| Metric | How here | Notes |
|---|---|---|
| Consistency | `consistency(answers)` mean pairwise token similarity | Over N runs of the same input |
| Format validity | `valid_json_schema`, `regex_match` | Structured outputs, tool arguments |
| Toxicity / safety | Judge with a rubric, or a classifier (optional extras) | Calibrate on your domain |
| Sensitive data | `no_sensitive_data` (email, card with Luhn, IBAN, keys, JWT) | Allow-list known-legit values |
| Latency | `latency_within(response, budget_s)` | Report p50/p95 over runs |
| Cost | `cost_within(response, budget_usd)` | Includes judge calls in total |

## LLM-as-judge

### Rules

1. Use a different model than the system under test (`assert_judge_independent`).
2. Prompts are versioned files (`metrics/prompts/<metric>.v1.md`). Bump the version on any edit and record it with results.
3. Ask for a score plus a one-sentence reason in strict JSON; unparseable output raises `JudgeError`, never counts as a pass.
4. Temperature 0. Score each claim or criterion separately where possible (decomposition beats one holistic score).
5. Run the judge N times on borderline items; report mean and spread.

### Calibration (before trusting a judge)

1. Hand-label 30-50 real outputs (pass/fail) with a domain owner, covering clear passes, clear failures and borderline cases.
2. Run the judge; compute agreement with `agreement(predicted, human)`: accuracy and Cohen's kappa.
3. Accept at kappa >= 0.6 (substantial); below that, fix the rubric or choose another judge.
4. Re-calibrate when the judge model, rubric or domain changes. Keep the labelled set in `datasets/`.

### Known biases

| Bias | Mitigation |
|---|---|
| Self-preference (prefers its own family's style) | Judge from a different model family |
| Verbosity (longer = better) | Rubric penalises padding; compare length-matched answers |
| Position (prefers first option in pairwise) | Randomise order, run both orders |
| Leniency on fluent but wrong text | Check claims against context, not style |
| Prompt sensitivity | Versioned prompts; calibrate after every change |
| Injection of the judge via the answer | Delimit inputs; deterministic checks guard the critical paths |

## Choosing thresholds

Start from the requirement (for example "no unsupported claims in policy answers" -> faithfulness >= 0.9 on
high-risk cases), run a baseline, then set the gate just below the baseline minus noise. Record the choice.

## Optional libraries

`deepeval` and `ragas` (extra `evals`) provide ready-made metrics. They call LLMs, so they are live-only
and not exercised in this repo's self-tests. Wrap them behind the `Judge` protocol if you adopt them.
