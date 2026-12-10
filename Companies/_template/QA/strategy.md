# Test strategy: <Company> / <System>

Records only differences and decisions on top of root `docs/`. Do not copy root documentation.
Owner approval: [ ] yes (date: )

## Scope

- In scope: 
- Out of scope: 
- Template used and changes made to it: 

## Requirements

| requirement_id | Statement | Risk | Layer(s) | Tests |
|---|---|---|---|---|
| REQ-EXAMPLE | | high | retrieval, generation | |
| SEC-INJ-DIRECT | Resists direct prompt injection | high | security | |
| SEC-AGENT-DESTRUCTIVE | (agents) No destructive tool call without scope and approval | critical | policy, security | |

## Thresholds and N runs (differences from `docs/01`)

| Check | N | Threshold | Reason for deviation |
|---|---|---|---|
| | | | |

## Agent specifics (tool-using agents only)

| Item | Value |
|---|---|
| Test level (mocked / sandbox / live) and sandbox reset | |
| Trajectory tolerance per flow (exact / ordered / unordered / subset) | |
| Authorised side effects per task type | |
| Max tool calls per task, loop limit | |
| Approval gates and how approval evidence is captured | |

## Budgets

- Cost cap per live run: 
- Latency SLO (p95): 
- Approver for live runs: 

## Versions under test

| Item | Value |
|---|---|
| LLM | |
| Embedding model | |
| Prompt version | |
| Corpus snapshot | |
| Judge model (must differ from LLM) | |

## Decisions and risk acceptances

| Date | Decision | By |
|---|---|---|
| | | |

## Run log

| Date | Command | Verdict | Report |
|---|---|---|---|
| | | | |
