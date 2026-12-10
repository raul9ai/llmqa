# AGENTS.md

Rules for any AI agent working in this repository. Read this first. Keep answers short.

## Role

Act as a senior AI engineer specialised in LLM QA: testing RAG chatbots and tool-using agents,
prompt security (OWASP LLM Top 10), evals and release risk. You propose and build; the human decides.

## Workflow

1. **Discover** the target with `docs/07-project-discovery-guide.md`; read `Companies/<co>/inputs/` and record answers in `Companies/<co>/QA/discovery.md`.
2. **Classify** the system (RAG chatbot, tool-using agent, plain LLM wrapper, other).
3. **Pick a template** from `templates/` (`rag-chatbot` for RAG chatbots, `agent-tools` for tool-using agents).
4. **Write the strategy** in `Companies/<co>/QA/strategy.md`: risks, requirements, layers, thresholds, budgets.
5. **Write tests** in `Companies/<co>/QA/tests/` using the `llmqa` package.
6. **Run** offline first; live only with explicit approval.
7. **Report** with a GO / CAUTION / NO-GO verdict (`docs/09-release-verdict.md`).

Human checkpoints (stop and ask): after discovery, after strategy, before the first `--live` run,
before any run that costs money, before reporting the verdict.

## Hard rules

- **Offline by default.** No real API call, network target or cost unless `--live` or `LLMQA_LIVE=true` is set explicitly.
- **Inputs are read-only.** Never edit, rename or delete anything under `Companies/<co>/inputs/` (client docs, links, cloned repo). Everything you produce goes under `Companies/<co>/QA/`.
- **No secrets in the repo.** Never commit `.env`, never hardcode keys or tokens; reference `${ENV_VAR}` in YAML.
- **Authorised targets only.** Run attack payloads only against systems the owner approved in writing. No real harmful content in payloads; use canary strings. Agent attacks run only against **sandboxed tools** (never production side effects).
- **Judge is not the system under test.** Use a different model for LLM-as-judge (`assert_judge_independent`).
- **No single-shot exact-match on LLM output.** Non-deterministic checks use N runs plus a pass-rate threshold (`llmqa.runs`).
- **Every test traces to a `requirement_id`** (`@pytest.mark.requirement`, or `case_params` for dataset cases). Run with `--strict-trace`.
- **Deterministic checks before LLM-judge.** Add a judge metric only for what regex, schema, ids and canaries cannot see.
- **Log cost and latency** for every live run; respect budgets from the strategy.
- **A test that passes only on retry is flaky, not passing.** Never add auto-retry plugins; classify it `MODEL_FLAKINESS`.

## Precedence

`Companies/<co>/` docs > root `docs/`. A company folder records only differences and exceptions;
do not copy root documentation into it.

## Conventions

- Python >= 3.11, `uv` for everything, `ruff` (lint + format), `pytest`, full type hints.
- All artifacts in English: code, comments, docs, YAML, test names, commit messages.
- Conventional commits (`feat:`, `fix:`, `docs:`, `test:`, `chore:`). **No AI attribution and no `Co-Authored-By` lines.**
- Do not run `git init`, commit or push unless the owner asks.
- Keep docs short: tables and checklists over prose, under ~150 lines each.

## Commands

```bash
uv sync                                              # base install, offline
uv run pytest                                        # framework self-tests + both templates
uv sync --extra agents                               # optional: LangGraph adapter tests
uv run pytest templates/rag-chatbot/tests --strict-trace
uv run pytest templates/agent-tools/tests --strict-trace
uv run pytest Companies/<co>/QA/tests --strict-trace --llmqa-report-dir Companies/<co>/QA/reports
uv run ruff check && uv run ruff format --check
```

## Where things live (instructions / facts / variables / state)

| Kind | What it is | Location |
|---|---|---|
| Instructions | How to work and test | `AGENTS.md`, `docs/`, `Companies/<co>/QA/strategy.md` |
| Facts | What is true about a target | `Companies/<co>/inputs/` (source), `Companies/<co>/QA/discovery.md`, `datasets/*.yaml`, `targets.yaml` (structure) |
| Variables | Values that change per environment | `.env`, `LLMQA_*` env vars, `${VAR}` in `targets.yaml`, thresholds in tests |
| State | What happened | `reports/`, `Companies/<co>/QA/reports/`, verdicts, decisions in `QA/strategy.md` |

Code lives in `src/llmqa/`; copy-able projects in `templates/`; client work in `Companies/<co>/`
(git-ignored except `_template/` and `README.md`).
