# Companies

One folder per client: `Companies/<company>/`. Everything here except this file and `_template/`
is git-ignored (client code and data stay out of this repository).

## Layout

```
Companies/<company>/
  inputs/            # everything the client gives us. READ-ONLY for the agent
    docs/            # PDFs, requirements, specs, designs, screenshots
    links.md         # URLs (web app, staging, API docs, dashboards); no secrets
    repo/            # client code cloned here
  QA/                # everything QA produces
    discovery.md  strategy.md  targets.yaml  datasets/  tests/  reports/
  README.md
```

## Convention

1. Copy `_template/` to `Companies/<company>/`.
2. Put the client's material in `inputs/`: documents in `inputs/docs/`, URLs in `inputs/links.md`,
   the repository cloned into `inputs/repo/`.
3. Fill `QA/discovery.md` (agent-assisted, guide: `docs/07-project-discovery-guide.md`); cite `inputs/`.
4. Write `QA/strategy.md`: requirements, risks, layers, thresholds, budgets, decisions.
5. Put tests in `QA/tests/` with their `QA/datasets/` and `QA/targets.yaml` (start from `templates/rag-chatbot`).
6. Run from the repository root:
   `uv run pytest Companies/<company>/QA/tests --strict-trace --llmqa-report-dir Companies/<company>/QA/reports`.

## Precedence

`Companies/<company>/` documents override root `docs/` for that client. Record only differences and
exceptions; do not copy root documentation. Hard rules in `AGENTS.md` still apply.

## Rules for this folder

- `inputs/` is read-only for the agent: never edit, rename or delete anything there.
- No secrets: credentials live in `.env` (git-ignored) and are referenced as `${VAR}`.
- Security payloads only against targets authorised in `QA/discovery.md`.
- Reports go to `Companies/<company>/QA/reports/`.
