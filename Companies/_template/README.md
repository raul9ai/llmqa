# <Company> - LLM QA project

Copy this folder to `Companies/<company>/` and replace the placeholders.

| Folder | Owner | Purpose |
|---|---|---|
| `inputs/` | Client | Everything the client gives us. **Read-only for the agent.** |
| `inputs/docs/` | Client | PDFs, requirements, specs, designs, screenshots (see its README) |
| `inputs/links.md` | Client | URLs: web app, staging, API docs, dashboards. No secrets |
| `inputs/repo/` | Client | The client's repository (cloned here, git-ignored) |
| `QA/` | QA / agent | Everything QA produces |
| `QA/discovery.md` | Agent | What the target is, with evidence from `inputs/` |
| `QA/strategy.md` | QA | Strategy, thresholds, budgets, decisions; only differences from root docs |
| `QA/targets.yaml`, `QA/datasets/` | QA | Add when you adapt a template (see `templates/rag-chatbot`) |
| `QA/tests/` | QA | Company tests, written against `llmqa` (see `QA/tests/README.md`) |
| `QA/reports/` | QA | Run output (`--llmqa-report-dir`) |

## Run

From the repository root:

```bash
uv run pytest Companies/<company>/QA/tests --strict-trace --llmqa-report-dir Companies/<company>/QA/reports
```

Status: [ ] inputs received  [ ] discovery  [ ] strategy approved  [ ] tests written  [ ] offline run green  [ ] live run approved  [ ] verdict reported
