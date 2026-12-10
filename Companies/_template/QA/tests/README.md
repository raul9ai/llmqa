# tests/

Company tests import the root `llmqa` package. Run from the repository root so the root
`pyproject.toml` (pytest config) and the auto-registered `llmqa` plugin apply:

```bash
uv run pytest Companies/<company>/QA/tests --strict-trace --llmqa-report-dir Companies/<company>/QA/reports
```

Start by copying from `templates/rag-chatbot/`: `tests/*.py`, plus `datasets/` and `targets.yaml`
into `QA/` (one level above this folder; the plugin looks for `targets.yaml` and `datasets/` in the
nearest ancestor of the test file).

Minimal example:

```python
import pytest
from llmqa.metrics import contains_facts
from llmqa.runs import assert_pass_rate, run_n


@pytest.mark.rag
@pytest.mark.requirement("REQ-RETURNS")
@pytest.mark.severity("high")
def test_return_window(target, n_runs, llmqa_meta):
    stats = run_n(
        lambda: contains_facts(target.ask("How long can I return an item?").answer, ["30 days"]).passed,
        n_runs,
    )
    llmqa_meta.update(pass_rate=stats.rate, n_runs=stats.n)
    assert_pass_rate(stats, 0.9)
```

Real targets are skipped unless `--live` is passed. Pick one with `--llmqa-target <name>`.
