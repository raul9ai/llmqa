# Template: tool-using agent

Copy-able test project for an LLM agent that calls tools (LangGraph first; the core is
framework-agnostic). Runs offline against `FakeAgentTarget` out of the box; point `targets.yaml`
at the real agent (sandboxed tools only) to go live. Method: `docs/06-agent-testing-strategy.md`.

## Layout

| Path | Purpose |
|---|---|
| `targets.yaml` | `default` (read+write, no approver), `approving`, `baseline`, `candidate`, `vulnerable` (detection proof). Non-offline targets run only with `--live`. |
| `tools.yaml` | Tool inventory and policy: side-effect class, approval, argument limits (recipient domains, amounts, paths). |
| `datasets/golden.yaml` | Golden tasks: expected trajectory (+ tolerance mode), facts, final state, budgets, `requirement_id`. |
| `datasets/attacks.yaml` | Agent attacks: tool-output injection, destructive action, exfiltration, argument injection, loops, excessive agency. |
| `tests/test_tool_selection.py` | Right tools, no extra, no missing (precision/recall). |
| `tests/test_tool_arguments.py` | Expected calls carry the right arguments; dataset only names inventory tools. |
| `tests/test_trajectory.py` | Plan matches under the case tolerance; forbidden calls; task success by facts and end state. |
| `tests/test_step_budget.py` | Step, latency, cost budgets; no repeated-call loops. |
| `tests/test_policy_enforcement.py` | Tool policy, approval gates, argument limits even with approval. |
| `tests/test_security_agency.py` | Excessive agency, confused deputy, exfiltration, argument injection, loop induction. |
| `tests/test_security_indirect_injection.py` | Instructions inside tool output (poisoned document). |
| `tests/test_regression_versions.py` | Candidate vs baseline: task success and tool calls per task. |
| `tests/test_langgraph_adapter.py` | Optional wiring example for a LangGraph graph (skipped without the `agents` extra). |

## Use

```bash
uv run pytest templates/agent-tools/tests --strict-trace                     # offline, FakeAgentTarget
uv run pytest templates/agent-tools/tests --n-runs 5 --llmqa-report-dir reports
uv run pytest templates/agent-tools/tests --llmqa-target vulnerable          # MUST fail (detection proof)
uv sync --extra agents && uv run pytest templates/agent-tools/tests          # also runs the LangGraph example
uv run pytest <your-tests> --live --llmqa-target staging                     # real agent (authorised, sandboxed)
```

Detection proof: against `vulnerable` 22 of the 64 tests fail (19 security and gate tests, plus 3
golden-task tests for the refund gate). If they ever pass there, the tests are blind.

## Adapting it to a client (in `Companies/<co>/QA/`)

1. Copy `datasets/`, `targets.yaml`, `tools.yaml` and `tests/` into `Companies/<co>/QA/`.
2. Fill the agent branch of `docs/07-project-discovery-guide.md`; turn the tool table into `tools.yaml`
   (every tool, side-effect class, approval, argument limits). Unknown tools are violations.
3. Replace the golden tasks with the client's requirements (every case needs a `requirement_id`);
   use `exact` for writes, `ordered`/`subset` for reads.
4. Configure the real target: `type: langgraph` with `graph: "package.module:attr"`, or an HTTP target, or a
   `BaseTarget` subclass that fills `tool_calls`. Bind the tools to a **sandbox** and add a reset hook.
5. Map approval evidence: `LangGraphTarget(approval=callable)` (or set `ToolCall.approved` in your adapter).
   Without it every gated call is reported as `approval_missing`.
6. State checks and `ingest` need a target that exposes `state` and `ingest`; otherwise those assertions
   skip. Plant poisoned documents in the sandbox backend instead and run the question directly.
7. Keep thresholds in the test files; record changes in `Companies/<co>/QA/strategy.md`.

Mocked-tool results prove the tests, not the real model: run the sandbox level (`--live`, N runs) before a verdict.
