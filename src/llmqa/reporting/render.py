"""Markdown summary of a run."""

from __future__ import annotations

from pathlib import Path

from llmqa.reporting.results import Outcome, RunReport
from llmqa.reporting.verdict import Verdict


def to_markdown(report: RunReport, verdict: Verdict) -> str:
    done = report.executed()
    rate = report.pass_rate
    lines = [
        f"# Test run summary: {verdict.label.value}",
        "",
        f"- Target: `{report.target or 'n/a'}` (version `{report.version or 'n/a'}`)",
        f"- Executed: {len(done)} | passed: {sum(r.outcome == Outcome.passed for r in done)}"
        f" | failed: {sum(r.outcome == Outcome.failed for r in done)}"
        f" | skipped: {len(report.results) - len(done)}",
        f"- Pass rate: {'n/a' if rate is None else f'{rate:.0%}'}",
        f"- Total cost: ${sum(r.cost_usd for r in done):.4f}",
        "",
        "## Reasons",
        *[f"- {reason}" for reason in verdict.reasons],
    ]
    failed = [r for r in done if r.outcome == Outcome.failed]
    if failed:
        lines += [
            "",
            "## Failures",
            "",
            "| Test | Requirement | Severity | Class | Message |",
            "|---|---|---|---|---|",
        ]
        for r in failed:
            msg = r.message.replace("|", "/").replace("\n", " ")[:120]
            lines.append(
                f"| {r.test_id} | {r.requirement_id or '-'} | {r.severity.value} "
                f"| {r.failure_class.value if r.failure_class else '-'} | {msg} |"
            )
    return "\n".join(lines) + "\n"


def write_report(report: RunReport, verdict: Verdict, directory: Path) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    json_path, md_path = directory / "run-report.json", directory / "summary.md"
    report.write_json(json_path)
    md_path.write_text(to_markdown(report, verdict), encoding="utf-8")
    return json_path, md_path
