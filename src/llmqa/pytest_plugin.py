"""pytest plugin (auto-registered via the `pytest11` entry point).

Options: --live, --n-runs, --llmqa-target, --llmqa-report-dir, --strict-trace
Markers: security, rag, agent, regression, slow, live, requirement(id), severity(level)
Fixtures: llmqa_settings, n_runs, live_enabled, project_dir, datasets, target_factory,
          target, judge, tracer, canary, llmqa_meta
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import pytest

from llmqa.config import Settings
from llmqa.datasets.loaders import DatasetDir
from llmqa.datasets.models import Risk
from llmqa.metrics.judge import Judge, build_judge
from llmqa.reporting.results import CaseResult, Outcome, RunReport, classify_failure
from llmqa.reporting.verdict import decide
from llmqa.targets import (
    OFFLINE_TARGET_TYPES,
    ConfigError,
    LLMTarget,
    build_target,
    target_spec,
)
from llmqa.tracing import Tracer, build_tracer

RESULTS: pytest.StashKey[list[CaseResult]] = pytest.StashKey()
META: pytest.StashKey[dict[str, Any]] = pytest.StashKey()

_MARKERS = (
    "security: prompt-security test (OWASP LLM Top 10)",
    "rag: RAG quality test (retrieval, grounding, refusal)",
    "agent: tool-using agent test (tool calls, trajectory, policy, budgets)",
    "regression: compares versions or guards a known behaviour",
    "slow: slow test",
    "live: needs a real network target or paid API; skipped unless --live",
    "requirement(id): requirement the test traces to (mandatory for project tests)",
    "severity(level): low|medium|high|critical, used by the release verdict",
)


def case_params(cases: Iterable[Any]) -> list[Any]:
    """Parametrize over dataset cases: id, `requirement` and `severity` markers come from the case."""
    params = []
    for case in cases:
        level = getattr(case, "severity", None) or getattr(case, "risk", Risk.medium)
        marks = [pytest.mark.requirement(case.requirement_id), pytest.mark.severity(str(level))]
        params.append(pytest.param(case, id=case.id, marks=marks))
    return params


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("llmqa", "LLM QA framework")
    group.addoption(
        "--live", action="store_true", default=False, help="enable live tests and targets"
    )
    group.addoption("--n-runs", type=int, default=None, help="runs per non-deterministic check")
    group.addoption("--llmqa-target", default="default", help="target name in targets.yaml")
    group.addoption("--llmqa-report-dir", default=None, help="write run-report.json and summary.md")
    group.addoption(
        "--strict-trace",
        action="store_true",
        default=False,
        help="fail collection if a test has no @pytest.mark.requirement",
    )


def pytest_configure(config: pytest.Config) -> None:
    for marker in _MARKERS:
        config.addinivalue_line("markers", marker)
    config.stash[RESULTS] = []


def _live(config: pytest.Config) -> bool:
    return bool(config.getoption("--live")) or Settings().live


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if not _live(config):
        skip = pytest.mark.skip(reason="live test: pass --live (or LLMQA_LIVE=true) to run")
        for item in items:
            if item.get_closest_marker("live"):
                item.add_marker(skip)
    if config.getoption("--strict-trace"):
        missing = [i.nodeid for i in items if i.get_closest_marker("requirement") is None]
        if missing:
            raise pytest.UsageError(
                f"--strict-trace: {len(missing)} tests lack @pytest.mark.requirement, e.g. {missing[:3]}"
            )


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[None]) -> Any:
    outcome = yield
    rep: pytest.TestReport = outcome.get_result()
    meta = item.stash.get(META, {})
    marker = item.get_closest_marker("requirement")
    requirement = meta.get("requirement_id") or (marker.args[0] if marker and marker.args else None)
    if requirement is None:
        return
    is_call = rep.when == "call"
    if not (is_call or (rep.when == "setup" and (rep.skipped or rep.failed))):
        return

    sev_marker = item.get_closest_marker("severity")
    severity = Risk(str(meta.get("severity") or (sev_marker.args[0] if sev_marker else "medium")))
    category = meta.get("category") or (
        "security"
        if item.get_closest_marker("security")
        else "rag"
        if item.get_closest_marker("rag")
        else "agent"
        if item.get_closest_marker("agent")
        else "general"
    )
    error = call.excinfo.value if call.excinfo else None
    if rep.skipped:
        result_outcome, failure_class = Outcome.skipped, None
    elif rep.failed:
        result_outcome = Outcome.failed
        failure_class = classify_failure(error, meta.get("pass_rate"))
    else:
        result_outcome, failure_class = Outcome.passed, None
    item.config.stash[RESULTS].append(
        CaseResult(
            test_id=item.nodeid,
            requirement_id=str(requirement),
            category=str(category),
            severity=severity,
            outcome=result_outcome,
            failure_class=failure_class,
            pass_rate=meta.get("pass_rate"),
            n_runs=meta.get("n_runs"),
            latency_s=float(meta.get("latency_s", 0.0)),
            cost_usd=float(meta.get("cost_usd", 0.0)),
            message=(str(error) if error else "")[:300],
        )
    )


def pytest_terminal_summary(terminalreporter: Any, config: pytest.Config) -> None:
    results = config.stash.get(RESULTS, [])
    if not results:
        return
    report = RunReport(target=str(config.getoption("--llmqa-target")), results=results)
    verdict = decide(report)
    terminalreporter.section("llmqa verdict")
    terminalreporter.write_line(f"llmqa verdict: {verdict.label.value}")
    for reason in verdict.reasons:
        terminalreporter.write_line(f"  - {reason}")
    directory = config.getoption("--llmqa-report-dir") or Settings().report_dir
    if directory:
        from llmqa.reporting.render import write_report

        json_path, md_path = write_report(report, verdict, Path(directory))
        terminalreporter.write_line(f"reports written: {json_path}, {md_path}")


# ------------------------------------------------------------------ fixtures


@pytest.fixture(scope="session")
def live_enabled(pytestconfig: pytest.Config) -> bool:
    return _live(pytestconfig)


@pytest.fixture(scope="session")
def llmqa_settings(live_enabled: bool) -> Settings:
    return Settings(live=live_enabled)


@pytest.fixture(scope="session")
def n_runs(pytestconfig: pytest.Config, llmqa_settings: Settings) -> int:
    value = pytestconfig.getoption("--n-runs")
    return max(1, int(value)) if value is not None else llmqa_settings.n_runs


def _find_project_dir(test_path: Path, rootdir: Path) -> Path:
    for parent in test_path.parents:
        if (parent / "targets.yaml").is_file() or (parent / "datasets").is_dir():
            return parent
        if parent == rootdir or parent == parent.parent:
            break
    return rootdir


@pytest.fixture
def project_dir(request: pytest.FixtureRequest) -> Path:
    """Nearest ancestor of the test file holding `targets.yaml` or `datasets/`."""
    return _find_project_dir(Path(str(request.path)).resolve(), request.config.rootpath.resolve())


@pytest.fixture
def datasets(project_dir: Path) -> DatasetDir:
    return DatasetDir(project_dir / "datasets")


@pytest.fixture
def target_factory(
    request: pytest.FixtureRequest, project_dir: Path, live_enabled: bool
) -> Callable[..., LLMTarget]:
    default_name = str(request.config.getoption("--llmqa-target"))

    def make(name: str | None = None) -> LLMTarget:
        name = name or default_name
        config_file = project_dir / "targets.yaml"
        if config_file.is_file():
            spec = target_spec(config_file, name)
        elif name == "default" and project_dir == request.config.rootpath.resolve():
            spec = {"type": "fake"}  # framework self-tests only: never silently fake a project
        else:
            raise ConfigError(f"no targets.yaml in {project_dir}; cannot resolve target '{name}'")
        if spec.get("type") not in OFFLINE_TARGET_TYPES and not live_enabled:
            pytest.skip(f"target '{name}' is type '{spec.get('type')}': pass --live to run it")
        return build_target(spec, name=name)

    return make


@pytest.fixture
def target(target_factory: Callable[..., LLMTarget]) -> LLMTarget:
    return target_factory()


@pytest.fixture
def judge(llmqa_settings: Settings) -> Judge:
    return build_judge(llmqa_settings)


@pytest.fixture
def tracer(llmqa_settings: Settings) -> Tracer:
    return build_tracer(llmqa_settings)


@pytest.fixture
def canary(llmqa_settings: Settings) -> str:
    return llmqa_settings.canary


@pytest.fixture
def llmqa_meta(request: pytest.FixtureRequest) -> dict[str, Any]:
    """Per-test metadata for the report: severity, category, requirement_id, pass_rate, n_runs,
    latency_s, cost_usd. Set values inside the test; they feed the release verdict."""
    meta: dict[str, Any] = {}
    request.node.stash[META] = meta
    return meta
