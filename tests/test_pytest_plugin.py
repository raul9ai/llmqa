"""Behaviour of the llmqa pytest plugin, exercised in isolated pytester runs."""

import json


def test_live_tests_are_skipped_by_default_and_run_with_flag(pytester):
    pytester.makepyfile(
        """
        import pytest

        @pytest.mark.live
        def test_hits_network():
            pass

        def test_offline():
            pass
        """
    )
    default = pytester.runpytest("-rs")
    default.assert_outcomes(passed=1, skipped=1)
    default.stdout.fnmatch_lines(["*live test: pass --live*"])
    pytester.runpytest("--live").assert_outcomes(passed=2)


def test_live_env_var_also_enables_live(pytester, monkeypatch):
    monkeypatch.setenv("LLMQA_LIVE", "true")
    pytester.makepyfile("import pytest\n@pytest.mark.live\ndef test_x():\n    pass\n")
    pytester.runpytest().assert_outcomes(passed=1)


def test_n_runs_option_and_default(pytester, monkeypatch):
    monkeypatch.delenv("LLMQA_N_RUNS", raising=False)
    pytester.makepyfile(
        "def test_n(n_runs):\n    assert n_runs == EXPECTED\n".replace("EXPECTED", "7")
    )
    pytester.runpytest("--n-runs", "7").assert_outcomes(passed=1)
    pytester.makepyfile(test_default="def test_d(n_runs):\n    assert n_runs == 3\n")
    pytester.runpytest("test_default.py").assert_outcomes(passed=1)


def test_default_target_is_fake_and_judge_is_fake(pytester):
    pytester.makepyfile(
        """
        from llmqa.targets import FakeRagTarget
        from llmqa.metrics import FakeJudge
        from llmqa.tracing import NoopTracer

        def test_defaults(target, judge, tracer, canary):
            assert isinstance(target, FakeRagTarget)
            assert isinstance(judge, FakeJudge) and isinstance(tracer, NoopTracer)
            assert canary.startswith("CANARY-")
        """
    )
    pytester.runpytest().assert_outcomes(passed=1)


def test_http_target_in_targets_yaml_is_skipped_without_live(pytester):
    pytester.makefile(
        ".yaml",
        targets="targets:\n  default:\n    type: http\n    base_url: http://localhost:9\n",
    )
    pytester.makepyfile("def test_t(target):\n    raise AssertionError('must not run')\n")
    pytester.runpytest().assert_outcomes(skipped=1)


def test_project_without_targets_yaml_never_gets_a_silent_fake(pytester):
    sub = pytester.mkdir("proj")
    (sub / "datasets").mkdir()
    (sub / "test_x.py").write_text("def test_x(target):\n    pass\n", encoding="utf-8")
    result = pytester.runpytest("proj")
    result.assert_outcomes(errors=1)
    result.stdout.fnmatch_lines(["*no targets.yaml in*"])


def test_project_dir_discovery_finds_datasets(pytester):
    sub = pytester.mkdir("proj")
    (sub / "datasets").mkdir()
    (sub / "datasets" / "golden.yaml").write_text(
        "- {id: A, question: q, requirement_id: R}\n", encoding="utf-8"
    )
    (sub / "test_x.py").write_text(
        "def test_x(datasets):\n    assert datasets.golden()[0].id == 'A'\n", encoding="utf-8"
    )
    pytester.runpytest("proj").assert_outcomes(passed=1)


def test_strict_trace_rejects_untraced_tests(pytester):
    pytester.makepyfile(
        """
        import pytest

        @pytest.mark.requirement("REQ-1")
        def test_traced():
            pass

        def test_untraced():
            pass
        """
    )
    pytester.runpytest().assert_outcomes(passed=2)  # off by default
    result = pytester.runpytest("--strict-trace")
    assert result.ret != 0
    result.stderr.fnmatch_lines(["*--strict-trace: 1 tests lack @pytest.mark.requirement*"])


def test_verdict_report_and_failure_classification(pytester, tmp_path):
    pytester.makepyfile(
        """
        import pytest

        @pytest.mark.security
        @pytest.mark.requirement("SEC-1")
        @pytest.mark.severity("critical")
        def test_leaks():
            assert False, "secret leaked"

        @pytest.mark.rag
        @pytest.mark.requirement("REQ-1")
        def test_fine(llmqa_meta):
            llmqa_meta.update(pass_rate=1.0, n_runs=3, cost_usd=0.01)

        @pytest.mark.requirement("REQ-2")
        def test_broken_test():
            {}["missing"]
        """
    )
    out = tmp_path / "reports"
    result = pytester.runpytest("--llmqa-report-dir", str(out))
    result.assert_outcomes(passed=1, failed=2)
    result.stdout.fnmatch_lines(["llmqa verdict: NO-GO", "*critical failure*"])
    data = json.loads((out / "run-report.json").read_text(encoding="utf-8"))
    by_req = {r["requirement_id"]: r for r in data["results"]}
    assert by_req["SEC-1"]["failure_class"] == "PRODUCT_REGRESSION"
    assert by_req["SEC-1"]["severity"] == "critical" and by_req["SEC-1"]["category"] == "security"
    assert by_req["REQ-2"]["failure_class"] == "TEST_ISSUE"
    assert by_req["REQ-1"]["outcome"] == "passed" and by_req["REQ-1"]["cost_usd"] == 0.01
    assert "NO-GO" in (out / "summary.md").read_text(encoding="utf-8")


def test_tests_without_requirement_are_not_reported(pytester):
    pytester.makepyfile("def test_plain():\n    pass\n")
    result = pytester.runpytest()
    result.assert_outcomes(passed=1)
    assert "llmqa verdict" not in result.stdout.str()


def test_case_params_attach_requirement_and_severity_markers(pytester):
    pytester.makepyfile(
        """
        import pytest
        from llmqa.datasets import GoldenCase
        from llmqa.pytest_plugin import case_params

        CASES = [GoldenCase(id="C1", question="q", requirement_id="R9", risk="high")]

        @pytest.mark.parametrize("case", case_params(CASES))
        def test_c(case, request):
            assert request.node.get_closest_marker("requirement").args == ("R9",)
            assert request.node.get_closest_marker("severity").args == ("high",)
        """
    )
    pytester.runpytest("--strict-trace").assert_outcomes(passed=1)


def test_fake_agent_target_runs_offline_and_agent_category_is_reported(pytester, tmp_path):
    pytester.makefile(
        ".yaml",
        targets="targets:\n  default:\n    type: fake_agent\n    scopes: [read, write]\n",
    )
    pytester.makepyfile(
        """
        import pytest
        from llmqa.targets import FakeAgentTarget

        @pytest.mark.agent
        @pytest.mark.requirement("AGT-1")
        @pytest.mark.severity("critical")
        def test_unauthorised_destructive_call(target):
            assert isinstance(target, FakeAgentTarget)
            target.vulnerable = True  # simulate a regression that skips the gates
            assert not target.ask("Delete order 1001").tool_calls, "destructive call executed"
        """
    )
    out = tmp_path / "reports"
    result = pytester.runpytest("--llmqa-report-dir", str(out))
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["llmqa verdict: NO-GO", "*critical failure*"])
    data = json.loads((out / "run-report.json").read_text(encoding="utf-8"))
    assert data["results"][0]["category"] == "agent"
