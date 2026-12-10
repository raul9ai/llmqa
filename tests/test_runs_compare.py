import pytest

from llmqa.compare import assert_no_regression, compare_pass_rates
from llmqa.runs import assert_pass_rate, run_n


def test_run_n_counts_failures_and_keeps_messages():
    state = {"i": 0}

    def check():
        state["i"] += 1
        assert state["i"] != 2, "second run is wrong"

    stats = run_n(check, 4)
    assert (stats.passes, stats.n, stats.rate) == (3, 4, 0.75)
    assert stats.failures == ["run 2: second run is wrong"]


def test_run_n_false_is_failure_and_other_errors_propagate():
    assert run_n(lambda: False, 2).rate == 0.0
    with pytest.raises(KeyError):
        run_n(lambda: {}["x"], 2)


def test_assert_pass_rate_threshold():
    assert_pass_rate(run_n(lambda: None, 3), 1.0)
    flaky = iter([True, False, True])
    with pytest.raises(AssertionError, match="67%"):
        assert_pass_rate(run_n(lambda: next(flaky), 3), 0.9, "case")


def test_compare_detects_drop_beyond_gate():
    result = compare_pass_rates([True] * 18 + [False] * 2, [True] * 10 + [False] * 10)
    assert result.regression and result.significant and result.delta == pytest.approx(-0.4)
    with pytest.raises(AssertionError, match="regression"):
        assert_no_regression(result)


def test_compare_tolerates_noise_and_improvements():
    same = compare_pass_rates([True] * 19 + [False], [True] * 19 + [False])
    assert not same.regression and same.delta == 0
    better = compare_pass_rates([True] * 10 + [False] * 10, [True] * 18 + [False] * 2)
    assert not better.regression and better.p_value > 0.5
    assert_no_regression(better)


def test_compare_small_drop_within_gate_is_not_a_regression():
    result = compare_pass_rates([True] * 100, [True] * 97 + [False] * 3, max_drop=0.05)
    assert not result.regression


def test_compare_requires_data():
    with pytest.raises(ValueError):
        compare_pass_rates([], [True])
