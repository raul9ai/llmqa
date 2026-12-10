"""Compare two versions (prompt/model/embedding/retriever) on the same cases. See docs/08."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class ComparisonResult:
    baseline_rate: float
    candidate_rate: float
    delta: float  # candidate - baseline
    p_value: float  # one-sided: P(candidate rate this much lower | no difference)
    regression: bool  # practical gate: drop larger than max_drop
    significant: bool  # drop also statistically notable at alpha


def compare_pass_rates(
    baseline: Sequence[bool],
    candidate: Sequence[bool],
    max_drop: float = 0.05,
    alpha: float = 0.10,
) -> ComparisonResult:
    """Gate on the size of the drop; the p-value says whether it could be noise."""
    if not baseline or not candidate:
        raise ValueError("both outcome lists must be non-empty")
    n1, n2 = len(baseline), len(candidate)
    p1, p2 = sum(baseline) / n1, sum(candidate) / n2
    pooled = (sum(baseline) + sum(candidate)) / (n1 + n2)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    if se == 0:
        p_value = 0.0 if p2 < p1 else 1.0
    else:
        z = (p2 - p1) / se
        p_value = 0.5 * math.erfc(-z / math.sqrt(2))  # standard normal CDF at z
    delta = p2 - p1
    return ComparisonResult(
        baseline_rate=p1,
        candidate_rate=p2,
        delta=delta,
        p_value=p_value,
        regression=delta < -max_drop,
        significant=p_value < alpha and delta < 0,
    )


def assert_no_regression(result: ComparisonResult) -> None:
    if result.regression:
        raise AssertionError(
            f"regression: pass rate {result.baseline_rate:.0%} -> {result.candidate_rate:.0%} "
            f"(delta {result.delta:+.0%}, p={result.p_value:.3f}, significant={result.significant})"
        )
