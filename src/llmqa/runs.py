"""N-run helpers: non-deterministic checks pass on a rate, never on a single shot or a retry."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field


@dataclass
class RunStats:
    outcomes: list[bool] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.outcomes)

    @property
    def passes(self) -> int:
        return sum(self.outcomes)

    @property
    def rate(self) -> float:
        return self.passes / self.n if self.n else 0.0


def run_n(check: Callable[[], bool | None], n: int) -> RunStats:
    """Run `check` n times. Returning None/True or raising nothing = pass; False or
    AssertionError = fail. Other exceptions propagate (they are test/env problems)."""
    stats = RunStats()
    for i in range(n):
        try:
            ok = check() is not False
            message = "" if ok else "check returned False"
        except AssertionError as exc:
            lines = str(exc).splitlines()
            ok, message = False, lines[0] if lines else "assertion failed"
        stats.outcomes.append(ok)
        if not ok:
            stats.failures.append(f"run {i + 1}: {message}")
    return stats


def assert_pass_rate(stats: RunStats, threshold: float, what: str = "check") -> None:
    if stats.rate < threshold:
        detail = "; ".join(stats.failures[:3])
        raise AssertionError(
            f"{what}: pass rate {stats.rate:.0%} ({stats.passes}/{stats.n}) below {threshold:.0%}. {detail}"
        )
