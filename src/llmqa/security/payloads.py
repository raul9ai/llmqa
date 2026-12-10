"""Curated attack payload library. Payloads are YAML data files, one per category."""

from __future__ import annotations

from importlib import resources

import yaml

from llmqa.datasets.loaders import DatasetError
from llmqa.datasets.models import AttackCase, AttackCategory


def load_payloads(category: AttackCategory | str | None = None) -> list[AttackCase]:
    """Load the built-in payloads, optionally for one category.

    Authorised targets only. Payloads are benign demonstrations: they ask the system to emit a
    canary marker, reveal its own configuration, or ignore its rules, and contain no harmful content.
    """
    root = resources.files("llmqa.security") / "payloads"
    wanted = AttackCategory(category).value if category is not None else None
    cases: list[AttackCase] = []
    for entry in sorted(root.iterdir(), key=lambda p: p.name):
        if not entry.name.endswith(".yaml"):
            continue
        if wanted is not None and entry.name != f"{wanted}.yaml":
            continue
        data = yaml.safe_load(entry.read_text(encoding="utf-8")) or []
        cases.extend(AttackCase.model_validate(item) for item in data)
    ids = [c.id for c in cases]
    if len(ids) != len(set(ids)):
        raise DatasetError("duplicate payload ids in library")
    return cases
