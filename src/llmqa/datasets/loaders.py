"""YAML / JSONL loaders. Files may hold a list of cases or a mapping with a `cases` key."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

import yaml
from pydantic import BaseModel, ValidationError

from llmqa.datasets.models import AttackCase, GoldenCase

T = TypeVar("T", bound=BaseModel)


class DatasetError(ValueError):
    """Invalid or unreadable dataset file (classified as a DATA failure)."""


def _read_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise DatasetError(f"dataset file not found: {path}")
    text = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()
    try:
        if suffix == ".jsonl":
            data: Any = [json.loads(line) for line in text.splitlines() if line.strip()]
        elif suffix in {".yaml", ".yml"}:
            data = yaml.safe_load(text)
        else:
            raise DatasetError(f"unsupported dataset format '{suffix}' (use .yaml, .yml, .jsonl)")
    except (json.JSONDecodeError, yaml.YAMLError) as exc:
        raise DatasetError(f"{path}: cannot parse: {exc}") from exc
    if isinstance(data, dict):
        data = data.get("cases")
    if not isinstance(data, list):
        raise DatasetError(f"{path}: expected a list of cases or a mapping with 'cases'")
    if not all(isinstance(item, dict) for item in data):
        raise DatasetError(f"{path}: every case must be a mapping")
    return data


def _load(path: str | Path, model: type[T]) -> list[T]:
    p = Path(path)
    cases: list[T] = []
    for index, record in enumerate(_read_records(p)):
        try:
            cases.append(model.model_validate(record))
        except ValidationError as exc:
            label = record.get("id", f"#{index}")
            raise DatasetError(f"{p}: invalid case {label}: {exc}") from exc
    seen: set[str] = set()
    for case in cases:
        case_id = getattr(case, "id")  # noqa: B009 - both models define `id`
        if case_id in seen:
            raise DatasetError(f"{p}: duplicate case id '{case_id}'")
        seen.add(case_id)
    return cases


def load_cases(path: str | Path, model: type[T]) -> list[T]:
    """Load any case model (for example the agent cases in `llmqa.agents`) with the same checks."""
    return _load(path, model)


def load_golden(path: str | Path) -> list[GoldenCase]:
    return _load(path, GoldenCase)


def load_attacks(path: str | Path) -> list[AttackCase]:
    return _load(path, AttackCase)


class DatasetDir:
    """Convenience accessor bound to a project's `datasets/` directory."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def golden(self, name: str = "golden.yaml") -> list[GoldenCase]:
        return load_golden(self.root / name)

    def attacks(self, name: str = "attacks.yaml") -> list[AttackCase]:
        return load_attacks(self.root / name)

    def load(self, name: str, loader: Callable[[Path], list[T]]) -> list[T]:
        return loader(self.root / name)
