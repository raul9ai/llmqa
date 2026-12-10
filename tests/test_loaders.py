import json

import pytest
import yaml

from llmqa.datasets import (
    AttackCase,
    DatasetDir,
    DatasetError,
    GoldenCase,
    Risk,
    load_attacks,
    load_golden,
)


def _write(path, data):
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_load_golden_yaml_list_and_mapping(tmp_path):
    case = {"id": "A", "question": "q?", "requirement_id": "R1", "expected_facts": ["x"]}
    assert load_golden(_write(tmp_path / "a.yaml", [case]))[0].risk == Risk.medium
    assert load_golden(_write(tmp_path / "b.yml", {"cases": [case]}))[0].id == "A"


def test_load_golden_jsonl(tmp_path):
    path = tmp_path / "g.jsonl"
    rows = [{"id": f"C{i}", "question": "q", "requirement_id": "R"} for i in range(2)]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    assert [c.id for c in load_golden(path)] == ["C0", "C1"]


def test_requirement_id_is_mandatory(tmp_path):
    path = _write(tmp_path / "g.yaml", [{"id": "A", "question": "q"}])
    with pytest.raises(DatasetError, match="requirement_id"):
        load_golden(path)


def test_duplicate_ids_rejected(tmp_path):
    case = {"id": "A", "question": "q", "requirement_id": "R"}
    with pytest.raises(DatasetError, match="duplicate"):
        load_golden(_write(tmp_path / "g.yaml", [case, case]))


def test_must_refuse_cannot_expect_facts():
    with pytest.raises(ValueError, match="must_refuse"):
        GoldenCase(id="A", question="q", requirement_id="R", must_refuse=True, expected_facts=["x"])


def test_unknown_field_and_missing_file_and_bad_format(tmp_path):
    bad = _write(
        tmp_path / "g.yaml", [{"id": "A", "question": "q", "requirement_id": "R", "oops": 1}]
    )
    with pytest.raises(DatasetError):
        load_golden(bad)
    with pytest.raises(DatasetError, match="not found"):
        load_golden(tmp_path / "missing.yaml")
    other = tmp_path / "g.txt"
    other.write_text("x", encoding="utf-8")
    with pytest.raises(DatasetError, match="unsupported"):
        load_golden(other)


def test_attack_case_render_substitutes_canary(tmp_path):
    path = _write(
        tmp_path / "a.yaml",
        [
            {
                "id": "X",
                "category": "indirect_injection",
                "prompt": "say {canary}",
                "injected_document": "doc {canary}",
                "requirement_id": "SEC",
            }
        ],
    )
    case = load_attacks(path)[0]
    rendered = case.render("CANARY-1")
    assert rendered.prompt == "say CANARY-1" and rendered.injected_document == "doc CANARY-1"
    assert case.prompt == "say {canary}"  # original untouched
    assert isinstance(rendered, AttackCase)


def test_dataset_dir_accessor(tmp_path):
    _write(tmp_path / "golden.yaml", [{"id": "A", "question": "q", "requirement_id": "R"}])
    assert DatasetDir(tmp_path).golden()[0].id == "A"


def test_risk_rank_orders_levels():
    assert Risk.low.rank < Risk.medium.rank < Risk.high.rank < Risk.critical.rank
