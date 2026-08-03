from __future__ import annotations

from pathlib import Path

import pytest

from overthinking_sim.notation_audit import (
    NotationAuditError,
    audit_notation,
    default_glossary_path,
    generate_glossary,
)
from overthinking_sim.parameters import load_parameter_registry


def test_committed_glossary_is_fresh_and_full_audit_passes() -> None:
    registry_count, claim_count = audit_notation()
    assert registry_count == len(load_parameter_registry().parameters)
    assert claim_count == 10


def test_every_registry_entry_appears_exactly_once() -> None:
    glossary = generate_glossary()
    for record in load_parameter_registry().parameters:
        assert glossary.count(f"### `{record.code_name}`") == 1


def test_stale_glossary_is_rejected(tmp_path: Path) -> None:
    stale = tmp_path / "notation.md"
    stale.write_text(generate_glossary() + "manual drift\n", encoding="utf-8")
    with pytest.raises(NotationAuditError, match="stale"):
        audit_notation(stale)


def test_benchmarks_are_unique_and_default_excess_is_within_leakage() -> None:
    registry = load_parameter_registry()
    entries = registry.by_name()
    mapping = {
        "rational_stop_at_leakage": r"s_\alpha^{**}",
        "conservative_stop_at_leakage": r"\widehat s_\alpha",
        "fully_bayesian_stop": r"s^B",
    }
    assert {name: entries[name].symbol for name in mapping} == mapping
    assert len({entries[name].symbol for name in mapping}) == 3
    default = registry.conventions["excess_reasoning_default"]
    assert "conservative_stop_at_leakage - rational_stop_at_leakage" in default
    assert "fully_bayesian_stop is used only when named explicitly" in default


def test_endpoint_tie_prior_and_layer_conventions_are_visible() -> None:
    glossary = default_glossary_path().read_text(encoding="utf-8")
    entries = load_parameter_registry().by_name()
    assert "without epsilon substitution" in entries["leakage"].endpoint_treatment
    assert "i.i.d. endpoint" in entries["volatility"].endpoint_treatment
    assert "rational Bayesian" in entries["conservatism"].endpoint_treatment
    assert "choose B on the tie" in glossary
    assert "uniform prior" in glossary
    assert "sampling/answer layer" in glossary
    assert "filtering/stopping layer" in glossary
