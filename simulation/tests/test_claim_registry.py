from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from overthinking_sim.claims import (
    ClaimAuditError,
    audit_claim_parity,
    audit_claims,
    load_claim_registry,
    parse_formal_claims,
    parse_formal_claims_text,
)

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "Supporting materials" / "text.txt"
CLAIMS = ROOT / "simulation" / "configs" / "claims.yaml"

EXPECTED = (
    ("lemma", "lem:dominance"),
    ("lemma", "lem:threshold"),
    ("proposition", "prop:late"),
    ("proposition", "prop:leaknaive"),
    ("lemma", "lem:leakage-rule"),
    ("lemma", "lem:rplus"),
    ("proposition", "prop:iid"),
    ("theorem", "thm:reversal"),
    ("corollary", "cor:alpha0"),
    ("corollary", "cor:alphacrit"),
)


def test_source_parser_discovers_exact_formal_inventory() -> None:
    parsed = parse_formal_claims(SOURCE)
    assert tuple((claim.formal_type, claim.label) for claim in parsed) == EXPECTED


def test_source_parser_accepts_label_after_line_break() -> None:
    source = "\\begin{lemma}[Split label]\n\\label{lem:split}\nBody.\n\\end{lemma}"
    parsed = parse_formal_claims_text(source)
    assert [(claim.formal_type, claim.label) for claim in parsed] == [("lemma", "lem:split")]


def test_registry_matches_source_bidirectionally() -> None:
    assert len(audit_claims(SOURCE, CLAIMS)) == 10


def test_claim_metadata_is_complete_and_test_names_are_auditable() -> None:
    registry = load_claim_registry(CLAIMS)
    assert len(registry.claims) == 10
    for claim in registry.claims:
        normalized = claim.label.replace(":", "_").replace("-", "_")
        assert normalized in Path(claim.planned_test_module).stem
        assert all(normalized in identifier for identifier in claim.planned_test_identifiers)
        assert claim.assumptions
        assert claim.conditioning_restrictions
        assert claim.evidence_types
        assert claim.source_anchors
        assert claim.final_validation_status is None


@pytest.mark.parametrize(
    ("label", "terms"),
    (
        ("lem:threshold", ("regularity", "absorbing")),
        ("prop:late", ("pathwise belief-ordering premise", "not an unconditional")),
        ("prop:leaknaive", ("all-null histories", "arbitrary histories")),
        ("thm:reversal", ("continuous", "threshold")),
        ("cor:alpha0", ("late-stopping premise",)),
        ("cor:alphacrit", ("low-volatility limit", "v = 0")),
    ),
)
def test_conditional_claims_retain_required_premises(label: str, terms: tuple[str, ...]) -> None:
    claim = load_claim_registry(CLAIMS).by_label()[label]
    metadata = " ".join((*claim.assumptions, *claim.conditioning_restrictions)).lower()
    assert all(term in metadata for term in terms)


def test_missing_source_claim_reports_both_directions() -> None:
    source = SOURCE.read_text(encoding="utf-8").replace(
        r"\label{lem:dominance}", r"\label{lem:not-registered}", 1
    )
    parsed = parse_formal_claims_text(source)
    with pytest.raises(ClaimAuditError) as caught:
        audit_claim_parity(parsed, load_claim_registry(CLAIMS))
    message = str(caught.value)
    assert "source claims missing from registry" in message
    assert "registry claims absent from source" in message


def test_extra_source_claim_is_rejected() -> None:
    source = SOURCE.read_text(encoding="utf-8") + (
        "\n\\begin{lemma}[Extra]\\label{lem:extra}extra\\end{lemma}\n"
    )
    with pytest.raises(ClaimAuditError, match="source claims missing from registry"):
        audit_claim_parity(parse_formal_claims_text(source), load_claim_registry(CLAIMS))


def test_duplicate_source_label_is_rejected() -> None:
    source = SOURCE.read_text(encoding="utf-8") + (
        "\n\\begin{lemma}[Duplicate]\\label{lem:dominance}duplicate\\end{lemma}\n"
    )
    with pytest.raises(ClaimAuditError, match="duplicate source claim labels"):
        parse_formal_claims_text(source)


def _registry_data() -> dict:
    result = yaml.safe_load(CLAIMS.read_text(encoding="utf-8"))
    assert isinstance(result, dict)
    return result


def _write_registry(tmp_path: Path, data: dict) -> Path:
    path = tmp_path / "claims.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def test_registry_type_mismatch_is_rejected(tmp_path: Path) -> None:
    data = _registry_data()
    data["claims"][0]["formal_type"] = "proposition"
    registry = load_claim_registry(_write_registry(tmp_path, data))
    with pytest.raises(ClaimAuditError, match="formal type mismatches"):
        audit_claim_parity(parse_formal_claims(SOURCE), registry)


def test_duplicate_registry_label_is_rejected(tmp_path: Path) -> None:
    data = _registry_data()
    data["claims"][1]["label"] = data["claims"][0]["label"]
    with pytest.raises(ClaimAuditError, match="duplicate registry claim labels"):
        load_claim_registry(_write_registry(tmp_path, data))


def test_empty_planned_test_mapping_is_rejected(tmp_path: Path) -> None:
    data = _registry_data()
    data["claims"][0]["planned_test_identifiers"] = []
    with pytest.raises(ClaimAuditError, match="planned_test_identifiers"):
        load_claim_registry(_write_registry(tmp_path, data))


@pytest.mark.parametrize(
    "status",
    ["supported", "supported on the tested domain", "partially supported"],
)
def test_invalid_or_premature_final_status_is_rejected(tmp_path: Path, status: str) -> None:
    data = _registry_data()
    data["claims"][0]["final_validation_status"] = status
    with pytest.raises(ClaimAuditError, match="status"):
        load_claim_registry(_write_registry(tmp_path, data))


def test_later_phase_loader_accepts_only_a_permitted_final_status(tmp_path: Path) -> None:
    data = _registry_data()
    data["claims"][0]["final_validation_status"] = "partially supported"
    registry = load_claim_registry(_write_registry(tmp_path, data), phase_zero=False)
    assert registry.claims[0].final_validation_status == "partially supported"


def test_removed_conditioning_premise_is_rejected(tmp_path: Path) -> None:
    data = _registry_data()
    late = next(item for item in data["claims"] if item["label"] == "prop:late")
    late["conditioning_restrictions"] = ["A generic condition remains."]
    with pytest.raises(ClaimAuditError, match="required conditioning metadata"):
        load_claim_registry(_write_registry(tmp_path, data))
