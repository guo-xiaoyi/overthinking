"""Formal-claim registry loading and bidirectional theory-source auditing."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from overthinking_sim.parameters import SCHEMA_VERSION, ParameterValidationError

FORMAL_TYPES = frozenset({"lemma", "proposition", "theorem", "corollary"})
FINAL_STATUSES = frozenset(
    {
        "supported on the tested domain",
        "partially supported",
        "not supported",
        "not computationally testable as stated",
    }
)

_ENVIRONMENT_PATTERN = re.compile(
    r"\\begin\{(?P<type>lemma|proposition|theorem|corollary)\}"
    r"(?:\[(?P<title>.*?)\])?"
    r"(?P<body>.*?)"
    r"\\end\{(?P=type)\}",
    flags=re.DOTALL,
)
_LABEL_PATTERN = re.compile(r"\\label\{(?P<label>[^}]+)\}")
_FORMAL_LABEL_PATTERN = re.compile(r"^(?:lem|prop|thm|cor):")


class ClaimAuditError(ValueError):
    """A precise disagreement within or between source and claim registry."""


@dataclass(frozen=True, slots=True)
class SourceClaim:
    formal_type: str
    label: str
    title: str
    line: int


@dataclass(frozen=True, slots=True)
class ClaimRecord:
    formal_type: str
    label: str
    title: str
    assumptions: tuple[str, ...]
    conditioning_restrictions: tuple[str, ...]
    analytic_target: str
    parameter_cases: tuple[str, ...]
    planned_test_module: str
    planned_test_identifiers: tuple[str, ...]
    evidence_types: tuple[str, ...]
    source_anchors: tuple[str, ...]
    final_validation_status: str | None


@dataclass(frozen=True, slots=True)
class ClaimRegistry:
    schema_version: str
    claims: tuple[ClaimRecord, ...]

    def by_label(self) -> dict[str, ClaimRecord]:
        return {claim.label: claim for claim in self.claims}


def _project_dir() -> Path:
    return Path(__file__).resolve().parents[2]


def default_source_path() -> Path:
    return _project_dir().parent / "Supporting materials" / "text.txt"


def default_claims_path() -> Path:
    return _project_dir() / "configs" / "claims.yaml"


def _strings(raw: Mapping[str, Any], field: str, label: str) -> tuple[str, ...]:
    value = raw.get(field)
    if (
        not isinstance(value, list)
        or not value
        or not all(isinstance(x, str) and x.strip() for x in value)
    ):
        raise ClaimAuditError(f"claim {label!r} requires non-empty string list {field!r}")
    return tuple(x.strip() for x in value)


def _text(raw: Mapping[str, Any], field: str, label: str) -> str:
    value = raw.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ClaimAuditError(f"claim {label!r} requires non-empty string field {field!r}")
    return value.strip()


def parse_formal_claims_text(source: str) -> tuple[SourceClaim, ...]:
    """Parse formal environments and labels, including labels on following lines."""

    parsed: list[SourceClaim] = []
    for match in _ENVIRONMENT_PATTERN.finditer(source):
        labels = [
            label
            for label in _LABEL_PATTERN.findall(match.group("body"))
            if _FORMAL_LABEL_PATTERN.match(label)
        ]
        if len(labels) != 1:
            line = source.count("\n", 0, match.start()) + 1
            raise ClaimAuditError(
                f"formal {match.group('type')} at line {line} has {len(labels)} labels; "
                "expected exactly one"
            )
        parsed.append(
            SourceClaim(
                formal_type=match.group("type"),
                label=labels[0],
                title=(match.group("title") or "").replace(r"\.", ".").strip(),
                line=source.count("\n", 0, match.start()) + 1,
            )
        )
    duplicates = sorted(
        label for label, count in Counter(x.label for x in parsed).items() if count > 1
    )
    if duplicates:
        raise ClaimAuditError(f"duplicate source claim labels: {duplicates}")
    return tuple(parsed)


def parse_formal_claims(path: str | Path | None = None) -> tuple[SourceClaim, ...]:
    resolved = Path(path) if path is not None else default_source_path()
    try:
        source = resolved.read_text(encoding="utf-8")
    except OSError as exc:
        raise ClaimAuditError(f"cannot read theory source {resolved}: {exc}") from exc
    return parse_formal_claims_text(source)


def load_claim_registry(
    path: str | Path | None = None, *, phase_zero: bool = True
) -> ClaimRegistry:
    """Load claim metadata, rejecting incomplete entries and premature/invalid statuses."""

    resolved = Path(path) if path is not None else default_claims_path()
    try:
        data = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ClaimAuditError(f"cannot load claim registry {resolved}: {exc}") from exc
    if not isinstance(data, Mapping):
        raise ClaimAuditError("claim registry must be a YAML mapping")
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ClaimAuditError(
            f"claim schema_version is {data.get('schema_version')!r}; expected {SCHEMA_VERSION!r}"
        )
    raw_claims = data.get("claims")
    if not isinstance(raw_claims, list):
        raise ClaimAuditError("claim registry field 'claims' must be a list")

    claims: list[ClaimRecord] = []
    for index, raw in enumerate(raw_claims):
        if not isinstance(raw, Mapping):
            raise ClaimAuditError(f"claim entry {index} must be a mapping")
        label = _text(raw, "label", f"entry {index}")
        formal_type = _text(raw, "formal_type", label)
        if formal_type not in FORMAL_TYPES:
            raise ClaimAuditError(f"claim {label!r} has invalid formal_type {formal_type!r}")
        status = raw.get("final_validation_status")
        if status is not None and status not in FINAL_STATUSES:
            raise ClaimAuditError(f"claim {label!r} has invalid final status {status!r}")
        # Later phases may populate one of the permitted statuses. The Phase 0 gate requires null.
        if phase_zero and status is not None:
            raise ClaimAuditError(
                f"claim {label!r} has premature Phase 0 final status {status!r}; expected null"
            )
        claims.append(
            ClaimRecord(
                formal_type=formal_type,
                label=label,
                title=_text(raw, "title", label),
                assumptions=_strings(raw, "assumptions", label),
                conditioning_restrictions=_strings(raw, "conditioning_restrictions", label),
                analytic_target=_text(raw, "analytic_target", label),
                parameter_cases=_strings(raw, "parameter_cases", label),
                planned_test_module=_text(raw, "planned_test_module", label),
                planned_test_identifiers=_strings(raw, "planned_test_identifiers", label),
                evidence_types=_strings(raw, "evidence_types", label),
                source_anchors=_strings(raw, "source_anchors", label),
                final_validation_status=status,
            )
        )
    duplicates = sorted(
        label for label, count in Counter(x.label for x in claims).items() if count > 1
    )
    if duplicates:
        raise ClaimAuditError(f"duplicate registry claim labels: {duplicates}")
    _validate_conditioning_metadata(claims)
    return ClaimRegistry(SCHEMA_VERSION, tuple(claims))


def _validate_conditioning_metadata(claims: list[ClaimRecord]) -> None:
    """Protect the source's important qualifications from generic placeholder text."""

    required_terms = {
        "lem:threshold": ("regularity", "absorbing"),
        "prop:late": ("pathwise belief-ordering premise", "not an unconditional"),
        "prop:leaknaive": ("all-null histories", "arbitrary histories"),
        "thm:reversal": ("continuous", "threshold"),
        "cor:alpha0": ("late-stopping premise",),
        "cor:alphacrit": ("low-volatility limit", "v = 0"),
    }
    by_label = {claim.label: claim for claim in claims}
    for label, terms in required_terms.items():
        if label not in by_label:
            continue
        claim = by_label[label]
        metadata = " ".join((*claim.assumptions, *claim.conditioning_restrictions)).lower()
        missing = [term for term in terms if term.lower() not in metadata]
        if missing:
            raise ClaimAuditError(
                f"claim {label!r} is missing required conditioning metadata terms: {missing}"
            )


def audit_claim_parity(
    source_claims: tuple[SourceClaim, ...], registry: ClaimRegistry
) -> tuple[SourceClaim, ...]:
    """Compare source and registry in both directions and report type mismatches distinctly."""

    source_by_label = {claim.label: claim for claim in source_claims}
    registry_by_label = registry.by_label()
    missing = sorted(set(source_by_label) - set(registry_by_label))
    unexpected = sorted(set(registry_by_label) - set(source_by_label))
    mismatches = sorted(
        (
            label,
            source_by_label[label].formal_type,
            registry_by_label[label].formal_type,
        )
        for label in set(source_by_label) & set(registry_by_label)
        if source_by_label[label].formal_type != registry_by_label[label].formal_type
    )
    errors: list[str] = []
    if missing:
        errors.append(f"source claims missing from registry: {missing}")
    if unexpected:
        errors.append(f"registry claims absent from source: {unexpected}")
    if mismatches:
        errors.append(f"formal type mismatches (label, source, registry): {mismatches}")
    if errors:
        raise ClaimAuditError("; ".join(errors))
    return source_claims


def audit_claims(
    source_path: str | Path | None = None, claims_path: str | Path | None = None
) -> tuple[SourceClaim, ...]:
    """Run the strict formal-claim audit against the two canonical files."""

    source = parse_formal_claims(source_path)
    registry = load_claim_registry(claims_path)
    result = audit_claim_parity(source, registry)
    if len(result) != 10:
        raise ClaimAuditError(f"formal source contains {len(result)} claims; expected exactly 10")
    return result


def validate_error_is_contractual(error: Exception) -> bool:
    """Small helper for callers that classify all canonical contract failures."""

    return isinstance(error, (ClaimAuditError, ParameterValidationError))
