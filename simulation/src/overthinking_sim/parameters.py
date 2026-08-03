"""Typed parameter registry and configuration validation.

All public loaders use the same validation path. Values are rejected rather than clipped or
silently normalized, and the low-volatility endpoint is represented by a separate type.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import isclose, isfinite
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

import yaml

SCHEMA_VERSION = "1.0.0"
DERIVED_VALUE_REL_TOLERANCE = 1e-12
DERIVED_VALUE_ABS_TOLERANCE = 1e-15

_MODEL_FIELDS = (
    "volatility",
    "stationary_high_probability",
    "productive_probability_high",
    "productive_probability_low",
    "signal_mean",
    "signal_std",
    "deliberation_cost",
    "leakage",
    "conservatism",
)
_RUNTIME_FIELDS = ("horizon", "replications", "seed")
_DERIVED_FIELDS = (
    "low_to_high_probability",
    "high_to_low_probability",
    "persistence",
)


class ParameterValidationError(ValueError):
    """An actionable parameter-contract failure."""

    def __init__(self, category: str, field: str, value: Any, expected: str) -> None:
        self.category = category
        self.field = field
        self.value = value
        self.expected = expected
        super().__init__(f"{category}: field '{field}' received {value!r}; expected {expected}")


class LimitOnlyConfigurationError(ParameterValidationError):
    """A limit-only fixture was requested through the executable API."""


@dataclass(frozen=True, slots=True)
class ParameterRecord:
    """One immutable entry in the machine-readable notation registry."""

    code_name: str
    symbol: str
    meaning: str
    role: Literal["input", "derived", "runtime", "state"]
    scalar_type: str
    theoretical_domain: str
    simulation_domain: str
    unit_or_scale: str
    endpoint_treatment: str
    derivation: str | None
    coupled_constraints: tuple[str, ...]
    source_anchors: tuple[str, ...]
    layer: str


@dataclass(frozen=True, slots=True)
class ParameterRegistry:
    """Versioned registry plus global conventions used by the glossary and loaders."""

    schema_version: str
    conventions: Mapping[str, Any]
    parameters: tuple[ParameterRecord, ...]

    def by_name(self) -> Mapping[str, ParameterRecord]:
        return MappingProxyType({record.code_name: record for record in self.parameters})


@dataclass(frozen=True, slots=True)
class ModelParameters:
    """Validated model inputs and their canonical transition derivations."""

    volatility: float
    stationary_high_probability: float
    productive_probability_high: float
    productive_probability_low: float
    signal_mean: float
    signal_std: float
    deliberation_cost: float
    leakage: float
    conservatism: float
    low_to_high_probability: float
    high_to_low_probability: float
    persistence: float


@dataclass(frozen=True, slots=True)
class RuntimeParameters:
    """Validated deterministic runtime controls reserved for later phases."""

    horizon: int
    replications: int
    seed: int


@dataclass(frozen=True, slots=True)
class ExecutableConfiguration:
    """An ordinary configuration for which a transition process may be constructed later."""

    schema_version: str
    name: str
    purpose: str
    expected_validation_class: Literal["executable"]
    model: ModelParameters
    runtime: RuntimeParameters
    initial_high_probability: float
    initial_state_convention: str


@dataclass(frozen=True, slots=True)
class LimitCaseConfiguration:
    """Analytic metadata for the named limit v down to zero, not an executable process."""

    schema_version: str
    name: str
    purpose: str
    expected_validation_class: Literal["analytic_limit"]
    model: ModelParameters
    runtime: RuntimeParameters
    initial_high_probability: float
    initial_state_convention: str
    direction: str
    semantics: str
    preserves_stationary_high_probability: bool
    phase_one_transition_process: bool


Configuration = ExecutableConfiguration | LimitCaseConfiguration


def _project_dir() -> Path:
    return Path(__file__).resolve().parents[2]


def _read_yaml(path: str | Path) -> Mapping[str, Any]:
    resolved = Path(path)
    try:
        value = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ParameterValidationError("yaml", str(resolved), None, "readable valid YAML") from exc
    if not isinstance(value, Mapping):
        raise ParameterValidationError("type", str(resolved), value, "a YAML mapping")
    return value


def _require_mapping(data: Mapping[str, Any], field: str) -> Mapping[str, Any]:
    value = data.get(field)
    if not isinstance(value, Mapping):
        raise ParameterValidationError("type", field, value, "a mapping")
    return value


def _require_text(data: Mapping[str, Any], field: str) -> str:
    value = data.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ParameterValidationError("metadata", field, value, "a non-empty string")
    return value.strip()


def _number(data: Mapping[str, Any], field: str, *, error_field: str | None = None) -> float:
    value = data.get(field)
    diagnostic_field = error_field or field
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ParameterValidationError(
            "type", diagnostic_field, value, "a finite real number (not boolean)"
        )
    result = float(value)
    if not isfinite(result):
        raise ParameterValidationError(
            "finiteness", diagnostic_field, value, "a finite real number"
        )
    return result


def _integer(data: Mapping[str, Any], field: str, *, positive: bool) -> int:
    value = data.get(field)
    if isinstance(value, float) and not isfinite(value):
        raise ParameterValidationError("finiteness", field, value, "a finite integer")
    if isinstance(value, bool) or not isinstance(value, int):
        qualifier = "positive" if positive else "non-negative"
        raise ParameterValidationError("type", field, value, f"a {qualifier} integer (not boolean)")
    if (positive and value <= 0) or (not positive and value < 0):
        qualifier = "> 0" if positive else ">= 0"
        raise ParameterValidationError("domain", field, value, f"an integer {qualifier}")
    return value


def _check_interval(
    field: str,
    value: float,
    lower: float,
    upper: float,
    *,
    lower_closed: bool,
    upper_closed: bool,
) -> None:
    lower_ok = value >= lower if lower_closed else value > lower
    upper_ok = value <= upper if upper_closed else value < upper
    if not (lower_ok and upper_ok):
        left = "[" if lower_closed else "("
        right = "]" if upper_closed else ")"
        raise ParameterValidationError(
            "domain", field, value, f"the interval {left}{lower}, {upper}{right}"
        )


def _validate_schema_version(data: Mapping[str, Any]) -> str:
    version = data.get("schema_version")
    if version != SCHEMA_VERSION:
        raise ParameterValidationError("schema", "schema_version", version, SCHEMA_VERSION)
    return version


def _derive_model(
    raw: Mapping[str, Any], derived: Mapping[str, Any] | None, *, allow_zero_volatility: bool
) -> ModelParameters:
    values = {field: _number(raw, field) for field in _MODEL_FIELDS}
    volatility = values["volatility"]
    if allow_zero_volatility:
        _check_interval("volatility", volatility, 0.0, 1.0, lower_closed=True, upper_closed=True)
    else:
        if volatility == 0.0:
            raise LimitOnlyConfigurationError(
                "limit_only",
                "volatility",
                volatility,
                "0 < volatility <= 1 for executable runs; use load_limit_case for v=0",
            )
        _check_interval("volatility", volatility, 0.0, 1.0, lower_closed=False, upper_closed=True)

    stationary = values["stationary_high_probability"]
    _check_interval(
        "stationary_high_probability", stationary, 0.0, 1.0, lower_closed=False, upper_closed=False
    )
    low = values["productive_probability_low"]
    high = values["productive_probability_high"]
    _check_interval(
        "productive_probability_low", low, 0.0, 1.0, lower_closed=False, upper_closed=False
    )
    _check_interval(
        "productive_probability_high", high, 0.0, 1.0, lower_closed=False, upper_closed=False
    )
    if low >= high:
        raise ParameterValidationError(
            "coupled",
            "productive_probability_low,productive_probability_high",
            (low, high),
            "0 < productive_probability_low < productive_probability_high < 1",
        )
    for field in ("signal_mean", "signal_std", "deliberation_cost"):
        if values[field] <= 0.0:
            raise ParameterValidationError("domain", field, values[field], "a value > 0")
    _check_interval("leakage", values["leakage"], 0.0, 1.0, lower_closed=True, upper_closed=True)
    _check_interval(
        "conservatism", values["conservatism"], 0.0, 1.0, lower_closed=False, upper_closed=True
    )

    expected_derived = {
        "low_to_high_probability": stationary * volatility,
        "high_to_low_probability": (1.0 - stationary) * volatility,
        "persistence": 1.0 - volatility,
    }
    if derived is not None:
        for field in _DERIVED_FIELDS:
            if field not in derived:
                continue
            supplied = _number(derived, field)
            if not isclose(
                supplied,
                expected_derived[field],
                rel_tol=DERIVED_VALUE_REL_TOLERANCE,
                abs_tol=DERIVED_VALUE_ABS_TOLERANCE,
            ):
                raise ParameterValidationError(
                    "derived",
                    field,
                    supplied,
                    f"{expected_derived[field]!r} from canonical inputs within rel_tol="
                    f"{DERIVED_VALUE_REL_TOLERANCE} and abs_tol={DERIVED_VALUE_ABS_TOLERANCE}",
                )

    return ModelParameters(**values, **expected_derived)


def _validate_common(
    data: Mapping[str, Any], *, allow_zero_volatility: bool
) -> tuple[str, Mapping[str, Any], ModelParameters, RuntimeParameters, float, str]:
    version = _validate_schema_version(data)
    fixture = _require_mapping(data, "fixture")
    model_raw = _require_mapping(data, "parameters")
    runtime_raw = _require_mapping(data, "runtime")
    initial_raw = _require_mapping(data, "initial_state")
    derived_raw = data.get("derived")
    if derived_raw is not None and not isinstance(derived_raw, Mapping):
        raise ParameterValidationError("type", "derived", derived_raw, "a mapping when supplied")

    model = _derive_model(model_raw, derived_raw, allow_zero_volatility=allow_zero_volatility)
    runtime = RuntimeParameters(
        horizon=_integer(runtime_raw, "horizon", positive=True),
        replications=_integer(runtime_raw, "replications", positive=True),
        seed=_integer(runtime_raw, "seed", positive=False),
    )
    convention = _require_text(initial_raw, "convention")
    if convention not in {"stationary", "explicit_override"}:
        raise ParameterValidationError(
            "metadata", "initial_state.convention", convention, "stationary or explicit_override"
        )
    initial_probability = _number(
        initial_raw, "high_probability", error_field="initial_state.high_probability"
    )
    _check_interval(
        "initial_state.high_probability",
        initial_probability,
        0.0,
        1.0,
        lower_closed=True,
        upper_closed=True,
    )
    if convention == "stationary" and not isclose(
        initial_probability,
        model.stationary_high_probability,
        rel_tol=DERIVED_VALUE_REL_TOLERANCE,
        abs_tol=DERIVED_VALUE_ABS_TOLERANCE,
    ):
        raise ParameterValidationError(
            "coupled",
            "initial_state.high_probability",
            initial_probability,
            "stationary_high_probability when convention is stationary",
        )
    return version, fixture, model, runtime, initial_probability, convention


def load_configuration_data(
    data: Mapping[str, Any], *, expected: Literal["executable", "analytic_limit"]
) -> Configuration:
    """Validate configuration data as one explicit semantic class."""

    fixture = _require_mapping(data, "fixture")
    validation_class = fixture.get("expected_validation_class")
    if validation_class != expected:
        if validation_class == "analytic_limit" and expected == "executable":
            volatility = data.get("parameters", {}).get("volatility")
            raise LimitOnlyConfigurationError(
                "limit_only",
                "volatility",
                volatility,
                "0 < volatility <= 1 for executable runs; use load_limit_case for v=0",
            )
        raise ParameterValidationError(
            "validation_class",
            "fixture.expected_validation_class",
            validation_class,
            expected,
        )
    common = _validate_common(data, allow_zero_volatility=expected == "analytic_limit")
    version, fixture, model, runtime, initial_probability, convention = common
    name = _require_text(fixture, "name")
    purpose = _require_text(fixture, "purpose")
    if expected == "executable":
        return ExecutableConfiguration(
            schema_version=version,
            name=name,
            purpose=purpose,
            expected_validation_class="executable",
            model=model,
            runtime=runtime,
            initial_high_probability=initial_probability,
            initial_state_convention=convention,
        )

    if model.volatility != 0.0:
        raise ParameterValidationError(
            "limit_only", "volatility", model.volatility, "exactly 0 for the named analytic limit"
        )
    limit = _require_mapping(data, "limit")
    direction = _require_text(limit, "direction")
    semantics = _require_text(limit, "semantics")
    preserves = limit.get("preserves_stationary_high_probability")
    transition_process = limit.get("phase_one_transition_process")
    if direction != "downarrow_zero":
        raise ParameterValidationError("metadata", "limit.direction", direction, "downarrow_zero")
    if semantics != "analytic_limit":
        raise ParameterValidationError("metadata", "limit.semantics", semantics, "analytic_limit")
    if preserves is not True:
        raise ParameterValidationError(
            "metadata", "limit.preserves_stationary_high_probability", preserves, "true"
        )
    if transition_process is not False:
        raise ParameterValidationError(
            "metadata", "limit.phase_one_transition_process", transition_process, "false"
        )
    return LimitCaseConfiguration(
        schema_version=version,
        name=name,
        purpose=purpose,
        expected_validation_class="analytic_limit",
        model=model,
        runtime=runtime,
        initial_high_probability=initial_probability,
        initial_state_convention=convention,
        direction=direction,
        semantics=semantics,
        preserves_stationary_high_probability=preserves,
        phase_one_transition_process=transition_process,
    )


def load_executable_configuration(path: str | Path) -> ExecutableConfiguration:
    """Load an ordinary configuration, rejecting limit-only metadata explicitly."""

    result = load_configuration_data(_read_yaml(path), expected="executable")
    assert isinstance(result, ExecutableConfiguration)
    return result


def load_limit_case(path: str | Path) -> LimitCaseConfiguration:
    """Load the named analytic v-down-to-zero case without creating a process."""

    result = load_configuration_data(_read_yaml(path), expected="analytic_limit")
    assert isinstance(result, LimitCaseConfiguration)
    return result


def configuration_to_dict(configuration: Configuration) -> dict[str, Any]:
    """Project a typed configuration into the stable canonical YAML shape."""

    model = configuration.model
    data: dict[str, Any] = {
        "schema_version": configuration.schema_version,
        "fixture": {
            "name": configuration.name,
            "purpose": configuration.purpose,
            "expected_validation_class": configuration.expected_validation_class,
        },
        "parameters": {field: getattr(model, field) for field in _MODEL_FIELDS},
        "derived": {field: getattr(model, field) for field in _DERIVED_FIELDS},
        "runtime": {field: getattr(configuration.runtime, field) for field in _RUNTIME_FIELDS},
        "initial_state": {
            "convention": configuration.initial_state_convention,
            "high_probability": configuration.initial_high_probability,
        },
    }
    if isinstance(configuration, LimitCaseConfiguration):
        data["limit"] = {
            "direction": configuration.direction,
            "semantics": configuration.semantics,
            "preserves_stationary_high_probability": (
                configuration.preserves_stationary_high_probability
            ),
            "phase_one_transition_process": configuration.phase_one_transition_process,
        }
    return data


def serialize_configuration(configuration: Configuration) -> str:
    """Serialize deterministically; key order and input mapping order cannot affect output."""

    return yaml.safe_dump(
        configuration_to_dict(configuration),
        allow_unicode=True,
        sort_keys=True,
        default_flow_style=False,
    )


def load_parameter_registry(path: str | Path | None = None) -> ParameterRegistry:
    """Load and structurally validate the canonical parameter registry."""

    data = _read_yaml(path or _project_dir() / "configs" / "parameters.yaml")
    version = _validate_schema_version(data)
    conventions = _require_mapping(data, "conventions")
    raw_parameters = data.get("parameters")
    if not isinstance(raw_parameters, list) or not raw_parameters:
        raise ParameterValidationError("metadata", "parameters", raw_parameters, "a non-empty list")
    records: list[ParameterRecord] = []
    seen: set[str] = set()
    allowed_roles = {"input", "derived", "runtime", "state"}
    for index, raw in enumerate(raw_parameters):
        if not isinstance(raw, Mapping):
            raise ParameterValidationError("type", f"parameters[{index}]", raw, "a mapping")
        code_name = _require_text(raw, "code_name")
        if code_name in seen:
            raise ParameterValidationError("duplicate", "code_name", code_name, "a unique value")
        seen.add(code_name)
        role = _require_text(raw, "role")
        if role not in allowed_roles:
            raise ParameterValidationError(
                "metadata", f"{code_name}.role", role, str(sorted(allowed_roles))
            )
        anchors = raw.get("source_anchors")
        constraints = raw.get("coupled_constraints", [])
        if (
            not isinstance(anchors, list)
            or not anchors
            or not all(isinstance(x, str) and x for x in anchors)
        ):
            raise ParameterValidationError(
                "metadata", f"{code_name}.source_anchors", anchors, "a non-empty string list"
            )
        if not isinstance(constraints, list) or not all(
            isinstance(x, str) and x for x in constraints
        ):
            raise ParameterValidationError(
                "metadata", f"{code_name}.coupled_constraints", constraints, "a string list"
            )
        derivation = raw.get("derivation")
        if derivation is not None and (not isinstance(derivation, str) or not derivation.strip()):
            raise ParameterValidationError(
                "metadata", f"{code_name}.derivation", derivation, "null or a non-empty string"
            )
        records.append(
            ParameterRecord(
                code_name=code_name,
                symbol=_require_text(raw, "symbol"),
                meaning=_require_text(raw, "meaning"),
                role=role,  # type: ignore[arg-type]
                scalar_type=_require_text(raw, "scalar_type"),
                theoretical_domain=_require_text(raw, "theoretical_domain"),
                simulation_domain=_require_text(raw, "simulation_domain"),
                unit_or_scale=_require_text(raw, "unit_or_scale"),
                endpoint_treatment=_require_text(raw, "endpoint_treatment"),
                derivation=derivation.strip() if isinstance(derivation, str) else None,
                coupled_constraints=tuple(constraints),
                source_anchors=tuple(anchors),
                layer=_require_text(raw, "layer"),
            )
        )
    required = set(_MODEL_FIELDS + _RUNTIME_FIELDS + _DERIVED_FIELDS)
    missing = required - seen
    if missing:
        raise ParameterValidationError(
            "missing", "parameters", sorted(missing), "all loader fields"
        )
    _validate_registry_semantics(records, conventions)
    return ParameterRegistry(version, MappingProxyType(dict(conventions)), tuple(records))


def _validate_registry_semantics(
    records: list[ParameterRecord], conventions: Mapping[str, Any]
) -> None:
    """Reject omissions or weakened endpoint conventions in the canonical contract."""

    entries = {record.code_name: record for record in records}
    required_names = {
        *_MODEL_FIELDS,
        *_RUNTIME_FIELDS,
        *_DERIVED_FIELDS,
        "reasoning_step",
        "correct_answer",
        "latent_productivity_state",
        "productivity_indicator",
        "content_signal",
        "history",
        "productive_count",
        "effective_variance_steps",
        "leaky_accumulator",
        "answer_belief",
        "bayesian_posterior_productivity",
        "bayesian_predictive_productivity",
        "conservative_posterior_productivity",
        "conservative_predictive_productivity",
        "chosen_action",
        "rational_stop_at_leakage",
        "conservative_stop_at_leakage",
        "fully_bayesian_stop",
        "excess_reasoning",
    }
    missing = sorted(required_names - set(entries))
    if missing:
        raise ParameterValidationError(
            "missing",
            "parameters",
            missing,
            "all required model, runtime, state, and benchmark entries",
        )

    required_convention_terms = {
        "initial_state": ("stationary_high_probability", "explicit_override"),
        "answer_prior": ("1/2", "independent"),
        "action_sign_rule": ("exactly when", "tie", "B"),
        "layer_separation": ("sampling/answer", "filtering/stopping"),
        "index_convention": ("s indexes", "starting at 1"),
        "prime_convention": ("predictive", "hat", "conservative"),
        "excess_reasoning_default": (
            "conservative_stop_at_leakage - rational_stop_at_leakage",
            "fully_bayesian_stop",
        ),
        "floating_point_tolerance": ("rel_tol=1e-12", "abs_tol=1e-15"),
        "volatility_scope": ("0 < v <= 1", "analytic-limit metadata"),
    }
    for key, terms in required_convention_terms.items():
        value = conventions.get(key)
        if not isinstance(value, str) or any(term.lower() not in value.lower() for term in terms):
            raise ParameterValidationError(
                "metadata",
                f"conventions.{key}",
                value,
                f"documentation containing {terms}",
            )

    endpoint_terms = {
        "volatility": ("v = 1", "v downarrow 0", "no Phase 1 process"),
        "stationary_high_probability": ("open at both endpoints", "fixed limiting mix"),
        "leakage": ("alpha = 0", "without epsilon substitution", "alpha = 1"),
        "conservatism": ("gamma = 1", "gamma = 0 is invalid"),
        "signal_std": ("zero", "negative", "invalid"),
        "seed": ("zero is valid", "negative", "fractional", "boolean"),
        "chosen_action": ("tie", "resolves to B"),
    }
    for name, terms in endpoint_terms.items():
        text = entries[name].endpoint_treatment
        if any(term.lower() not in text.lower() for term in terms):
            raise ParameterValidationError(
                "metadata",
                f"{name}.endpoint_treatment",
                text,
                f"documented endpoint semantics containing {terms}",
            )

    expected_derivations = {
        "low_to_high_probability": "stationary_high_probability * volatility",
        "high_to_low_probability": "(1 - stationary_high_probability) * volatility",
        "persistence": "1 - volatility",
        "excess_reasoning": "conservative_stop_at_leakage - rational_stop_at_leakage",
    }
    for name, derivation in expected_derivations.items():
        if entries[name].derivation != derivation:
            raise ParameterValidationError(
                "metadata", f"{name}.derivation", entries[name].derivation, derivation
            )
