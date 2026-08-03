from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest
import yaml

from overthinking_sim.parameters import (
    DERIVED_VALUE_ABS_TOLERANCE,
    DERIVED_VALUE_REL_TOLERANCE,
    ExecutableConfiguration,
    LimitCaseConfiguration,
    LimitOnlyConfigurationError,
    ParameterValidationError,
    load_configuration_data,
    load_executable_configuration,
    load_limit_case,
    load_parameter_registry,
    serialize_configuration,
)

FIXTURES = Path(__file__).parent / "fixtures" / "parameters"
EXECUTABLE_FIXTURES = (
    "interior",
    "alpha_zero",
    "alpha_one",
    "gamma_one",
    "volatility_one_iid",
)


def _yaml(name: str) -> dict:
    value = yaml.safe_load((FIXTURES / name).read_text(encoding="utf-8"))
    assert isinstance(value, dict)
    return value


def _set_path(data: dict, dotted_path: str, value: object) -> None:
    keys = dotted_path.split(".")
    target = data
    for key in keys[:-1]:
        target = target[key]
    target[keys[-1]] = value


@pytest.mark.parametrize("name", EXECUTABLE_FIXTURES)
def test_positive_executable_fixture_loads(name: str) -> None:
    configuration = load_executable_configuration(FIXTURES / f"{name}.yaml")
    assert isinstance(configuration, ExecutableConfiguration)
    assert configuration.name == name
    assert configuration.purpose
    assert configuration.initial_state_convention == "stationary"
    assert configuration.initial_high_probability == configuration.model.stationary_high_probability


def test_interior_transition_derivations_and_immutability() -> None:
    configuration = load_executable_configuration(FIXTURES / "interior.yaml")
    model = configuration.model
    assert 0.0 < model.volatility < 1.0
    assert 0.0 < model.productive_probability_low < model.productive_probability_high < 1.0
    assert model.low_to_high_probability == model.stationary_high_probability * model.volatility
    assert (
        model.high_to_low_probability
        == (1.0 - model.stationary_high_probability) * model.volatility
    )
    assert model.low_to_high_probability + model.high_to_low_probability == model.volatility
    assert model.persistence == 1.0 - model.volatility
    with pytest.raises(FrozenInstanceError):
        model.volatility = 0.5  # type: ignore[misc]


def test_alpha_zero_is_exact_without_epsilon() -> None:
    model = load_executable_configuration(FIXTURES / "alpha_zero.yaml").model
    assert model.leakage == 0.0


def test_alpha_one_is_full_retention() -> None:
    model = load_executable_configuration(FIXTURES / "alpha_one.yaml").model
    assert model.leakage == 1.0


def test_gamma_one_selects_bayesian_filter() -> None:
    model = load_executable_configuration(FIXTURES / "gamma_one.yaml").model
    assert model.conservatism == 1.0


def test_volatility_one_is_iid_endpoint() -> None:
    model = load_executable_configuration(FIXTURES / "volatility_one_iid.yaml").model
    assert model.volatility == 1.0
    assert model.persistence == 0.0
    assert model.high_to_low_probability + model.low_to_high_probability == 1.0


def test_compatible_fully_bayesian_endpoint_combination() -> None:
    data = _yaml("alpha_zero.yaml")
    data["parameters"]["conservatism"] = 1.0
    configuration = load_configuration_data(data, expected="executable")
    assert configuration.model.leakage == 0.0
    assert configuration.model.conservatism == 1.0


def test_volatility_zero_loads_only_as_analytic_limit() -> None:
    path = FIXTURES / "volatility_zero_limit.yaml"
    configuration = load_limit_case(path)
    assert isinstance(configuration, LimitCaseConfiguration)
    assert configuration.model.volatility == 0.0
    assert configuration.model.low_to_high_probability == 0.0
    assert configuration.model.high_to_low_probability == 0.0
    assert configuration.model.persistence == 1.0
    assert configuration.initial_high_probability == 0.6
    assert configuration.preserves_stationary_high_probability
    assert not configuration.phase_one_transition_process
    with pytest.raises(LimitOnlyConfigurationError) as caught:
        load_executable_configuration(path)
    assert caught.value.category == "limit_only"
    assert caught.value.field == "volatility"


@pytest.mark.parametrize("name", (*EXECUTABLE_FIXTURES, "volatility_zero_limit"))
def test_canonical_serialization_round_trip_is_stable(name: str) -> None:
    path = FIXTURES / f"{name}.yaml"
    configuration = (
        load_limit_case(path)
        if name == "volatility_zero_limit"
        else load_executable_configuration(path)
    )
    first = serialize_configuration(configuration)
    expected = "analytic_limit" if name == "volatility_zero_limit" else "executable"
    reloaded = load_configuration_data(yaml.safe_load(first), expected=expected)
    assert reloaded == configuration
    assert serialize_configuration(reloaded) == first


def test_mapping_key_order_does_not_change_meaning_or_serialization() -> None:
    original = _yaml("interior.yaml")
    reversed_top_level = dict(reversed(list(original.items())))
    reversed_top_level["parameters"] = dict(reversed(list(original["parameters"].items())))
    first = load_configuration_data(original, expected="executable")
    second = load_configuration_data(reversed_top_level, expected="executable")
    assert first == second
    assert serialize_configuration(first) == serialize_configuration(second)


def test_named_derived_tolerances_are_documented_and_applied() -> None:
    assert DERIVED_VALUE_REL_TOLERANCE == 1e-12
    assert DERIVED_VALUE_ABS_TOLERANCE == 1e-15
    data = _yaml("interior.yaml")
    data["derived"]["low_to_high_probability"] += 1e-13
    result = load_configuration_data(data, expected="executable")
    assert result.model.low_to_high_probability == 0.21


def test_explicit_initial_state_override_must_be_named() -> None:
    data = _yaml("interior.yaml")
    data["initial_state"]["high_probability"] = 0.4
    with pytest.raises(ParameterValidationError) as caught:
        load_configuration_data(data, expected="executable")
    assert caught.value.category == "coupled"
    assert caught.value.field == "initial_state.high_probability"
    data["initial_state"]["convention"] = "explicit_override"
    assert load_configuration_data(data, expected="executable").initial_high_probability == 0.4


def _negative_cases() -> list[dict]:
    data = _yaml("negative_cases.yaml")
    return data["cases"]


@pytest.mark.parametrize("case", _negative_cases(), ids=lambda case: case["id"])
def test_focused_negative_fixtures_fail_for_stated_contract(case: dict) -> None:
    data = _yaml("interior.yaml")
    _set_path(data, case["path"], case["value"])
    with pytest.raises(ParameterValidationError) as caught:
        load_configuration_data(data, expected="executable")
    assert caught.value.category == case["category"]
    assert caught.value.field == case["field"]
    assert case["field"] in str(caught.value)
    assert "expected" in str(caught.value)


NUMERIC_PATHS = (
    *(
        f"parameters.{field}"
        for field in (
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
    ),
    "derived.low_to_high_probability",
    "derived.high_to_low_probability",
    "derived.persistence",
    "runtime.horizon",
    "runtime.replications",
    "runtime.seed",
    "initial_state.high_probability",
)


@pytest.mark.parametrize("dotted_path", NUMERIC_PATHS)
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_every_numeric_field_rejects_each_nonfinite_value(dotted_path: str, value: float) -> None:
    data = _yaml("interior.yaml")
    _set_path(data, dotted_path, value)
    with pytest.raises(ParameterValidationError) as caught:
        load_configuration_data(data, expected="executable")
    assert caught.value.category == "finiteness"
    assert caught.value.field == dotted_path.removeprefix("parameters.").removeprefix(
        "derived."
    ).removeprefix("runtime.")


@pytest.mark.parametrize(
    "field",
    (
        "volatility",
        "stationary_high_probability",
        "productive_probability_high",
        "productive_probability_low",
        "signal_mean",
        "signal_std",
        "deliberation_cost",
        "leakage",
        "conservatism",
    ),
)
def test_model_numeric_fields_reject_booleans(field: str) -> None:
    data = _yaml("interior.yaml")
    data["parameters"][field] = True
    with pytest.raises(ParameterValidationError) as caught:
        load_configuration_data(data, expected="executable")
    assert caught.value.category == "type"
    assert caught.value.field == field


def test_registry_covers_all_required_roles_and_symbols() -> None:
    registry = load_parameter_registry()
    entries = registry.by_name()
    required = {
        "volatility",
        "stationary_high_probability",
        "high_to_low_probability",
        "low_to_high_probability",
        "persistence",
        "productive_probability_high",
        "productive_probability_low",
        "signal_mean",
        "signal_std",
        "deliberation_cost",
        "leakage",
        "conservatism",
        "horizon",
        "replications",
        "seed",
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
    }
    assert required <= set(entries)
    assert {entry.role for entry in entries.values()} == {"input", "derived", "runtime", "state"}
    assert all(entry.source_anchors for entry in entries.values())


def test_registry_rejects_undocumented_endpoint_semantics(tmp_path: Path) -> None:
    source = Path(__file__).resolve().parents[1] / "configs" / "parameters.yaml"
    data = yaml.safe_load(source.read_text(encoding="utf-8"))
    leakage = next(item for item in data["parameters"] if item["code_name"] == "leakage")
    leakage["endpoint_treatment"] = "Both endpoints work."
    mutated = tmp_path / "parameters.yaml"
    mutated.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    with pytest.raises(ParameterValidationError) as caught:
        load_parameter_registry(mutated)
    assert caught.value.category == "metadata"
    assert caught.value.field == "leakage.endpoint_treatment"
