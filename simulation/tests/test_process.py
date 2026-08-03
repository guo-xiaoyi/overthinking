"""Phase 1 tests for the latent two-state Markov process."""

from __future__ import annotations

import inspect
from dataclasses import replace
from math import log, sqrt
from pathlib import Path

import numpy as np
import pytest

from overthinking_sim import (
    LATENT_STATE_DTYPE,
    LATENT_STATE_ORDER,
    LatentState,
    LatentStateValidationError,
    generate_latent_paths,
    next_high_probability,
    transition_matrix,
)
from overthinking_sim.parameters import (
    ExecutableConfiguration,
    LimitOnlyConfigurationError,
    load_executable_configuration,
    load_limit_case,
)

FIXTURES = Path(__file__).parent / "fixtures" / "parameters"
MASTER_SEED = 20260803
FAMILY_FAILURE_PROBABILITY = 1e-6
STATISTICAL_REPLICATIONS = 20_000
STREAM_INDEX = {
    "stationary": 0,
    "transitions": 1,
    "persistence": 2,
    "iid": 3,
}


@pytest.fixture
def interior() -> ExecutableConfiguration:
    return load_executable_configuration(FIXTURES / "interior.yaml")


@pytest.fixture
def iid() -> ExecutableConfiguration:
    return load_executable_configuration(FIXTURES / "volatility_one_iid.yaml")


def _runtime_case(
    configuration: ExecutableConfiguration,
    *,
    horizon: int,
    replications: int,
    initial_high_probability: float | None = None,
) -> ExecutableConfiguration:
    initial_probability = (
        configuration.initial_high_probability
        if initial_high_probability is None
        else initial_high_probability
    )
    convention = (
        configuration.initial_state_convention
        if initial_high_probability is None
        else "explicit_override"
    )
    return replace(
        configuration,
        runtime=replace(
            configuration.runtime,
            horizon=horizon,
            replications=replications,
        ),
        initial_high_probability=initial_probability,
        initial_state_convention=convention,
    )


def _spawned_rng(stream_name: str) -> np.random.Generator:
    children = np.random.SeedSequence(MASTER_SEED).spawn(len(STREAM_INDEX))
    return np.random.default_rng(children[STREAM_INDEX[stream_name]])


def _hoeffding_radius(*, checks: int, sample_count: int) -> float:
    assert checks > 0
    assert sample_count > 0
    per_check_failure_probability = FAMILY_FAILURE_PROBABILITY / checks
    return sqrt(log(2.0 / per_check_failure_probability) / (2.0 * sample_count))


def _assert_frequency(
    *,
    family: str,
    check: str,
    estimate: float,
    target: float,
    checks: int,
    sample_count: int,
) -> None:
    radius = _hoeffding_radius(checks=checks, sample_count=sample_count)
    spawn_key = (STREAM_INDEX[family],)
    message = (
        f"family={family}, check={check}, K={checks}, n={sample_count}, "
        f"target={target:.10f}, estimate={estimate:.10f}, radius={radius:.10f}, "
        f"family_delta={FAMILY_FAILURE_PROBABILITY}, master_seed={MASTER_SEED}, "
        f"spawn_key={spawn_key}"
    )
    assert radius < min(target, 1.0 - target), f"insufficiently powered: {message}"
    assert abs(estimate - target) <= radius, message


def test_public_state_contract_and_root_exports() -> None:
    assert LatentState.LOW.value == 0
    assert LatentState.HIGH.value == 1
    assert LATENT_STATE_ORDER == (LatentState.LOW, LatentState.HIGH)
    assert np.dtype(np.uint8) == LATENT_STATE_DTYPE
    assert list(inspect.signature(generate_latent_paths).parameters) == ["configuration", "rng"]
    assert inspect.signature(generate_latent_paths).parameters["rng"].kind.name == "KEYWORD_ONLY"


def test_transition_matrix_entries_scalar_reference_and_fresh_result(
    interior: ExecutableConfiguration,
) -> None:
    model = interior.model
    matrix = transition_matrix(model)
    expected = np.array(
        [
            [1.0 - model.low_to_high_probability, model.low_to_high_probability],
            [model.high_to_low_probability, 1.0 - model.high_to_low_probability],
        ],
        dtype=np.float64,
    )
    assert matrix.shape == (2, 2)
    assert matrix.dtype == np.float64
    np.testing.assert_array_equal(matrix, expected)
    assert next_high_probability(model, LatentState.LOW) == matrix[0, 1]
    assert next_high_probability(model, LatentState.HIGH) == matrix[1, 1]
    assert next_high_probability(model, np.int64(0)) == matrix[0, 1]
    assert next_high_probability(model, 1) == matrix[1, 1]
    assert transition_matrix(model) is not matrix


@pytest.mark.parametrize(
    "state",
    [-1, 2, True, False, 0.0, 1.0, 0.5, "LOW", object()],
)
def test_invalid_scalar_state_is_rejected(interior: ExecutableConfiguration, state: object) -> None:
    with pytest.raises(LatentStateValidationError, match="LOW.*HIGH"):
        next_high_probability(interior.model, state)  # type: ignore[arg-type]


def test_transition_algebra_and_closed_form(interior: ExecutableConfiguration) -> None:
    model = interior.model
    matrix = transition_matrix(model)
    assert np.all(np.isfinite(matrix))
    assert np.all((matrix >= 0.0) & (matrix <= 1.0))
    np.testing.assert_allclose(matrix.sum(axis=1), 1.0, rtol=1e-12, atol=1e-15)

    stationary = np.array(
        [1.0 - model.stationary_high_probability, model.stationary_high_probability]
    )
    np.testing.assert_allclose(stationary @ matrix, stationary, rtol=1e-12, atol=1e-15)
    assert matrix[0, 0] + matrix[1, 1] - 1.0 == pytest.approx(
        model.persistence, rel=1e-12, abs=1e-15
    )
    assert np.linalg.det(matrix) == pytest.approx(model.persistence, rel=1e-12, abs=1e-15)

    for transitions in (0, 1, 2, 5):
        for initial_high_probability in (0.0, model.stationary_high_probability, 0.37, 1.0):
            initial = np.array([1.0 - initial_high_probability, initial_high_probability])
            calculated = (initial @ np.linalg.matrix_power(matrix, transitions))[LatentState.HIGH]
            target = model.stationary_high_probability + model.persistence**transitions * (
                initial_high_probability - model.stationary_high_probability
            )
            assert calculated == pytest.approx(target, rel=1e-12, abs=1e-15)


def test_iid_endpoint_has_identical_rows_and_forgets_initial_state(
    iid: ExecutableConfiguration,
) -> None:
    model = iid.model
    matrix = transition_matrix(model)
    expected_row = np.array(
        [1.0 - model.stationary_high_probability, model.stationary_high_probability]
    )
    assert model.persistence == 0.0
    np.testing.assert_array_equal(matrix[0], expected_row)
    np.testing.assert_array_equal(matrix[1], expected_row)
    for initial_high_probability in (0.0, 0.37, 1.0):
        initial = np.array([1.0 - initial_high_probability, initial_high_probability])
        for transitions in (1, 2, 5):
            probability = (initial @ np.linalg.matrix_power(matrix, transitions))[LatentState.HIGH]
            assert probability == pytest.approx(model.stationary_high_probability, abs=1e-15)


@pytest.mark.parametrize(("replications", "horizon"), [(1, 1), (7, 1), (1, 5), (7, 5)])
def test_generated_shape_dtype_values_and_time_index(
    interior: ExecutableConfiguration, replications: int, horizon: int
) -> None:
    configuration = _runtime_case(
        interior,
        horizon=horizon,
        replications=replications,
        initial_high_probability=1.0,
    )
    states = generate_latent_paths(configuration, rng=np.random.default_rng(7103))
    assert states.shape == (replications, horizon)
    assert states.dtype == np.uint8
    assert set(np.unique(states)).issubset({LatentState.LOW, LatentState.HIGH})
    np.testing.assert_array_equal(states[:, 0], LatentState.HIGH)


def test_one_transition_uses_preceding_state_and_canonical_kernel(
    interior: ExecutableConfiguration,
) -> None:
    configuration = _runtime_case(
        interior, horizon=2, replications=12, initial_high_probability=0.45
    )
    actual_rng = np.random.default_rng(991)
    reference_rng = np.random.default_rng(991)
    states = generate_latent_paths(configuration, rng=actual_rng)

    initial = (
        reference_rng.random(configuration.runtime.replications)
        < configuration.initial_high_probability
    ).astype(np.uint8)
    probability_high = transition_matrix(configuration.model)[initial, LatentState.HIGH]
    following = (
        reference_rng.random(configuration.runtime.replications) < probability_high
    ).astype(np.uint8)
    np.testing.assert_array_equal(states[:, 0], initial)
    np.testing.assert_array_equal(states[:, 1], following)


def test_horizon_one_consumes_initialization_but_no_transition(
    interior: ExecutableConfiguration,
) -> None:
    configuration = _runtime_case(interior, horizon=1, replications=8)
    actual_rng = np.random.default_rng(43)
    reference_rng = np.random.default_rng(43)
    generate_latent_paths(configuration, rng=actual_rng)
    reference_rng.random(configuration.runtime.replications)
    assert actual_rng.random() == reference_rng.random()


@pytest.mark.parametrize("initial_probability", [0.0, 1.0])
def test_explicit_deterministic_initialization_is_honored(
    interior: ExecutableConfiguration, initial_probability: float
) -> None:
    configuration = _runtime_case(
        interior,
        horizon=3,
        replications=25,
        initial_high_probability=initial_probability,
    )
    states = generate_latent_paths(configuration, rng=np.random.default_rng(8))
    np.testing.assert_array_equal(states[:, 0], np.uint8(initial_probability))


def test_process_entry_points_reject_limit_only_configuration() -> None:
    limit = load_limit_case(FIXTURES / "volatility_zero_limit.yaml")
    with pytest.raises(LimitOnlyConfigurationError, match="executable-domain rule"):
        transition_matrix(limit.model)
    with pytest.raises(LimitOnlyConfigurationError, match="executable-domain rule"):
        next_high_probability(limit.model, LatentState.LOW)
    with pytest.raises(LimitOnlyConfigurationError, match="executable-domain rule"):
        generate_latent_paths(limit, rng=np.random.default_rng(1))  # type: ignore[arg-type]


def test_generator_argument_and_configuration_are_runtime_checked(
    interior: ExecutableConfiguration,
) -> None:
    with pytest.raises(TypeError, match="caller-owned"):
        generate_latent_paths(interior, rng=object())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="positional argument"):
        generate_latent_paths(interior, np.random.default_rng(1))  # type: ignore[misc]


def test_equivalent_seed_sequence_metadata_reproduces_paths(
    interior: ExecutableConfiguration,
) -> None:
    configuration = _runtime_case(interior, horizon=12, replications=40)
    first = np.random.default_rng(np.random.SeedSequence(configuration.runtime.seed))
    second = np.random.default_rng(np.random.SeedSequence(configuration.runtime.seed))
    np.testing.assert_array_equal(
        generate_latent_paths(configuration, rng=first),
        generate_latent_paths(configuration, rng=second),
    )


def test_reusing_an_advanced_generator_consumes_new_draws(
    interior: ExecutableConfiguration,
) -> None:
    configuration = _runtime_case(interior, horizon=15, replications=100)
    rng = np.random.default_rng(55)
    first = generate_latent_paths(configuration, rng=rng)
    second = generate_latent_paths(configuration, rng=rng)
    assert not np.array_equal(first, second)


def test_named_spawned_stream_plan_reproduces(interior: ExecutableConfiguration) -> None:
    configuration = _runtime_case(interior, horizon=9, replications=30)
    first_children = np.random.SeedSequence(MASTER_SEED).spawn(len(STREAM_INDEX))
    second_children = np.random.SeedSequence(MASTER_SEED).spawn(len(STREAM_INDEX))
    index = STREAM_INDEX["persistence"]
    assert first_children[index].spawn_key == (index,)
    np.testing.assert_array_equal(
        generate_latent_paths(configuration, rng=np.random.default_rng(first_children[index])),
        generate_latent_paths(configuration, rng=np.random.default_rng(second_children[index])),
    )


def test_unrelated_model_fields_do_not_change_latent_paths(
    interior: ExecutableConfiguration,
) -> None:
    changed_model = replace(
        interior.model,
        productive_probability_high=0.9,
        productive_probability_low=0.1,
        signal_mean=2.0,
        signal_std=0.75,
        deliberation_cost=0.07,
        leakage=0.95,
        conservatism=0.25,
    )
    changed = replace(interior, model=changed_model)
    first = generate_latent_paths(interior, rng=np.random.default_rng(9917))
    second = generate_latent_paths(changed, rng=np.random.default_rng(9917))
    np.testing.assert_array_equal(first, second)


def test_sampling_does_not_use_legacy_global_random_state(
    interior: ExecutableConfiguration, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError(f"legacy global RNG called with {args!r}, {kwargs!r}")

    monkeypatch.setattr(np.random, "random", forbidden)
    monkeypatch.setattr(np.random, "seed", forbidden)
    configuration = _runtime_case(interior, horizon=4, replications=10)
    states = generate_latent_paths(configuration, rng=np.random.default_rng(4))
    assert states.shape == (10, 4)


def test_seeded_stationary_frequencies(interior: ExecutableConfiguration) -> None:
    positions = (0, 50, 199)
    configuration = _runtime_case(
        interior,
        horizon=max(positions) + 1,
        replications=STATISTICAL_REPLICATIONS,
    )
    states = generate_latent_paths(configuration, rng=_spawned_rng("stationary"))
    for position in positions:
        _assert_frequency(
            family="stationary",
            check=f"theta_{position + 1}_high",
            estimate=float(states[:, position].mean()),
            target=interior.model.stationary_high_probability,
            checks=len(positions),
            sample_count=STATISTICAL_REPLICATIONS,
        )


def test_seeded_transition_frequencies(interior: ExecutableConfiguration) -> None:
    checks = 2
    rng = _spawned_rng("transitions")
    high_case = _runtime_case(
        interior,
        horizon=2,
        replications=STATISTICAL_REPLICATIONS,
        initial_high_probability=1.0,
    )
    low_case = _runtime_case(
        interior,
        horizon=2,
        replications=STATISTICAL_REPLICATIONS,
        initial_high_probability=0.0,
    )
    high_paths = generate_latent_paths(high_case, rng=rng)
    low_paths = generate_latent_paths(low_case, rng=rng)
    _assert_frequency(
        family="transitions",
        check="high_to_low",
        estimate=float((high_paths[:, 1] == LatentState.LOW).mean()),
        target=interior.model.high_to_low_probability,
        checks=checks,
        sample_count=STATISTICAL_REPLICATIONS,
    )
    _assert_frequency(
        family="transitions",
        check="low_to_high",
        estimate=float((low_paths[:, 1] == LatentState.HIGH).mean()),
        target=interior.model.low_to_high_probability,
        checks=checks,
        sample_count=STATISTICAL_REPLICATIONS,
    )


def test_seeded_persistence_frequencies(interior: ExecutableConfiguration) -> None:
    transitions = (1, 2, 5)
    checks = 2 * len(transitions)
    rng = _spawned_rng("persistence")
    for initial_probability, name in ((0.0, "low"), (1.0, "high")):
        configuration = _runtime_case(
            interior,
            horizon=max(transitions) + 1,
            replications=STATISTICAL_REPLICATIONS,
            initial_high_probability=initial_probability,
        )
        states = generate_latent_paths(configuration, rng=rng)
        for k in transitions:
            target = interior.model.stationary_high_probability + interior.model.persistence**k * (
                initial_probability - interior.model.stationary_high_probability
            )
            _assert_frequency(
                family="persistence",
                check=f"{name}_initial_k_{k}",
                estimate=float(states[:, k].mean()),
                target=target,
                checks=checks,
                sample_count=STATISTICAL_REPLICATIONS,
            )


def test_seeded_iid_endpoint_frequencies(iid: ExecutableConfiguration) -> None:
    cases = ((0.0, "low"), (1.0, "high"))
    positions = (1, 2, 5)
    checks = len(cases) * len(positions)
    rng = _spawned_rng("iid")
    for initial_probability, name in cases:
        configuration = _runtime_case(
            iid,
            horizon=max(positions) + 1,
            replications=STATISTICAL_REPLICATIONS,
            initial_high_probability=initial_probability,
        )
        states = generate_latent_paths(configuration, rng=rng)
        for position in positions:
            _assert_frequency(
                family="iid",
                check=f"{name}_initial_theta_{position + 1}_high",
                estimate=float(states[:, position].mean()),
                target=iid.model.stationary_high_probability,
                checks=checks,
                sample_count=STATISTICAL_REPLICATIONS,
            )
