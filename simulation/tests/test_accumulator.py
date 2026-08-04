"""Phase 3 tests for the deterministic answer layer."""

from __future__ import annotations

import ast
import inspect
import textwrap
from dataclasses import fields, is_dataclass, replace
from math import log, sqrt
from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit, ndtr
from scipy.stats import chi2, norm

import overthinking_sim.accumulator as accumulator_module
from overthinking_sim import (
    ANSWER_PATH_FLOAT_DTYPE,
    PRODUCTIVE_COUNT_DTYPE,
    AnswerLayerValidationError,
    AnswerPaths,
    CorrectAnswer,
    ObservablePaths,
    accumulate_weighted_content,
    action_correctness,
    choose_actions,
    compute_answer_beliefs,
    compute_answer_paths,
    compute_effective_variance_steps,
    count_productive_steps,
    generate_latent_paths,
    generate_observable_paths,
    leakage_law_mean,
    leakage_law_variance,
    leakage_weights,
    load_executable_configuration,
    one_based_steps,
    prior_averaged_conditional_accuracy,
    signal_to_noise_index,
    weight_content_signals,
)
from overthinking_sim.parameters import (
    ExecutableConfiguration,
    LimitOnlyConfigurationError,
    load_limit_case,
)

FIXTURES = Path(__file__).parent / "fixtures" / "parameters"
MASTER_SEED = 20260803
MOMENT_REPLICATIONS = 25_000
ACCURACY_REPLICATIONS = 25_000
MOMENT_FAMILY_FAILURE_PROBABILITY = 0.01
ACCURACY_FAMILY_FAILURE_PROBABILITY = 0.01
FLOAT64_EPSILON = np.finfo(np.float64).eps
ACCUMULATION_ERROR_FACTOR = 8

# Declared before canonical generation.  Every productivity tuple is a complete
# prefix, and each content row is an independent path-level sample.
MOMENT_CELLS = tuple(
    (answer, leakage, productivity)
    for answer in (CorrectAnswer.B, CorrectAnswer.A)
    for leakage, productivity in (
        (0.0, (1, 0, 1, 0)),
        (0.3, (1, 0, 0, 1)),
        (0.3, (1, 1, 0, 1, 0)),
        (1.0, (0, 1, 0, 1)),
    )
)

ACCURACY_CELLS = tuple(
    (leakage, productivity)
    for leakage in (0.0, 0.3, 1.0)
    for productivity in (
        (1, 0, 0, 0),
        (1, 0, 1, 0),
        (1, 1, 1, 1),
    )
)


@pytest.fixture
def interior() -> ExecutableConfiguration:
    return load_executable_configuration(FIXTURES / "interior.yaml")


def _runtime_case(
    configuration: ExecutableConfiguration,
    *,
    replications: int,
    horizon: int,
) -> ExecutableConfiguration:
    return replace(
        configuration,
        runtime=replace(
            configuration.runtime,
            replications=replications,
            horizon=horizon,
        ),
    )


def _controlled_observables() -> ObservablePaths:
    return ObservablePaths(
        correct_answers=np.array([1, 0, 1], dtype=np.uint8),
        productivity_indicators=np.array(
            [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 0, 0]],
            dtype=np.uint8,
        ),
        content_signals=np.array(
            [[2.0, -3.0, 4.0, 5.0], [7.0, -11.0, 13.0, -17.0], [19.0, 23.0, -29.0, 31.0]],
            dtype=np.float64,
        ),
    )


def _assert_answer_paths_equal(first: AnswerPaths, second: AnswerPaths) -> None:
    for field in fields(AnswerPaths):
        np.testing.assert_array_equal(getattr(first, field.name), getattr(second, field.name))


def _accumulation_tolerances(increments: np.ndarray) -> tuple[float, float]:
    horizon = increments.shape[1]
    magnitude = max(1.0, float(np.max(np.abs(increments))))
    relative = ACCUMULATION_ERROR_FACTOR * FLOAT64_EPSILON * horizon
    absolute = relative * magnitude
    return relative, absolute


def test_public_contract_dependency_and_exports() -> None:
    assert np.dtype(np.float64) == ANSWER_PATH_FLOAT_DTYPE
    assert np.dtype(np.int64) == PRODUCTIVE_COUNT_DTYPE
    assert is_dataclass(AnswerPaths)
    assert AnswerPaths.__dataclass_params__.frozen
    assert hasattr(AnswerPaths, "__slots__")
    assert tuple(field.name for field in fields(AnswerPaths)) == (
        "weighted_content_signals",
        "productive_counts",
        "effective_variance_steps",
        "leaky_accumulators",
        "answer_beliefs",
        "chosen_actions",
    )
    assert tuple(inspect.signature(compute_answer_paths).parameters) == (
        "configuration",
        "observables",
    )
    source = inspect.getsource(accumulator_module)
    assert "from scipy.special import expit, ndtr" in source
    for forbidden in (
        "import random",
        "default_rng(",
        "np.random",
        "import pandas",
        "import matplotlib",
        "import seaborn",
    ):
        assert forbidden not in source
    for path_function in (
        weight_content_signals,
        accumulate_weighted_content,
        count_productive_steps,
        compute_effective_variance_steps,
        compute_answer_beliefs,
        choose_actions,
        compute_answer_paths,
    ):
        tree = ast.parse(textwrap.dedent(inspect.getsource(path_function)))
        assert not any(isinstance(node, (ast.For, ast.AsyncFor)) for node in ast.walk(tree))


def test_controlled_batch_matches_every_equation(interior: ExecutableConfiguration) -> None:
    configuration = _runtime_case(interior, replications=3, horizon=4)
    observables = _controlled_observables()
    snapshots = tuple(
        value.copy()
        for value in (
            observables.correct_answers,
            observables.productivity_indicators,
            observables.content_signals,
        )
    )
    result = compute_answer_paths(configuration, observables)

    productivity = observables.productivity_indicators
    content = observables.content_signals
    expected_weights = productivity + configuration.model.leakage * (1 - productivity)
    expected_weighted = expected_weights * content
    expected_counts = np.cumsum(productivity, axis=1, dtype=np.int64)
    steps = np.arange(1, 5, dtype=np.int64)[np.newaxis, :]
    expected_effective = expected_counts + configuration.model.leakage**2 * (
        steps - expected_counts
    )
    expected_accumulators = np.cumsum(expected_weighted, axis=1)
    cumulative_rtol, cumulative_atol = _accumulation_tolerances(expected_weighted)
    expected_beliefs = expit(
        (2 * configuration.model.signal_mean / configuration.model.signal_std**2)
        * expected_accumulators
    )
    expected_actions = (expected_accumulators > 0.0).astype(np.uint8)

    np.testing.assert_array_equal(result.weighted_content_signals, expected_weighted)
    np.testing.assert_array_equal(result.productive_counts, expected_counts)
    np.testing.assert_allclose(
        result.effective_variance_steps,
        expected_effective,
        rtol=0.0,
        atol=0.0,
    )
    np.testing.assert_allclose(
        result.leaky_accumulators,
        expected_accumulators,
        rtol=cumulative_rtol,
        atol=cumulative_atol,
    )
    np.testing.assert_array_equal(result.answer_beliefs, expected_beliefs)
    np.testing.assert_array_equal(result.chosen_actions, expected_actions)
    for actual, expected in zip(
        (
            observables.correct_answers,
            observables.productivity_indicators,
            observables.content_signals,
        ),
        snapshots,
        strict=True,
    ):
        np.testing.assert_array_equal(actual, expected)


def test_output_contract_immutability_nonaliasing_and_purity(
    interior: ExecutableConfiguration,
) -> None:
    configuration = _runtime_case(interior, replications=1, horizon=1)
    observables = ObservablePaths(
        correct_answers=np.array([1], dtype=np.uint8),
        productivity_indicators=np.array([[0]], dtype=np.uint8),
        content_signals=np.array([[2.5]], dtype=np.float64),
    )
    first = compute_answer_paths(configuration, observables)
    second = compute_answer_paths(configuration, observables)
    _assert_answer_paths_equal(first, second)
    expected_dtypes = (
        np.float64,
        np.int64,
        np.float64,
        np.float64,
        np.float64,
        np.uint8,
    )
    inputs = (
        observables.correct_answers,
        observables.productivity_indicators,
        observables.content_signals,
    )
    for field, expected_dtype in zip(fields(AnswerPaths), expected_dtypes, strict=True):
        value = getattr(first, field.name)
        assert value.shape == (1, 1)
        assert value.dtype == expected_dtype
        assert not value.flags.writeable
        assert all(not np.shares_memory(value, input_value) for input_value in inputs)
        with pytest.raises(ValueError, match="read-only"):
            value[0, 0] = 0
    with pytest.raises((AttributeError, TypeError)):
        first.answer_beliefs = np.zeros((1, 1))  # type: ignore[misc]


def test_answer_paths_constructor_defensively_copies() -> None:
    float_array = np.ones((1, 1), dtype=np.float64)
    counts = np.ones((1, 1), dtype=np.int64)
    actions = np.ones((1, 1), dtype=np.uint8)
    batch = AnswerPaths(
        weighted_content_signals=float_array,
        productive_counts=counts,
        effective_variance_steps=float_array,
        leaky_accumulators=float_array,
        answer_beliefs=float_array,
        chosen_actions=actions,
    )
    float_array[0, 0] = 7.0
    counts[0, 0] = 0
    actions[0, 0] = 0
    assert batch.weighted_content_signals[0, 0] == 1.0
    assert batch.productive_counts[0, 0] == 1
    assert batch.chosen_actions[0, 0] == CorrectAnswer.A


@pytest.mark.parametrize(
    "invalid",
    [
        [1, 0],
        np.array([[1, 0]], dtype=bool),
        np.array([[1, 0]], dtype=np.int64),
        np.array([[1.0, 0.0]], dtype=np.float64),
        np.array([1, 0], dtype=np.uint8),
        np.array([[1, 2]], dtype=np.uint8),
    ],
)
def test_productivity_helpers_reject_noncanonical_inputs(invalid: object) -> None:
    with pytest.raises((TypeError, AnswerLayerValidationError)):
        leakage_weights(invalid, 0.3)  # type: ignore[arg-type]


@pytest.mark.parametrize("leakage", [-0.1, 1.1, np.nan, np.inf, True, "0.3"])
def test_leakage_helpers_reject_invalid_values(leakage: object) -> None:
    productivity = np.array([[1, 0]], dtype=np.uint8)
    with pytest.raises((TypeError, AnswerLayerValidationError)):
        leakage_weights(productivity, leakage)  # type: ignore[arg-type]


def test_compute_rejects_malformed_inputs_without_mutation(
    interior: ExecutableConfiguration,
) -> None:
    configuration = _runtime_case(interior, replications=3, horizon=4)
    valid = _controlled_observables()
    invalid_batches = (
        ObservablePaths(
            correct_answers=valid.correct_answers.astype(np.int64),
            productivity_indicators=valid.productivity_indicators,
            content_signals=valid.content_signals,
        ),
        ObservablePaths(
            correct_answers=np.array([1, 0, 2], dtype=np.uint8),
            productivity_indicators=valid.productivity_indicators,
            content_signals=valid.content_signals,
        ),
        ObservablePaths(
            correct_answers=valid.correct_answers,
            productivity_indicators=valid.productivity_indicators.astype(bool),
            content_signals=valid.content_signals,
        ),
        ObservablePaths(
            correct_answers=valid.correct_answers,
            productivity_indicators=valid.productivity_indicators[:, :3],
            content_signals=valid.content_signals,
        ),
        ObservablePaths(
            correct_answers=valid.correct_answers,
            productivity_indicators=valid.productivity_indicators,
            content_signals=valid.content_signals.astype(np.float32),
        ),
        ObservablePaths(
            correct_answers=valid.correct_answers,
            productivity_indicators=valid.productivity_indicators,
            content_signals=np.where(
                np.indices(valid.content_signals.shape)[1] == 0,
                np.nan,
                valid.content_signals,
            ),
        ),
        ObservablePaths(
            correct_answers=valid.correct_answers,
            productivity_indicators=valid.productivity_indicators,
            content_signals=np.where(
                np.indices(valid.content_signals.shape)[1] == 1,
                np.inf,
                valid.content_signals,
            ),
        ),
        ObservablePaths(
            correct_answers=valid.correct_answers,
            productivity_indicators=valid.productivity_indicators,
            content_signals=np.where(
                np.indices(valid.content_signals.shape)[1] == 2,
                -np.inf,
                valid.content_signals,
            ),
        ),
    )
    for invalid in invalid_batches:
        snapshots = tuple(
            value.copy()
            for value in (
                invalid.correct_answers,
                invalid.productivity_indicators,
                invalid.content_signals,
            )
        )
        with pytest.raises((TypeError, AnswerLayerValidationError)):
            compute_answer_paths(configuration, invalid)
        for actual, expected in zip(
            (
                invalid.correct_answers,
                invalid.productivity_indicators,
                invalid.content_signals,
            ),
            snapshots,
            strict=True,
        ):
            np.testing.assert_array_equal(actual, expected)

    with pytest.raises(TypeError, match="ExecutableConfiguration"):
        compute_answer_paths(object(), valid)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="ObservablePaths"):
        compute_answer_paths(configuration, object())  # type: ignore[arg-type]
    limit = load_limit_case(FIXTURES / "volatility_zero_limit.yaml")
    with pytest.raises(LimitOnlyConfigurationError, match="executable-domain rule"):
        compute_answer_paths(limit, valid)  # type: ignore[arg-type]


def test_leakage_weights_and_endpoints_do_not_mutate_inputs() -> None:
    productivity = np.array([[1, 0, 0, 1], [0, 1, 1, 0]], dtype=np.uint8)
    content = np.array([[2.0, 3.0, -5.0, 7.0], [-11.0, 13.0, 17.0, -19.0]])
    before_productivity = productivity.copy()
    before_content = content.copy()
    for leakage in (0.0, 0.3, 1.0):
        weights = leakage_weights(productivity, leakage)
        expected_weights = np.where(productivity == 1, 1.0, leakage)
        np.testing.assert_array_equal(weights, expected_weights)
        weighted = weight_content_signals(productivity, content, leakage)
        np.testing.assert_array_equal(weighted, expected_weights * content)
        assert not np.shares_memory(weighted, productivity)
        assert not np.shares_memory(weighted, content)
    np.testing.assert_array_equal(productivity, before_productivity)
    np.testing.assert_array_equal(content, before_content)


def test_accumulator_axis_recurrence_and_local_content_effect() -> None:
    weighted = np.array([[2.0, -3.0, 5.0, 7.0], [11.0, 13.0, -17.0, 19.0]])
    actual = accumulate_weighted_content(weighted)
    cumulative_rtol, cumulative_atol = _accumulation_tolerances(weighted)
    np.testing.assert_array_equal(actual[:, 0], weighted[:, 0])
    np.testing.assert_allclose(
        np.diff(actual, axis=1),
        weighted[:, 1:],
        rtol=cumulative_rtol,
        atol=cumulative_atol,
    )
    np.testing.assert_array_equal(actual, np.cumsum(weighted, axis=1))
    np.testing.assert_array_equal(
        accumulate_weighted_content(weighted[::-1]),
        actual[::-1],
    )
    changed = weighted.copy()
    changed[0, 2] += 23.0
    changed_result = accumulate_weighted_content(changed)
    np.testing.assert_array_equal(changed_result[1], actual[1])
    np.testing.assert_array_equal(changed_result[0, :2], actual[0, :2])
    np.testing.assert_array_equal(changed_result[0, 2:] - actual[0, 2:], 23.0)


@pytest.mark.parametrize(
    "productivity",
    [
        np.zeros((2, 4), dtype=np.uint8),
        np.ones((2, 4), dtype=np.uint8),
        np.array([[1, 0, 1, 0], [0, 1, 1, 0]], dtype=np.uint8),
        np.array([[0]], dtype=np.uint8),
    ],
)
def test_counts_and_effective_variance_paths(productivity: np.ndarray) -> None:
    counts = count_productive_steps(productivity)
    expected_counts = np.cumsum(productivity, axis=1, dtype=np.int64)
    np.testing.assert_array_equal(counts, expected_counts)
    assert counts.dtype == np.int64
    increments = np.diff(counts, axis=1, prepend=np.zeros((counts.shape[0], 1), dtype=np.int64))
    assert np.all((increments == 0) | (increments == 1))
    steps = np.arange(1, counts.shape[1] + 1)[np.newaxis, :]
    assert np.all(counts <= steps)
    for leakage in (0.0, 0.3, 1.0):
        effective = compute_effective_variance_steps(counts, leakage)
        expected = counts + leakage**2 * (steps - counts)
        np.testing.assert_allclose(effective, expected, rtol=0.0, atol=0.0)
        assert effective.dtype == np.float64
        assert np.all((effective >= 0.0) & (effective <= steps))
    np.testing.assert_array_equal(compute_effective_variance_steps(counts, 0.0), counts)
    np.testing.assert_array_equal(
        compute_effective_variance_steps(counts, 1.0),
        np.broadcast_to(steps, counts.shape),
    )


def test_stable_beliefs_actions_signed_zero_and_correctness() -> None:
    accumulators = np.array(
        [[-1e308, -2.0, -0.0, 0.0, 2.0, 1e308], [3.0, -4.0, 0.0, 5.0, -6.0, 7.0]],
        dtype=np.float64,
    )
    before = accumulators.copy()
    with np.errstate(all="raise"):
        beliefs = compute_answer_beliefs(accumulators, 1.0, 1.5)
    expected = expit((2.0 / 1.5**2) * accumulators)
    np.testing.assert_array_equal(beliefs, expected)
    assert np.all(np.isfinite(beliefs))
    assert np.all((beliefs >= 0.0) & (beliefs <= 1.0))
    assert beliefs[0, 2] == beliefs[0, 3] == 0.5
    assert np.all(np.diff(beliefs[0]) >= 0.0)
    symmetric = compute_answer_beliefs(np.array([[-2.0, 2.0]]), 1.0, 1.5)
    np.testing.assert_allclose(
        symmetric[0, 0],
        1.0 - symmetric[0, 1],
        rtol=8 * np.finfo(np.float64).eps,
        atol=8 * np.finfo(np.float64).eps,
    )
    actions = choose_actions(accumulators)
    np.testing.assert_array_equal(
        actions[0],
        np.array([0, 0, 0, 0, 1, 1], dtype=np.uint8),
    )
    answers = np.array([0, 1], dtype=np.uint8)
    correctness = action_correctness(actions, answers)
    np.testing.assert_array_equal(correctness, actions == answers[:, np.newaxis])
    assert correctness.dtype == np.bool_
    np.testing.assert_array_equal(accumulators, before)


def test_analytic_helpers_and_zero_denominator_convention() -> None:
    answers = np.array([0, 1], dtype=np.uint8)
    counts = np.array([[0, 1, 1, 2], [1, 1, 2, 3]], dtype=np.int64)
    steps = one_based_steps(4)
    signal_mean = 1.25
    signal_std = 1.75
    leakage = 0.3
    expected_effective = counts + leakage**2 * (steps - counts)
    expected_index = counts / np.sqrt(expected_effective)
    np.testing.assert_array_equal(
        leakage_law_mean(answers, counts, signal_mean),
        signal_mean * np.array([[-1.0], [1.0]]) * counts,
    )
    np.testing.assert_allclose(
        leakage_law_variance(counts, steps, leakage, signal_std),
        signal_std**2 * expected_effective,
        rtol=8 * np.finfo(np.float64).eps,
        atol=8 * np.finfo(np.float64).eps,
    )
    np.testing.assert_allclose(
        signal_to_noise_index(counts, expected_effective.astype(np.float64)),
        expected_index,
        rtol=8 * np.finfo(np.float64).eps,
        atol=8 * np.finfo(np.float64).eps,
    )
    np.testing.assert_array_equal(
        prior_averaged_conditional_accuracy(
            counts,
            steps,
            leakage,
            signal_mean,
            signal_std,
        ),
        ndtr((signal_mean / signal_std) * expected_index),
    )

    zero_counts = np.zeros((2, 3), dtype=np.int64)
    zero_effective = compute_effective_variance_steps(zero_counts, 0.0)
    with np.errstate(all="raise"):
        np.testing.assert_array_equal(signal_to_noise_index(zero_counts, zero_effective), 0.0)
        np.testing.assert_array_equal(
            prior_averaged_conditional_accuracy(
                zero_counts,
                one_based_steps(3),
                0.0,
                signal_mean,
                signal_std,
            ),
            0.5,
        )


@pytest.mark.parametrize(
    ("counts", "steps"),
    [
        (np.array([[-1]], dtype=np.int64), np.array([1], dtype=np.int64)),
        (np.array([[2]], dtype=np.int64), np.array([1], dtype=np.int64)),
        (np.array([[1, 0]], dtype=np.int64), np.array([1, 2], dtype=np.int64)),
        (np.array([[1.0]], dtype=np.float64), np.array([1], dtype=np.int64)),
        (np.array([[1]], dtype=np.int64), np.array([0], dtype=np.int64)),
        (np.array([[1]], dtype=np.int64), np.array([1.0], dtype=np.float64)),
    ],
)
def test_analytic_helpers_reject_invalid_count_step_pairs(
    counts: np.ndarray,
    steps: np.ndarray,
) -> None:
    with pytest.raises((TypeError, AnswerLayerValidationError)):
        leakage_law_variance(counts, steps, 0.3, 1.5)  # type: ignore[arg-type]

    if counts.dtype == np.int64:
        effective = np.zeros(counts.shape, dtype=np.float64)
        if np.any(counts > 0):
            with pytest.raises(AnswerLayerValidationError):
                signal_to_noise_index(counts, effective)


def test_perfect_filtering_tie_is_pathwise_not_fixed_answer_one_half() -> None:
    productivity = np.zeros((2, 3), dtype=np.uint8)
    content = np.array([[2.0, -3.0, 5.0], [-7.0, 11.0, -13.0]])
    weighted = weight_content_signals(productivity, content, 0.0)
    accumulators = accumulate_weighted_content(weighted)
    actions = choose_actions(accumulators)
    answers = np.array([CorrectAnswer.A, CorrectAnswer.B], dtype=np.uint8)
    correctness = action_correctness(actions, answers)
    np.testing.assert_array_equal(weighted, 0.0)
    np.testing.assert_array_equal(accumulators, 0.0)
    np.testing.assert_array_equal(actions, CorrectAnswer.B)
    np.testing.assert_array_equal(correctness[0], False)
    np.testing.assert_array_equal(correctness[1], True)
    assert correctness.mean() == 0.5


def test_common_paths_leakage_and_irrelevant_parameter_invariance(
    interior: ExecutableConfiguration,
) -> None:
    configuration = _runtime_case(interior, replications=3, horizon=4)
    observables = _controlled_observables()
    observable_snapshots = tuple(
        value.copy()
        for value in (
            observables.correct_answers,
            observables.productivity_indicators,
            observables.content_signals,
        )
    )
    by_leakage = {
        leakage: compute_answer_paths(
            replace(configuration, model=replace(configuration.model, leakage=leakage)),
            observables,
        )
        for leakage in (0.0, 0.3, 1.0)
    }
    np.testing.assert_array_equal(
        by_leakage[0.0].weighted_content_signals,
        observables.productivity_indicators * observables.content_signals,
    )
    null_cells = observables.productivity_indicators == 0
    np.testing.assert_array_equal(by_leakage[0.0].weighted_content_signals[null_cells], 0.0)
    np.testing.assert_array_equal(
        by_leakage[1.0].weighted_content_signals,
        observables.content_signals,
    )
    np.testing.assert_array_equal(
        by_leakage[1.0].leaky_accumulators,
        np.cumsum(observables.content_signals, axis=1),
    )
    for result in by_leakage.values():
        np.testing.assert_array_equal(result.productive_counts, by_leakage[0.0].productive_counts)

    changed_irrelevant = replace(
        configuration,
        model=replace(
            configuration.model,
            volatility=0.9,
            stationary_high_probability=0.35,
            productive_probability_low=0.1,
            productive_probability_high=0.9,
            conservatism=0.1,
            deliberation_cost=0.8,
        ),
    )
    _assert_answer_paths_equal(
        compute_answer_paths(configuration, observables),
        compute_answer_paths(changed_irrelevant, observables),
    )
    for actual, expected in zip(
        (
            observables.correct_answers,
            observables.productivity_indicators,
            observables.content_signals,
        ),
        observable_snapshots,
        strict=True,
    ):
        np.testing.assert_array_equal(actual, expected)


def test_signal_parameters_change_only_beliefs_and_analytic_targets(
    interior: ExecutableConfiguration,
) -> None:
    configuration = _runtime_case(interior, replications=3, horizon=4)
    changed = replace(
        configuration,
        model=replace(configuration.model, signal_mean=2.0, signal_std=0.75),
    )
    observables = _controlled_observables()
    baseline = compute_answer_paths(configuration, observables)
    changed_result = compute_answer_paths(changed, observables)
    for name in (
        "weighted_content_signals",
        "productive_counts",
        "effective_variance_steps",
        "leaky_accumulators",
        "chosen_actions",
    ):
        np.testing.assert_array_equal(getattr(baseline, name), getattr(changed_result, name))
    assert not np.array_equal(baseline.answer_beliefs, changed_result.answer_beliefs)
    counts = baseline.productive_counts
    steps = one_based_steps(configuration.runtime.horizon)
    assert not np.array_equal(
        prior_averaged_conditional_accuracy(
            counts,
            steps,
            configuration.model.leakage,
            configuration.model.signal_mean,
            configuration.model.signal_std,
        ),
        prior_averaged_conditional_accuracy(
            counts,
            steps,
            changed.model.leakage,
            changed.model.signal_mean,
            changed.model.signal_std,
        ),
    )


def test_integrated_phase_one_through_three(interior: ExecutableConfiguration) -> None:
    configuration = _runtime_case(interior, replications=100, horizon=8)
    children = np.random.SeedSequence(configuration.runtime.seed).spawn(4)
    latent = generate_latent_paths(configuration, rng=np.random.default_rng(children[0]))
    observables = generate_observable_paths(
        configuration,
        latent,
        answer_rng=np.random.default_rng(children[1]),
        productivity_rng=np.random.default_rng(children[2]),
        content_rng=np.random.default_rng(children[3]),
    )
    result = compute_answer_paths(configuration, observables)
    repeated = compute_answer_paths(configuration, observables)
    _assert_answer_paths_equal(result, repeated)
    cumulative_rtol, cumulative_atol = _accumulation_tolerances(result.weighted_content_signals)
    assert result.leaky_accumulators.shape == latent.shape == (100, 8)
    np.testing.assert_allclose(
        np.diff(result.leaky_accumulators, axis=1),
        result.weighted_content_signals[:, 1:],
        rtol=cumulative_rtol,
        atol=cumulative_atol,
    )

    def later_read_only_consumer(paths: AnswerPaths) -> tuple[np.ndarray, ...]:
        return tuple(getattr(paths, field.name) for field in fields(paths))

    rational_view = later_read_only_consumer(result)
    conservative_view = later_read_only_consumer(result)
    for field, first, second in zip(fields(result), rational_view, conservative_view, strict=True):
        assert first is getattr(result, field.name)
        assert second is first
        assert not first.flags.writeable


def test_seeded_controlled_leakage_law_moments(interior: ExecutableConfiguration) -> None:
    mean_check_count = len(MOMENT_CELLS)
    variance_check_count = len(MOMENT_CELLS)
    mean_delta = MOMENT_FAMILY_FAILURE_PROBABILITY / mean_check_count
    variance_delta = MOMENT_FAMILY_FAILURE_PROBABILITY / variance_check_count
    children = np.random.SeedSequence(MASTER_SEED).spawn(len(MOMENT_CELLS))
    for index, (answer, leakage, productivity_tuple) in enumerate(MOMENT_CELLS):
        productivity_row = np.array(productivity_tuple, dtype=np.uint8)
        productivity = np.broadcast_to(
            productivity_row,
            (MOMENT_REPLICATIONS, productivity_row.size),
        ).copy()
        sign = 1.0 if answer == CorrectAnswer.A else -1.0
        rng = np.random.default_rng(children[index])
        content = (
            productivity * interior.model.signal_mean * sign
            + interior.model.signal_std * rng.standard_normal(productivity.shape)
        )
        accumulators = accumulate_weighted_content(
            weight_content_signals(productivity, content, leakage)
        )[:, -1]
        productive_count = int(productivity_row.sum())
        step = productivity_row.size
        effective_steps = productive_count + leakage**2 * (step - productive_count)
        target_mean = interior.model.signal_mean * sign * productive_count
        target_variance = interior.model.signal_std**2 * effective_steps
        estimate_mean = float(accumulators.mean())
        estimate_variance = float(accumulators.var(ddof=1))

        mean_quantile = float(norm.ppf(1.0 - mean_delta / 2.0))
        mean_radius = sqrt(target_variance / MOMENT_REPLICATIONS) * mean_quantile
        mean_message = (
            f"family=leakage_law_mean, K={mean_check_count}, delta_i={mean_delta}, "
            f"answer={answer.name}, leakage={leakage}, step={step}, N={productive_count}, "
            f"n={MOMENT_REPLICATIONS}, target={target_mean}, estimate={estimate_mean}, "
            f"interval=[{target_mean - mean_radius}, {target_mean + mean_radius}], "
            f"master_seed={MASTER_SEED}, stream=content, spawn_key={(index,)}"
        )
        assert abs(estimate_mean - target_mean) <= mean_radius, mean_message

        degrees_of_freedom = MOMENT_REPLICATIONS - 1
        statistic = degrees_of_freedom * estimate_variance / target_variance
        lower = float(chi2.ppf(variance_delta / 2.0, degrees_of_freedom))
        upper = float(chi2.ppf(1.0 - variance_delta / 2.0, degrees_of_freedom))
        variance_message = (
            f"family=leakage_law_variance, K={variance_check_count}, "
            f"delta_i={variance_delta}, answer={answer.name}, leakage={leakage}, step={step}, "
            f"N={productive_count}, n={MOMENT_REPLICATIONS}, target={target_variance}, "
            f"estimate={estimate_variance}, chi_square_statistic={statistic}, "
            f"interval=[{lower}, {upper}], master_seed={MASTER_SEED}, stream=content, "
            f"spawn_key={(index,)}"
        )
        assert lower <= statistic <= upper, variance_message


def test_seeded_conditional_accuracy_family(interior: ExecutableConfiguration) -> None:
    check_count = len(ACCURACY_CELLS)
    per_check_delta = ACCURACY_FAMILY_FAILURE_PROBABILITY / check_count
    radius = sqrt(log(2.0 / per_check_delta) / (2.0 * ACCURACY_REPLICATIONS))
    assert radius < 0.02
    children = np.random.SeedSequence(MASTER_SEED + 1).spawn(check_count)
    answers = np.resize(
        np.array([CorrectAnswer.B, CorrectAnswer.A], dtype=np.uint8),
        ACCURACY_REPLICATIONS,
    )
    signs = np.where(answers == CorrectAnswer.A, 1.0, -1.0)[:, np.newaxis]
    for index, (leakage, productivity_tuple) in enumerate(ACCURACY_CELLS):
        productivity_row = np.array(productivity_tuple, dtype=np.uint8)
        productivity = np.broadcast_to(
            productivity_row,
            (ACCURACY_REPLICATIONS, productivity_row.size),
        ).copy()
        rng = np.random.default_rng(children[index])
        content = (
            productivity * interior.model.signal_mean * signs
            + interior.model.signal_std * rng.standard_normal(productivity.shape)
        )
        actions = choose_actions(
            accumulate_weighted_content(weight_content_signals(productivity, content, leakage))
        )
        estimate = float(action_correctness(actions, answers)[:, -1].mean())
        productive_count = int(productivity_row.sum())
        step = productivity_row.size
        counts = np.array([[productive_count]], dtype=np.int64)
        target = float(
            prior_averaged_conditional_accuracy(
                counts,
                np.array([step], dtype=np.int64),
                leakage,
                interior.model.signal_mean,
                interior.model.signal_std,
            )[0, 0]
        )
        message = (
            f"family=conditional_accuracy, K={check_count}, delta_i={per_check_delta}, "
            f"answer_design=balanced, leakage={leakage}, step={step}, N={productive_count}, "
            f"n={ACCURACY_REPLICATIONS}, target={target}, estimate={estimate}, radius={radius}, "
            f"master_seed={MASTER_SEED + 1}, stream=content, spawn_key={(index,)}"
        )
        assert abs(estimate - target) <= radius, message


def test_productive_and_null_step_signal_to_noise_changes() -> None:
    counts = np.array([[1, 1, 2, 2]], dtype=np.int64)
    effective = compute_effective_variance_steps(counts, 0.3)
    index = signal_to_noise_index(counts, effective)
    assert index[0, 2] > index[0, 1]
    assert index[0, 1] < index[0, 0]
    assert index[0, 3] < index[0, 2]
