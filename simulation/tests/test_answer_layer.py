from __future__ import annotations

from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit, ndtr

from overthinking_sim import (
    AnswerLayerValidationError,
    AnswerPaths,
    CorrectAnswer,
    ObservablePaths,
    choose_actions,
    compute_accumulators,
    compute_accuracy_targets,
    compute_answer_confidence,
    compute_answer_paths,
    compute_effective_variance_multipliers,
    compute_leakage_weights,
    compute_productive_counts,
    compute_realized_correctness,
    compute_weighted_content,
    load_executable_configuration,
    load_limit_case,
)

FIXTURES = Path(__file__).parent / "fixtures" / "parameters"
ANSWER_FIELDS = [
    "leakage_weights",
    "weighted_content",
    "accumulators",
    "answer_confidence",
    "productive_counts",
    "effective_variance_multipliers",
    "accuracy_formula_applicable",
    "signal_to_noise",
    "conditional_accuracy_targets",
    "chosen_actions",
    "is_correct",
]


def _configuration(*, replications: int = 2, horizon: int = 4, leakage: float | None = None):
    configuration = load_executable_configuration(FIXTURES / "interior.yaml")
    model = configuration.model
    if leakage is not None:
        model = replace(model, leakage=leakage)
    return replace(
        configuration,
        model=model,
        runtime=replace(
            configuration.runtime,
            replications=replications,
            horizon=horizon,
        ),
    )


def _controlled_observables() -> ObservablePaths:
    return ObservablePaths(
        correct_answers=np.array([CorrectAnswer.A, CorrectAnswer.B], dtype=np.uint8),
        productivity_indicators=np.array([[1, 0, 1, 0], [0, 1, 0, 1]], dtype=np.uint8),
        content_signals=np.array(
            [[2.0, -1.0, -3.0, 4.0], [-2.0, -1.5, 2.0, 0.5]],
            dtype=np.float64,
        ),
    )


def test_answer_paths_has_exact_frozen_slotted_contract() -> None:
    assert [field.name for field in fields(AnswerPaths)] == ANSWER_FIELDS
    assert hasattr(AnswerPaths, "__slots__")


def test_controlled_paths_match_every_answer_layer_equation() -> None:
    configuration = _configuration()
    observables = _controlled_observables()
    original = tuple(
        array.copy()
        for array in (
            observables.correct_answers,
            observables.productivity_indicators,
            observables.content_signals,
        )
    )
    result = compute_answer_paths(configuration, observables)
    alpha = configuration.model.leakage

    expected_weights = np.where(observables.productivity_indicators == 1, 1.0, alpha)
    expected_weighted = expected_weights * observables.content_signals
    expected_accumulators = np.cumsum(expected_weighted, axis=1)
    expected_counts = np.cumsum(observables.productivity_indicators, axis=1, dtype=np.int64)
    steps = np.arange(1, 5, dtype=np.float64)[np.newaxis, :]
    expected_variance = expected_counts + alpha**2 * (steps - expected_counts)
    expected_confidence = expit(
        2.0
        * configuration.model.signal_mean
        / configuration.model.signal_std**2
        * expected_accumulators
    )
    expected_actions = (expected_accumulators > 0.0).astype(np.uint8)
    expected_correct = expected_actions == observables.correct_answers[:, np.newaxis]
    expected_snr = expected_counts / np.sqrt(expected_variance)
    expected_targets = ndtr(
        configuration.model.signal_mean / configuration.model.signal_std * expected_snr
    )

    np.testing.assert_array_equal(result.leakage_weights, expected_weights)
    np.testing.assert_array_equal(result.weighted_content, expected_weighted)
    np.testing.assert_array_equal(result.accumulators, expected_accumulators)
    np.testing.assert_array_equal(result.productive_counts, expected_counts)
    np.testing.assert_allclose(result.effective_variance_multipliers, expected_variance)
    np.testing.assert_allclose(result.answer_confidence, expected_confidence)
    np.testing.assert_array_equal(result.chosen_actions, expected_actions)
    np.testing.assert_array_equal(result.is_correct, expected_correct)
    np.testing.assert_array_equal(result.accuracy_formula_applicable, True)
    np.testing.assert_allclose(result.signal_to_noise, expected_snr)
    np.testing.assert_allclose(result.conditional_accuracy_targets, expected_targets)

    for field in ANSWER_FIELDS:
        values = getattr(result, field)
        assert values.shape == (2, 4)
        assert values.flags.owndata
        assert not values.flags.writeable
        for observable_values in original:
            assert not np.shares_memory(values, observable_values)
    for before, after in zip(
        original,
        (
            observables.correct_answers,
            observables.productivity_indicators,
            observables.content_signals,
        ),
        strict=True,
    ):
        np.testing.assert_array_equal(before, after)


def test_primitives_match_composed_result() -> None:
    configuration = _configuration()
    observables = _controlled_observables()
    result = compute_answer_paths(configuration, observables)
    weights = compute_leakage_weights(
        observables.productivity_indicators, leakage=configuration.model.leakage
    )
    weighted = compute_weighted_content(observables.content_signals, weights)
    accumulators = compute_accumulators(weighted)
    counts = compute_productive_counts(observables.productivity_indicators)
    variance = compute_effective_variance_multipliers(counts, leakage=configuration.model.leakage)
    confidence = compute_answer_confidence(
        accumulators,
        signal_mean=configuration.model.signal_mean,
        signal_std=configuration.model.signal_std,
    )
    actions = choose_actions(accumulators)
    correctness = compute_realized_correctness(actions, observables.correct_answers)
    applicable, snr, targets = compute_accuracy_targets(
        counts,
        variance,
        signal_mean=configuration.model.signal_mean,
        signal_std=configuration.model.signal_std,
    )
    for primitive, composed in (
        (weights, result.leakage_weights),
        (weighted, result.weighted_content),
        (accumulators, result.accumulators),
        (counts, result.productive_counts),
        (variance, result.effective_variance_multipliers),
        (confidence, result.answer_confidence),
        (actions, result.chosen_actions),
        (correctness, result.is_correct),
        (applicable, result.accuracy_formula_applicable),
        (snr, result.signal_to_noise),
        (targets, result.conditional_accuracy_targets),
    ):
        np.testing.assert_array_equal(primitive, composed)


def test_leakage_endpoints_and_zero_information_boundary() -> None:
    observables = ObservablePaths(
        correct_answers=np.array([CorrectAnswer.A, CorrectAnswer.B], dtype=np.uint8),
        productivity_indicators=np.array([[0, 0, 1], [0, 0, 1]], dtype=np.uint8),
        content_signals=np.array([[3.0, -2.0, 1.0], [3.0, -2.0, -1.0]], dtype=np.float64),
    )
    zero = compute_answer_paths(_configuration(replications=2, horizon=3, leakage=0.0), observables)
    np.testing.assert_array_equal(
        zero.leakage_weights, observables.productivity_indicators.astype(np.float64)
    )
    np.testing.assert_array_equal(zero.weighted_content[:, :2], 0.0)
    np.testing.assert_array_equal(zero.accumulators[:, :2], 0.0)
    np.testing.assert_array_equal(zero.answer_confidence[:, :2], 0.5)
    np.testing.assert_array_equal(zero.effective_variance_multipliers[:, :2], 0.0)
    np.testing.assert_array_equal(zero.accuracy_formula_applicable[:, :2], False)
    assert np.all(np.isnan(zero.signal_to_noise[:, :2]))
    assert np.all(np.isnan(zero.conditional_accuracy_targets[:, :2]))
    np.testing.assert_array_equal(zero.chosen_actions[:, :2], CorrectAnswer.B)
    np.testing.assert_array_equal(zero.is_correct[:, :2], [[False, False], [True, True]])

    one = compute_answer_paths(_configuration(replications=2, horizon=3, leakage=1.0), observables)
    np.testing.assert_array_equal(one.leakage_weights, 1.0)
    np.testing.assert_array_equal(one.weighted_content, observables.content_signals)
    np.testing.assert_array_equal(
        one.effective_variance_multipliers,
        np.tile(np.arange(1, 4, dtype=np.float64), (2, 1)),
    )
    np.testing.assert_array_equal(one.accuracy_formula_applicable, True)


def test_sign_rule_handles_signed_zero_and_correctness_broadcast() -> None:
    accumulators = np.array([[-1.0, -0.0, 0.0, 1.0], [1.0, 0.0, -0.0, -1.0]], dtype=np.float64)
    actions = choose_actions(accumulators)
    np.testing.assert_array_equal(actions, [[0, 0, 0, 1], [1, 0, 0, 0]])
    answers = np.array([CorrectAnswer.A, CorrectAnswer.B], dtype=np.uint8)
    np.testing.assert_array_equal(
        compute_realized_correctness(actions, answers),
        [[False, False, False, True], [False, True, True, True]],
    )


def test_confidence_is_stable_symmetric_and_monotone() -> None:
    accumulators = np.array(
        [[-np.finfo(np.float64).max, -2.0, 0.0, 2.0, np.finfo(np.float64).max]],
        dtype=np.float64,
    )
    with np.errstate(over="raise", invalid="raise"):
        confidence = compute_answer_confidence(
            accumulators,
            signal_mean=1.0,
            signal_std=1.5,
        )
    assert confidence[0, 0] == 0.0
    assert confidence[0, 2] == 0.5
    assert confidence[0, -1] == 1.0
    assert np.all(np.diff(confidence, axis=1) >= 0.0)
    assert confidence[0, 1] == pytest.approx(1.0 - confidence[0, 3])


def test_counts_do_not_overflow_uint8() -> None:
    productivity = np.ones((1, 300), dtype=np.uint8)
    counts = compute_productive_counts(productivity)
    assert counts.dtype == np.int64
    assert counts[0, -1] == 300


@pytest.mark.parametrize(("replications", "horizon"), [(1, 1), (1, 3), (3, 1)])
def test_composed_result_retains_singleton_axes(replications: int, horizon: int) -> None:
    configuration = _configuration(replications=replications, horizon=horizon)
    observables = ObservablePaths(
        correct_answers=np.zeros(replications, dtype=np.uint8),
        productivity_indicators=np.zeros((replications, horizon), dtype=np.uint8),
        content_signals=np.zeros((replications, horizon), dtype=np.float64),
    )
    result = compute_answer_paths(configuration, observables)
    for field in ANSWER_FIELDS:
        assert getattr(result, field).shape == (replications, horizon)


def test_accuracy_domain_handles_null_prefix_without_warnings() -> None:
    counts = np.array([[0, 1, 1]], dtype=np.int64)
    variance = np.array([[0.0, 1.0, 1.0]], dtype=np.float64)
    with np.errstate(divide="raise", invalid="raise"):
        applicable, snr, targets = compute_accuracy_targets(
            counts, variance, signal_mean=1.0, signal_std=2.0
        )
    np.testing.assert_array_equal(applicable, [[False, True, True]])
    assert np.isnan(snr[0, 0]) and np.isnan(targets[0, 0])
    np.testing.assert_allclose(snr[0, 1:], 1.0)
    np.testing.assert_allclose(targets[0, 1:], ndtr(0.5))


@pytest.mark.parametrize("leakage", [True, -0.1, 1.1, np.nan, np.inf, "0.3"])
def test_leakage_primitive_rejects_invalid_values(leakage: object) -> None:
    productivity = np.zeros((1, 1), dtype=np.uint8)
    before = productivity.copy()
    with pytest.raises(AnswerLayerValidationError, match="leakage"):
        compute_leakage_weights(productivity, leakage=leakage)  # type: ignore[arg-type]
    np.testing.assert_array_equal(productivity, before)


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("correct_answers", np.array([1, 0], dtype=np.int64)),
        ("correct_answers", np.array([[1], [0]], dtype=np.uint8)),
        ("productivity_indicators", np.zeros((2, 4), dtype=np.bool_)),
        ("productivity_indicators", np.full((2, 4), 2, dtype=np.uint8)),
        ("content_signals", np.zeros((2, 4), dtype=np.float32)),
        ("content_signals", np.full((2, 4), np.nan, dtype=np.float64)),
    ],
)
def test_composed_api_rejects_invalid_observable_fields(
    field: str, replacement: np.ndarray
) -> None:
    configuration = _configuration()
    observables = _controlled_observables()
    invalid = replace(observables, **{field: replacement})
    before = replacement.copy()
    with pytest.raises(AnswerLayerValidationError, match=field):
        compute_answer_paths(configuration, invalid)
    np.testing.assert_array_equal(replacement, before)


def test_composed_api_rejects_wrong_objects_shapes_and_limit() -> None:
    configuration = _configuration()
    observables = _controlled_observables()
    with pytest.raises(AnswerLayerValidationError, match="configuration"):
        compute_answer_paths(object(), observables)  # type: ignore[arg-type]
    with pytest.raises(AnswerLayerValidationError, match="observables"):
        compute_answer_paths(configuration, object())  # type: ignore[arg-type]
    with pytest.raises(AnswerLayerValidationError, match="content_signals"):
        compute_answer_paths(
            configuration,
            replace(observables, content_signals=np.zeros((2, 3), dtype=np.float64)),
        )
    limit = load_limit_case(FIXTURES / "volatility_zero_limit.yaml")
    with pytest.raises(AnswerLayerValidationError, match="ExecutableConfiguration"):
        compute_answer_paths(limit, observables)  # type: ignore[arg-type]


def test_repeated_calls_are_deterministic_and_common_paths_are_reusable() -> None:
    observables = _controlled_observables()
    first = compute_answer_paths(_configuration(leakage=0.0), observables)
    repeated = compute_answer_paths(_configuration(leakage=0.0), observables)
    other = compute_answer_paths(_configuration(leakage=1.0), observables)
    for field in ANSWER_FIELDS:
        left = getattr(first, field)
        right = getattr(repeated, field)
        np.testing.assert_array_equal(left, right)
    np.testing.assert_array_equal(first.productive_counts, other.productive_counts)
    assert first.accumulators is not other.accumulators
    np.testing.assert_array_equal(
        observables.content_signals,
        _controlled_observables().content_signals,
    )
