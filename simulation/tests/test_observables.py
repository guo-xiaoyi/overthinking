from __future__ import annotations

import pickle
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import chi2, norm

from overthinking_sim import (
    CorrectAnswer,
    CorrectAnswerValidationError,
    LatentState,
    ObservablePaths,
    ObservableValidationError,
    answer_sign,
    answer_signs,
    content_means,
    generate_latent_paths,
    generate_observable_paths,
    load_executable_configuration,
    load_limit_case,
    productivity_probabilities,
    state_productivity_probability,
)

FIXTURES = Path(__file__).parent / "fixtures" / "parameters"


def _configuration(*, replications: int = 4, horizon: int = 5):
    configuration = load_executable_configuration(FIXTURES / "interior.yaml")
    return replace(
        configuration,
        runtime=replace(
            configuration.runtime,
            replications=replications,
            horizon=horizon,
        ),
    )


def _streams(seed: int = 8821) -> tuple[np.random.Generator, ...]:
    return tuple(np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(4))


def test_public_container_and_answer_encoding() -> None:
    assert CorrectAnswer.B == 0
    assert CorrectAnswer.A == 1
    assert answer_sign(CorrectAnswer.B) == -1.0
    assert answer_sign(CorrectAnswer.A) == 1.0
    assert [field.name for field in fields(ObservablePaths)] == [
        "correct_answers",
        "productivity_indicators",
        "content_signals",
    ]
    assert hasattr(ObservablePaths, "__slots__")
    with pytest.raises(AttributeError):
        ObservablePaths(
            np.array([0], dtype=np.uint8),
            np.array([[0]], dtype=np.uint8),
            np.array([[0.0]], dtype=np.float64),
        ).correct_answers = np.array([1], dtype=np.uint8)


@pytest.mark.parametrize("value", [True, -1, 2, 1.0, "A", object()])
def test_answer_sign_rejects_noncanonical_values(value: object) -> None:
    with pytest.raises(CorrectAnswerValidationError, match="correct_answer"):
        answer_sign(value)  # type: ignore[arg-type]


def test_deterministic_probability_sign_and_mean_mappings() -> None:
    configuration = _configuration(replications=2, horizon=3)
    model = configuration.model
    states = np.array(
        [[LatentState.LOW, LatentState.HIGH, LatentState.LOW], [1, 0, 1]],
        dtype=np.uint8,
    )
    expected_probabilities = np.array(
        [
            [model.productive_probability_low, model.productive_probability_high] * 1
            + [model.productive_probability_low],
            [
                model.productive_probability_high,
                model.productive_probability_low,
                model.productive_probability_high,
            ],
        ],
        dtype=np.float64,
    )
    assert state_productivity_probability(model, LatentState.LOW) == (
        model.productive_probability_low
    )
    assert state_productivity_probability(model, LatentState.HIGH) == (
        model.productive_probability_high
    )
    np.testing.assert_array_equal(productivity_probabilities(model, states), expected_probabilities)

    answers = np.array([CorrectAnswer.A, CorrectAnswer.B], dtype=np.uint8)
    productivity = np.array([[1, 0, 1], [1, 0, 0]], dtype=np.uint8)
    np.testing.assert_array_equal(answer_signs(answers), np.array([1.0, -1.0]))
    np.testing.assert_array_equal(
        content_means(model, answers, productivity),
        np.array([[model.signal_mean, 0.0, model.signal_mean], [-model.signal_mean, 0.0, 0.0]]),
    )


def test_batch_matches_named_stream_construction_and_is_immutable() -> None:
    configuration = _configuration(replications=7, horizon=4)
    latent = np.array(
        [[0, 1, 0, 1], [1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 1, 0]] * 2,
        dtype=np.uint8,
    )[:7]
    latent_before = latent.copy()
    _, answer_rng, productivity_rng, content_rng = _streams()
    result = generate_observable_paths(
        configuration,
        latent,
        answer_rng=answer_rng,
        productivity_rng=productivity_rng,
        content_rng=content_rng,
    )

    _, expected_answer_rng, expected_productivity_rng, expected_content_rng = _streams()
    expected_answers = expected_answer_rng.integers(0, 2, size=7, dtype=np.uint8)
    probabilities = productivity_probabilities(configuration.model, latent)
    expected_productivity = (expected_productivity_rng.random(latent.shape) < probabilities).astype(
        np.uint8
    )
    expected_means = content_means(configuration.model, expected_answers, expected_productivity)
    expected_content = expected_means + (
        configuration.model.signal_std * expected_content_rng.standard_normal(latent.shape)
    )

    np.testing.assert_array_equal(result.correct_answers, expected_answers)
    np.testing.assert_array_equal(result.productivity_indicators, expected_productivity)
    np.testing.assert_array_equal(result.content_signals, expected_content)
    np.testing.assert_array_equal(latent, latent_before)
    for values in (
        result.correct_answers,
        result.productivity_indicators,
        result.content_signals,
    ):
        assert values.flags.owndata
        assert not values.flags.writeable
        assert not np.shares_memory(values, latent)


def test_singleton_axes_and_reproducibility() -> None:
    configuration = _configuration(replications=1, horizon=1)
    first_streams = _streams(44)
    second_streams = _streams(44)
    first_latent = generate_latent_paths(configuration, rng=first_streams[0])
    second_latent = generate_latent_paths(configuration, rng=second_streams[0])
    first = generate_observable_paths(
        configuration,
        first_latent,
        answer_rng=first_streams[1],
        productivity_rng=first_streams[2],
        content_rng=first_streams[3],
    )
    second = generate_observable_paths(
        configuration,
        second_latent,
        answer_rng=second_streams[1],
        productivity_rng=second_streams[2],
        content_rng=second_streams[3],
    )
    assert first.correct_answers.shape == (1,)
    assert first.productivity_indicators.shape == (1, 1)
    assert first.content_signals.shape == (1, 1)
    for first_values, second_values in zip(
        (first.correct_answers, first.productivity_indicators, first.content_signals),
        (second.correct_answers, second.productivity_indicators, second.content_signals),
        strict=True,
    ):
        np.testing.assert_array_equal(first_values, second_values)


def test_invalid_batch_is_rejected_before_any_stream_advances() -> None:
    configuration = _configuration(replications=2, horizon=2)
    latent = np.zeros((2, 2), dtype=np.uint8)
    latent[0, 0] = 2
    _, answer_rng, productivity_rng, content_rng = _streams(55)
    before = tuple(
        pickle.dumps(stream.bit_generator.state)
        for stream in (answer_rng, productivity_rng, content_rng)
    )
    with pytest.raises(ObservableValidationError, match="latent_states"):
        generate_observable_paths(
            configuration,
            latent,
            answer_rng=answer_rng,
            productivity_rng=productivity_rng,
            content_rng=content_rng,
        )
    after = tuple(
        pickle.dumps(stream.bit_generator.state)
        for stream in (answer_rng, productivity_rng, content_rng)
    )
    assert before == after


def test_streams_must_be_distinct_and_limit_configuration_is_rejected() -> None:
    configuration = _configuration(replications=2, horizon=2)
    latent = np.zeros((2, 2), dtype=np.uint8)
    shared = np.random.default_rng(4)
    with pytest.raises(ObservableValidationError, match="distinct"):
        generate_observable_paths(
            configuration,
            latent,
            answer_rng=shared,
            productivity_rng=shared,
            content_rng=np.random.default_rng(5),
        )

    limit = load_limit_case(FIXTURES / "volatility_zero_limit.yaml")
    streams = _streams(57)
    with pytest.raises(ObservableValidationError, match="ExecutableConfiguration"):
        generate_observable_paths(
            limit,  # type: ignore[arg-type]
            np.zeros((limit.runtime.replications, limit.runtime.horizon), dtype=np.uint8),
            answer_rng=streams[1],
            productivity_rng=streams[2],
            content_rng=streams[3],
        )


def test_iid_endpoint_and_irrelevant_parameters_leave_observables_unchanged() -> None:
    endpoint = load_executable_configuration(FIXTURES / "volatility_one_iid.yaml")
    endpoint = replace(
        endpoint,
        runtime=replace(endpoint.runtime, replications=5, horizon=4),
    )
    first_streams = _streams(61)
    latent = generate_latent_paths(endpoint, rng=first_streams[0])
    first = generate_observable_paths(
        endpoint,
        latent,
        answer_rng=first_streams[1],
        productivity_rng=first_streams[2],
        content_rng=first_streams[3],
    )
    changed = replace(
        endpoint,
        model=replace(
            endpoint.model,
            leakage=0.91,
            conservatism=0.42,
            deliberation_cost=2.75,
        ),
    )
    second_streams = _streams(61)
    second = generate_observable_paths(
        changed,
        latent,
        answer_rng=second_streams[1],
        productivity_rng=second_streams[2],
        content_rng=second_streams[3],
    )
    for left, right in zip(
        (first.correct_answers, first.productivity_indicators, first.content_signals),
        (second.correct_answers, second.productivity_indicators, second.content_signals),
        strict=True,
    ):
        np.testing.assert_array_equal(left, right)


@pytest.mark.parametrize(
    "latent",
    [
        [[0, 1]],
        np.array([[False, True]], dtype=np.bool_),
        np.array([[0, 1]], dtype=np.int64),
        np.array([[0.0, 1.0]], dtype=np.float64),
        np.array([0, 1], dtype=np.uint8),
    ],
)
def test_invalid_latent_contracts(latent: object) -> None:
    configuration = _configuration(replications=1, horizon=2)
    streams = _streams(81)
    with pytest.raises(ObservableValidationError, match="latent_states"):
        generate_observable_paths(
            configuration,
            latent,  # type: ignore[arg-type]
            answer_rng=streams[1],
            productivity_rng=streams[2],
            content_rng=streams[3],
        )


def test_predeclared_observable_frequency_and_moment_family() -> None:
    """Canonical Phase 2 family: 11 checks, delta_family=1e-6, seed=910247."""

    replications = 30_000
    horizon = 6
    configuration = _configuration(replications=replications, horizon=horizon)
    latent = np.tile(np.array([[0, 1, 0, 1, 0, 1]], dtype=np.uint8), (replications, 1))
    streams = _streams(910247)
    result = generate_observable_paths(
        configuration,
        latent,
        answer_rng=streams[1],
        productivity_rng=streams[2],
        content_rng=streams[3],
    )
    family_size = 11
    delta_i = 1e-6 / family_size

    bernoulli_groups = [
        (result.correct_answers == CorrectAnswer.A, 0.5, "answer=A"),
        (
            result.productivity_indicators[latent == LatentState.LOW] == 1,
            configuration.model.productive_probability_low,
            "z=1|LOW",
        ),
        (
            result.productivity_indicators[latent == LatentState.HIGH] == 1,
            configuration.model.productive_probability_high,
            "z=1|HIGH",
        ),
    ]
    for samples, target, label in bernoulli_groups:
        count = samples.size
        estimate = float(np.mean(samples))
        radius = float(np.sqrt(np.log(2.0 / delta_i) / (2.0 * count)))
        assert abs(estimate - target) <= radius, (
            f"K={family_size}, delta_i={delta_i}, seed=910247, group={label}, "
            f"n={count}, target={target}, estimate={estimate}, radius={radius}"
        )

    signs = answer_signs(result.correct_answers)[:, np.newaxis]
    groups = [
        (
            (result.productivity_indicators == 1) & (signs == 1.0),
            configuration.model.signal_mean,
            "productive-A",
        ),
        (
            (result.productivity_indicators == 1) & (signs == -1.0),
            -configuration.model.signal_mean,
            "productive-B",
        ),
        ((result.productivity_indicators == 0) & (signs == 1.0), 0.0, "null-A"),
        ((result.productivity_indicators == 0) & (signs == -1.0), 0.0, "null-B"),
    ]
    for mask, target_mean, label in groups:
        samples = result.content_signals[mask]
        count = samples.size
        assert count >= 10_000
        estimate_mean = float(np.mean(samples))
        radius = float(
            configuration.model.signal_std / np.sqrt(count) * norm.ppf(1.0 - delta_i / 2.0)
        )
        assert abs(estimate_mean - target_mean) <= radius, (
            f"K={family_size}, delta_i={delta_i}, seed=910247, group={label}, "
            f"n={count}, target={target_mean}, estimate={estimate_mean}, radius={radius}"
        )
        statistic = (
            (count - 1) * float(np.var(samples, ddof=1)) / (configuration.model.signal_std**2)
        )
        interval = chi2.ppf([delta_i / 2.0, 1.0 - delta_i / 2.0], count - 1)
        assert interval[0] <= statistic <= interval[1], (
            f"K={family_size}, delta_i={delta_i}, seed=910247, group={label}, "
            f"n={count}, variance_statistic={statistic}, interval={interval}"
        )
