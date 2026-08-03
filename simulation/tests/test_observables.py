"""Phase 2 tests for aligned, reusable observable paths."""

from __future__ import annotations

import inspect
from dataclasses import fields, is_dataclass, replace
from math import log, sqrt
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import chi2, norm

import overthinking_sim.observables as observable_module
from overthinking_sim import (
    CONTENT_SIGNAL_DTYPE,
    CORRECT_ANSWER_DTYPE,
    PRODUCTIVITY_DTYPE,
    AnswerValidationError,
    CorrectAnswer,
    ObservablePaths,
    ObservableValidationError,
    answer_sign,
    answer_signs,
    content_means,
    generate_latent_paths,
    generate_observable_paths,
    productivity_probabilities,
    state_productivity_probability,
)
from overthinking_sim.parameters import (
    ExecutableConfiguration,
    LimitOnlyConfigurationError,
    load_executable_configuration,
    load_limit_case,
)
from overthinking_sim.process import LatentState, LatentStateValidationError

FIXTURES = Path(__file__).parent / "fixtures" / "parameters"
MASTER_SEED = 20260803
STREAM_INDEX = {
    "latent_state": 0,
    "correct_answer": 1,
    "productivity": 2,
    "content": 3,
}
FAMILY_FAILURE_PROBABILITY = 1e-6
STOCHASTIC_ASSERTION_COUNT = 26
PER_ASSERTION_FAILURE_PROBABILITY = FAMILY_FAILURE_PROBABILITY / STOCHASTIC_ASSERTION_COUNT
MINIMUM_CONDITIONAL_COUNT = 1_000


@pytest.fixture
def interior() -> ExecutableConfiguration:
    return load_executable_configuration(FIXTURES / "interior.yaml")


@pytest.fixture
def iid() -> ExecutableConfiguration:
    return load_executable_configuration(FIXTURES / "volatility_one_iid.yaml")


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


def _streams(
    seed: int = MASTER_SEED,
) -> dict[str, np.random.Generator]:
    children = np.random.SeedSequence(seed).spawn(len(STREAM_INDEX))
    return {name: np.random.default_rng(children[index]) for name, index in STREAM_INDEX.items()}


def _generate(
    configuration: ExecutableConfiguration,
    latent_states: np.ndarray,
    *,
    seed: int = MASTER_SEED,
) -> ObservablePaths:
    streams = _streams(seed)
    return generate_observable_paths(
        configuration,
        latent_states,
        answer_rng=streams["correct_answer"],
        productivity_rng=streams["productivity"],
        content_rng=streams["content"],
    )


def _assert_batch_equal(first: ObservablePaths, second: ObservablePaths) -> None:
    np.testing.assert_array_equal(first.correct_answers, second.correct_answers)
    np.testing.assert_array_equal(first.productivity_indicators, second.productivity_indicators)
    np.testing.assert_array_equal(first.content_signals, second.content_signals)


def _hoeffding_radius(sample_count: int) -> float:
    return sqrt(log(2.0 / PER_ASSERTION_FAILURE_PROBABILITY) / (2.0 * sample_count))


def _assert_frequency(
    *, check: str, estimate: float, target: float, sample_count: int, stream: str
) -> None:
    radius = _hoeffding_radius(sample_count)
    message = (
        f"check={check}, K={STOCHASTIC_ASSERTION_COUNT}, "
        f"delta_i={PER_ASSERTION_FAILURE_PROBABILITY}, n={sample_count}, "
        f"target={target:.10f}, estimate={estimate:.10f}, "
        f"interval=[{target - radius:.10f}, {target + radius:.10f}], "
        f"master_seed={MASTER_SEED}, stream={stream}, "
        f"spawn_key={(STREAM_INDEX[stream],)}"
    )
    assert radius < min(target, 1.0 - target), f"insufficiently powered: {message}"
    assert abs(estimate - target) <= radius, message


def _assert_content_moments(
    *,
    check: str,
    values: np.ndarray,
    target_mean: float,
    target_std: float,
) -> None:
    sample_count = values.size
    assert sample_count >= MINIMUM_CONDITIONAL_COUNT, (
        f"check={check}, n={sample_count}, minimum={MINIMUM_CONDITIONAL_COUNT}, "
        f"master_seed={MASTER_SEED}, stream=content, "
        f"spawn_key={(STREAM_INDEX['content'],)}"
    )
    quantile = float(norm.ppf(1.0 - PER_ASSERTION_FAILURE_PROBABILITY / 2.0))
    mean_radius = target_std * quantile / sqrt(sample_count)
    estimated_mean = float(values.mean())
    mean_message = (
        f"check={check}_mean, K={STOCHASTIC_ASSERTION_COUNT}, "
        f"delta_i={PER_ASSERTION_FAILURE_PROBABILITY}, n={sample_count}, "
        f"target={target_mean:.10f}, estimate={estimated_mean:.10f}, "
        f"interval=[{target_mean - mean_radius:.10f}, "
        f"{target_mean + mean_radius:.10f}], master_seed={MASTER_SEED}, "
        f"stream=content, spawn_key={(STREAM_INDEX['content'],)}"
    )
    assert abs(estimated_mean - target_mean) <= mean_radius, mean_message

    degrees_of_freedom = sample_count - 1
    statistic = degrees_of_freedom * float(values.var(ddof=1)) / target_std**2
    lower = float(chi2.ppf(PER_ASSERTION_FAILURE_PROBABILITY / 2.0, degrees_of_freedom))
    upper = float(chi2.ppf(1.0 - PER_ASSERTION_FAILURE_PROBABILITY / 2.0, degrees_of_freedom))
    variance_message = (
        f"check={check}_variance, K={STOCHASTIC_ASSERTION_COUNT}, "
        f"delta_i={PER_ASSERTION_FAILURE_PROBABILITY}, n={sample_count}, "
        f"target={target_std**2:.10f}, estimate={float(values.var(ddof=1)):.10f}, "
        f"chi_square_statistic={statistic:.10f}, interval=[{lower:.10f}, {upper:.10f}], "
        f"master_seed={MASTER_SEED}, stream=content, "
        f"spawn_key={(STREAM_INDEX['content'],)}"
    )
    assert lower <= statistic <= upper, variance_message


def test_public_contract_exports_and_annotations() -> None:
    assert CorrectAnswer.B.value == 0
    assert CorrectAnswer.A.value == 1
    assert np.dtype(np.uint8) == CORRECT_ANSWER_DTYPE
    assert np.dtype(np.uint8) == PRODUCTIVITY_DTYPE
    assert np.dtype(np.float64) == CONTENT_SIGNAL_DTYPE
    assert is_dataclass(ObservablePaths)
    assert ObservablePaths.__dataclass_params__.frozen
    assert hasattr(ObservablePaths, "__slots__")
    assert tuple(field.name for field in fields(ObservablePaths)) == (
        "correct_answers",
        "productivity_indicators",
        "content_signals",
    )
    signature = inspect.signature(generate_observable_paths)
    assert tuple(signature.parameters) == (
        "configuration",
        "latent_states",
        "answer_rng",
        "productivity_rng",
        "content_rng",
    )
    for name in ("answer_rng", "productivity_rng", "content_rng"):
        assert signature.parameters[name].kind.name == "KEYWORD_ONLY"
    assert signature.return_annotation != inspect.Signature.empty


@pytest.mark.parametrize(
    ("answer", "expected"),
    [(CorrectAnswer.B, -1.0), (CorrectAnswer.A, 1.0), (np.int64(0), -1.0), (1, 1.0)],
)
def test_scalar_answer_sign(answer: object, expected: float) -> None:
    assert answer_sign(answer) == expected  # type: ignore[arg-type]


@pytest.mark.parametrize("answer", [-1, 2, True, False, 0.0, 1.0, "A", None, object()])
def test_invalid_scalar_answer_is_rejected(answer: object) -> None:
    with pytest.raises(AnswerValidationError, match="CorrectAnswer.B.*CorrectAnswer.A"):
        answer_sign(answer)  # type: ignore[arg-type]


def test_vectorized_answer_signs_preserve_order_and_validate() -> None:
    answers = np.array([0, 1, 1, 0], dtype=np.uint8)
    signs = answer_signs(answers)
    np.testing.assert_array_equal(signs, [-1.0, 1.0, 1.0, -1.0])
    assert signs.dtype == np.float64
    for invalid in (
        [0, 1],
        np.array([0, 1], dtype=bool),
        np.array([0, 1], dtype=np.int64),
        np.array([0.0, 1.0]),
        np.array([[0, 1]], dtype=np.uint8),
        np.array([0, 2], dtype=np.uint8),
    ):
        with pytest.raises((TypeError, AnswerValidationError)):
            answer_signs(invalid)  # type: ignore[arg-type]


def test_state_probability_scalar_and_array_mappings(
    interior: ExecutableConfiguration,
) -> None:
    model = interior.model
    assert state_productivity_probability(model, LatentState.LOW) == (
        model.productive_probability_low
    )
    assert state_productivity_probability(model, LatentState.HIGH) == (
        model.productive_probability_high
    )
    states = np.array([[0, 1, 0], [1, 1, 0]], dtype=np.uint8)
    before = states.copy()
    probabilities = productivity_probabilities(model, states)
    expected = np.array(
        [
            [
                model.productive_probability_low,
                model.productive_probability_high,
                model.productive_probability_low,
            ],
            [
                model.productive_probability_high,
                model.productive_probability_high,
                model.productive_probability_low,
            ],
        ]
    )
    np.testing.assert_array_equal(probabilities, expected)
    np.testing.assert_array_equal(states, before)
    assert probabilities.dtype == np.float64
    assert np.all(np.isfinite(probabilities))
    assert np.all((probabilities > 0.0) & (probabilities < 1.0))

    changed = replace(
        model,
        volatility=0.9,
        stationary_high_probability=0.35,
        signal_mean=8.0,
        signal_std=0.25,
        deliberation_cost=0.5,
        leakage=0.99,
        conservatism=0.01,
    )
    np.testing.assert_array_equal(productivity_probabilities(changed, states), probabilities)


@pytest.mark.parametrize("state", [-1, 2, True, 0.0, "LOW", object()])
def test_invalid_scalar_productivity_state_is_rejected(
    interior: ExecutableConfiguration, state: object
) -> None:
    with pytest.raises(LatentStateValidationError, match="LatentState.LOW.*LatentState.HIGH"):
        state_productivity_probability(interior.model, state)  # type: ignore[arg-type]


def test_content_mean_mapping_all_cases_and_broadcasting(
    interior: ExecutableConfiguration,
) -> None:
    answers = np.array([1, 0, 1, 0], dtype=np.uint8)
    productivity = np.array([[1, 0, 1], [1, 0, 0], [0, 1, 0], [0, 1, 1]], dtype=np.uint8)
    expected = np.array([[1.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, -1.0]])
    means = content_means(interior.model, answers, productivity)
    np.testing.assert_array_equal(means, expected * interior.model.signal_mean)
    assert means.shape == productivity.shape
    assert means.dtype == np.float64

    irrelevant_changes = replace(
        interior.model,
        volatility=0.9,
        stationary_high_probability=0.35,
        productive_probability_low=0.1,
        productive_probability_high=0.9,
        signal_std=0.25,
        deliberation_cost=0.5,
        leakage=0.99,
        conservatism=0.01,
    )
    np.testing.assert_array_equal(content_means(irrelevant_changes, answers, productivity), means)


@pytest.mark.parametrize(
    ("answers", "productivity"),
    [
        (np.array([0, 1], dtype=np.uint8), np.array([[0, 1]], dtype=np.uint8)),
        (np.array([0, 1], dtype=np.uint8), np.array([0, 1], dtype=np.uint8)),
        (np.array([0, 2], dtype=np.uint8), np.zeros((2, 2), dtype=np.uint8)),
        (np.array([0, 1], dtype=np.uint8), np.array([[0, 2], [1, 0]], dtype=np.uint8)),
    ],
)
def test_content_mean_rejects_malformed_inputs(
    interior: ExecutableConfiguration, answers: np.ndarray, productivity: np.ndarray
) -> None:
    with pytest.raises((AnswerValidationError, ObservableValidationError)):
        content_means(interior.model, answers, productivity)


@pytest.mark.parametrize(("replications", "horizon"), [(1, 1), (7, 1), (1, 5), (7, 5)])
def test_generated_batch_shape_dtype_values_ownership_and_nonmutation(
    interior: ExecutableConfiguration, replications: int, horizon: int
) -> None:
    configuration = _runtime_case(interior, replications=replications, horizon=horizon)
    latent = np.resize(
        np.array([[0, 1], [1, 0]], dtype=np.uint8),
        (replications, horizon),
    )
    latent_before = latent.copy()
    batch = _generate(configuration, latent)
    assert batch.correct_answers.shape == (replications,)
    assert batch.productivity_indicators.shape == (replications, horizon)
    assert batch.content_signals.shape == (replications, horizon)
    assert batch.correct_answers.dtype == np.uint8
    assert batch.productivity_indicators.dtype == np.uint8
    assert batch.content_signals.dtype == np.float64
    assert set(np.unique(batch.correct_answers)).issubset({0, 1})
    assert set(np.unique(batch.productivity_indicators)).issubset({0, 1})
    assert np.all(np.isfinite(batch.content_signals))
    assert batch.correct_answers.flags.owndata
    assert batch.productivity_indicators.flags.owndata
    assert batch.content_signals.flags.owndata
    for output in (
        batch.correct_answers,
        batch.productivity_indicators,
        batch.content_signals,
    ):
        assert not np.shares_memory(output, latent)
    np.testing.assert_array_equal(latent, latent_before)
    assert configuration == _runtime_case(interior, replications=replications, horizon=horizon)


def _assert_streams_unadvanced_after_error(call: object) -> None:
    actual = [np.random.default_rng(seed) for seed in (11, 12, 13)]
    reference = [np.random.default_rng(seed) for seed in (11, 12, 13)]
    with pytest.raises((TypeError, ValueError)):
        call(actual)  # type: ignore[operator]
    assert [stream.random() for stream in actual] == [stream.random() for stream in reference]


@pytest.mark.parametrize(
    "latent_factory",
    [
        lambda shape: [[0] * shape[1] for _ in range(shape[0])],
        lambda shape: np.zeros(shape[1], dtype=np.uint8),
        lambda shape: np.zeros((shape[0] + 1, shape[1]), dtype=np.uint8),
        lambda shape: np.zeros((shape[0], shape[1] + 1), dtype=np.uint8),
        lambda shape: np.zeros(shape, dtype=bool),
        lambda shape: np.zeros(shape, dtype=np.int64),
        lambda shape: np.zeros(shape, dtype=np.float64),
        lambda shape: np.full(shape, 2, dtype=np.uint8),
    ],
)
def test_invalid_latent_inputs_are_rejected_before_any_draw(
    interior: ExecutableConfiguration, latent_factory: object
) -> None:
    shape = (interior.runtime.replications, interior.runtime.horizon)
    invalid = latent_factory(shape)  # type: ignore[operator]

    def call(streams: list[np.random.Generator]) -> None:
        generate_observable_paths(
            interior,
            invalid,  # type: ignore[arg-type]
            answer_rng=streams[0],
            productivity_rng=streams[1],
            content_rng=streams[2],
        )

    _assert_streams_unadvanced_after_error(call)


def test_invalid_configuration_and_limit_are_rejected_before_draws(
    interior: ExecutableConfiguration,
) -> None:
    latent = np.zeros((interior.runtime.replications, interior.runtime.horizon), dtype=np.uint8)

    def bad_type(streams: list[np.random.Generator]) -> None:
        generate_observable_paths(
            object(),  # type: ignore[arg-type]
            latent,
            answer_rng=streams[0],
            productivity_rng=streams[1],
            content_rng=streams[2],
        )

    _assert_streams_unadvanced_after_error(bad_type)

    limit = load_limit_case(FIXTURES / "volatility_zero_limit.yaml")

    def limit_case(streams: list[np.random.Generator]) -> None:
        generate_observable_paths(
            limit,  # type: ignore[arg-type]
            latent,
            answer_rng=streams[0],
            productivity_rng=streams[1],
            content_rng=streams[2],
        )

    actual = [np.random.default_rng(seed) for seed in (11, 12, 13)]
    reference = [np.random.default_rng(seed) for seed in (11, 12, 13)]
    with pytest.raises(LimitOnlyConfigurationError, match="executable-domain rule"):
        limit_case(actual)
    assert [stream.random() for stream in actual] == [stream.random() for stream in reference]


@pytest.mark.parametrize("bad_index", [0, 1, 2])
def test_invalid_rng_is_rejected_before_any_draw(
    interior: ExecutableConfiguration, bad_index: int
) -> None:
    latent = np.zeros((interior.runtime.replications, interior.runtime.horizon), dtype=np.uint8)

    def call(streams: list[np.random.Generator]) -> None:
        arguments: list[object] = list(streams)
        arguments[bad_index] = object()
        generate_observable_paths(
            interior,
            latent,
            answer_rng=arguments[0],  # type: ignore[arg-type]
            productivity_rng=arguments[1],  # type: ignore[arg-type]
            content_rng=arguments[2],  # type: ignore[arg-type]
        )

    _assert_streams_unadvanced_after_error(call)


@pytest.mark.parametrize("duplicate", [(0, 0, 2), (0, 1, 1), (0, 0, 0)])
def test_duplicate_rng_is_rejected_before_any_draw(
    interior: ExecutableConfiguration, duplicate: tuple[int, int, int]
) -> None:
    latent = np.zeros((interior.runtime.replications, interior.runtime.horizon), dtype=np.uint8)
    streams = [np.random.default_rng(seed) for seed in (21, 22, 23)]
    references = [np.random.default_rng(seed) for seed in (21, 22, 23)]
    with pytest.raises(ObservableValidationError, match="three distinct"):
        generate_observable_paths(
            interior,
            latent,
            answer_rng=streams[duplicate[0]],
            productivity_rng=streams[duplicate[1]],
            content_rng=streams[duplicate[2]],
        )
    assert [stream.random() for stream in streams] == [stream.random() for stream in references]


def test_exact_numpy_draw_construction(interior: ExecutableConfiguration) -> None:
    configuration = _runtime_case(interior, replications=8, horizon=5)
    latent = np.resize(np.array([[0, 1, 1, 0]], dtype=np.uint8), (8, 5))
    actual_streams = _streams()
    reference_streams = _streams()
    batch = generate_observable_paths(
        configuration,
        latent,
        answer_rng=actual_streams["correct_answer"],
        productivity_rng=actual_streams["productivity"],
        content_rng=actual_streams["content"],
    )
    expected_answers = reference_streams["correct_answer"].integers(
        0, 2, size=configuration.runtime.replications, dtype=np.uint8
    )
    probabilities = productivity_probabilities(configuration.model, latent)
    expected_productivity = (
        reference_streams["productivity"].random(latent.shape) < probabilities
    ).astype(np.uint8)
    expected_means = content_means(configuration.model, expected_answers, expected_productivity)
    expected_content = expected_means + configuration.model.signal_std * (
        reference_streams["content"].standard_normal(latent.shape)
    )
    np.testing.assert_array_equal(batch.correct_answers, expected_answers)
    np.testing.assert_array_equal(batch.productivity_indicators, expected_productivity)
    np.testing.assert_array_equal(batch.content_signals, expected_content)


def test_answer_draw_is_invariant_to_paths_horizon_and_model_parameters(
    interior: ExecutableConfiguration,
) -> None:
    short = _runtime_case(interior, replications=40, horizon=3)
    long = replace(
        _runtime_case(interior, replications=40, horizon=9),
        model=replace(
            interior.model,
            volatility=0.9,
            stationary_high_probability=0.35,
            productive_probability_low=0.1,
            productive_probability_high=0.9,
            signal_mean=3.0,
            signal_std=0.5,
            deliberation_cost=0.4,
            leakage=0.95,
            conservatism=0.1,
        ),
    )
    short_latent = np.zeros((40, 3), dtype=np.uint8)
    long_latent = np.ones((40, 9), dtype=np.uint8)
    np.testing.assert_array_equal(
        _generate(short, short_latent).correct_answers,
        _generate(long, long_latent).correct_answers,
    )


def test_reproducibility_reuse_and_stream_isolation(
    interior: ExecutableConfiguration,
) -> None:
    configuration = _runtime_case(interior, replications=50, horizon=12)
    latent = np.resize(np.array([[0, 1, 1, 0]], dtype=np.uint8), (50, 12))
    _assert_batch_equal(_generate(configuration, latent), _generate(configuration, latent))

    reused = _streams()
    first = generate_observable_paths(
        configuration,
        latent,
        answer_rng=reused["correct_answer"],
        productivity_rng=reused["productivity"],
        content_rng=reused["content"],
    )
    second = generate_observable_paths(
        configuration,
        latent,
        answer_rng=reused["correct_answer"],
        productivity_rng=reused["productivity"],
        content_rng=reused["content"],
    )
    assert not np.array_equal(first.correct_answers, second.correct_answers)
    assert not np.array_equal(first.productivity_indicators, second.productivity_indicators)
    assert not np.array_equal(first.content_signals, second.content_signals)

    baseline = _generate(configuration, latent)
    content_changed = _generate(configuration, latent, seed=MASTER_SEED + 1)
    custom = _streams()
    different_content = np.random.default_rng(7781)
    isolated_content = generate_observable_paths(
        configuration,
        latent,
        answer_rng=custom["correct_answer"],
        productivity_rng=custom["productivity"],
        content_rng=different_content,
    )
    np.testing.assert_array_equal(baseline.correct_answers, isolated_content.correct_answers)
    np.testing.assert_array_equal(
        baseline.productivity_indicators,
        isolated_content.productivity_indicators,
    )
    assert not np.array_equal(baseline.content_signals, isolated_content.content_signals)
    assert not np.array_equal(baseline.correct_answers, content_changed.correct_answers)

    streams = _streams()
    changed_productivity = generate_observable_paths(
        configuration,
        latent,
        answer_rng=streams["correct_answer"],
        productivity_rng=np.random.default_rng(7782),
        content_rng=streams["content"],
    )
    np.testing.assert_array_equal(baseline.correct_answers, changed_productivity.correct_answers)
    baseline_means = content_means(
        configuration.model,
        baseline.correct_answers,
        baseline.productivity_indicators,
    )
    changed_means = content_means(
        configuration.model,
        changed_productivity.correct_answers,
        changed_productivity.productivity_indicators,
    )
    np.testing.assert_allclose(
        (baseline.content_signals - baseline_means) / configuration.model.signal_std,
        (changed_productivity.content_signals - changed_means) / configuration.model.signal_std,
        rtol=0.0,
        atol=5e-16,
    )

    streams = _streams()
    changed_answer = generate_observable_paths(
        configuration,
        latent,
        answer_rng=np.random.default_rng(7783),
        productivity_rng=streams["productivity"],
        content_rng=streams["content"],
    )
    np.testing.assert_array_equal(
        baseline.productivity_indicators,
        changed_answer.productivity_indicators,
    )
    changed_answer_means = content_means(
        configuration.model,
        changed_answer.correct_answers,
        changed_answer.productivity_indicators,
    )
    null_cells = baseline.productivity_indicators == 0
    np.testing.assert_array_equal(
        baseline.content_signals[null_cells],
        changed_answer.content_signals[null_cells],
    )
    np.testing.assert_allclose(
        (baseline.content_signals - baseline_means) / configuration.model.signal_std,
        (changed_answer.content_signals - changed_answer_means) / configuration.model.signal_std,
        rtol=0.0,
        atol=5e-16,
    )


def test_irrelevant_parameters_and_common_path_reuse(
    interior: ExecutableConfiguration,
) -> None:
    configuration = _runtime_case(interior, replications=20, horizon=8)
    changed = replace(
        configuration,
        model=replace(
            configuration.model,
            leakage=0.99,
            conservatism=0.01,
            deliberation_cost=0.9,
        ),
    )
    latent = np.resize(np.array([[0, 1], [1, 0]], dtype=np.uint8), (20, 8))
    batch = _generate(configuration, latent)
    _assert_batch_equal(batch, _generate(changed, latent))

    snapshots = tuple(array.copy() for array in fields_to_arrays(batch))

    def consumer(paths: ObservablePaths) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (
            paths.correct_answers,
            paths.productivity_indicators,
            paths.content_signals,
        )

    benchmark_view = consumer(batch)
    conservative_view = consumer(batch)
    for first, second, original, snapshot in zip(
        benchmark_view,
        conservative_view,
        fields_to_arrays(batch),
        snapshots,
        strict=True,
    ):
        assert first is original
        assert second is original
        np.testing.assert_array_equal(original, snapshot)


def fields_to_arrays(batch: ObservablePaths) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        batch.correct_answers,
        batch.productivity_indicators,
        batch.content_signals,
    )


def test_no_global_rng_hidden_generator_or_sampling_loops(
    interior: ExecutableConfiguration, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError(f"global or hidden RNG called with {args!r}, {kwargs!r}")

    monkeypatch.setattr(np.random, "random", forbidden)
    monkeypatch.setattr(np.random, "seed", forbidden)
    monkeypatch.setattr(np.random, "default_rng", forbidden)
    configuration = _runtime_case(interior, replications=4, horizon=3)
    latent = np.zeros((4, 3), dtype=np.uint8)
    batch = generate_observable_paths(
        configuration,
        latent,
        answer_rng=np.random.Generator(np.random.PCG64(1)),
        productivity_rng=np.random.Generator(np.random.PCG64(2)),
        content_rng=np.random.Generator(np.random.PCG64(3)),
    )
    assert batch.content_signals.shape == (4, 3)
    source = inspect.getsource(observable_module.generate_observable_paths)
    assert "for " not in source
    module_source = inspect.getsource(observable_module)
    assert "import random" not in module_source
    assert "default_rng(" not in module_source


def _canonical_batch(
    configuration: ExecutableConfiguration,
) -> tuple[np.ndarray, ObservablePaths]:
    streams = _streams()
    latent = generate_latent_paths(configuration, rng=streams["latent_state"])
    batch = generate_observable_paths(
        configuration,
        latent,
        answer_rng=streams["correct_answer"],
        productivity_rng=streams["productivity"],
        content_rng=streams["content"],
    )
    return latent, batch


def _assert_integrated_stochastic_family(
    configuration: ExecutableConfiguration, *, name: str
) -> None:
    latent, batch = _canonical_batch(configuration)
    _assert_frequency(
        check=f"{name}_answer_A",
        estimate=float((batch.correct_answers == CorrectAnswer.A).mean()),
        target=0.5,
        sample_count=configuration.runtime.replications,
        stream="correct_answer",
    )
    for state, target, state_name in (
        (LatentState.LOW, configuration.model.productive_probability_low, "low"),
        (LatentState.HIGH, configuration.model.productive_probability_high, "high"),
    ):
        mask = latent == state
        sample_count = int(mask.sum())
        _assert_frequency(
            check=f"{name}_productivity_given_{state_name}",
            estimate=float(batch.productivity_indicators[mask].mean()),
            target=target,
            sample_count=sample_count,
            stream="productivity",
        )

    answers = np.broadcast_to(
        batch.correct_answers[:, np.newaxis],
        batch.productivity_indicators.shape,
    )
    groups = (
        ("productive_A", 1, CorrectAnswer.A, configuration.model.signal_mean),
        ("productive_B", 1, CorrectAnswer.B, -configuration.model.signal_mean),
        ("null_A", 0, CorrectAnswer.A, 0.0),
        ("null_B", 0, CorrectAnswer.B, 0.0),
    )
    for group_name, productivity, answer, target_mean in groups:
        mask = (batch.productivity_indicators == productivity) & (answers == answer)
        _assert_content_moments(
            check=f"{name}_{group_name}",
            values=batch.content_signals[mask],
            target_mean=target_mean,
            target_std=configuration.model.signal_std,
        )


def test_seeded_controlled_productivity_frequencies(
    interior: ExecutableConfiguration,
) -> None:
    shape = (interior.runtime.replications, interior.runtime.horizon)
    cases = (
        ("all_low", np.zeros(shape, dtype=np.uint8)),
        ("all_high", np.ones(shape, dtype=np.uint8)),
        (
            "mixed",
            np.resize(np.array([[0, 1], [1, 0]], dtype=np.uint8), shape),
        ),
    )
    for case_name, latent in cases:
        batch = _generate(interior, latent)
        for state, target, state_name in (
            (LatentState.LOW, interior.model.productive_probability_low, "low"),
            (LatentState.HIGH, interior.model.productive_probability_high, "high"),
        ):
            mask = latent == state
            sample_count = int(mask.sum())
            if sample_count == 0:
                continue
            _assert_frequency(
                check=f"{case_name}_productivity_given_{state_name}",
                estimate=float(batch.productivity_indicators[mask].mean()),
                target=target,
                sample_count=sample_count,
                stream="productivity",
            )


def test_seeded_interior_integrated_frequencies_and_moments(
    interior: ExecutableConfiguration,
) -> None:
    _assert_integrated_stochastic_family(interior, name="interior")


def test_seeded_iid_endpoint_integrated_frequencies_and_moments(
    iid: ExecutableConfiguration,
) -> None:
    _assert_integrated_stochastic_family(iid, name="volatility_one_iid")
