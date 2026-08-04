r"""Deterministic leaky-evidence and answer calculations.

All path-shaped arrays use ``(replications, horizon)`` order and column zero is
reasoning step one.  The initial values :math:`y_0=N_0=D_0=0` are conceptual;
they are not returned as an extra column.  This module consumes no randomness.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real

import numpy as np
from numpy.typing import NDArray
from scipy.special import expit, ndtr

from overthinking_sim.observables import CorrectAnswer, ObservablePaths
from overthinking_sim.parameters import ExecutableConfiguration, ModelParameters, RuntimeParameters


class AnswerLayerValidationError(ValueError):
    """An actionable answer-layer object, array, or parameter failure."""

    def __init__(self, category: str, field: str, expected: str) -> None:
        self.category = category
        self.field = field
        self.expected = expected
        super().__init__(f"{category}: field '{field}' expected {expected}")


@dataclass(frozen=True, slots=True)
class AnswerPaths:
    r"""A complete deterministic answer view of one observable batch.

    Confidence in answer A, analytic conditional accuracy, and realized
    correctness are distinct fields.  Every array has path shape and generated
    result arrays are owned and read-only.
    """

    leakage_weights: NDArray[np.float64]
    weighted_content: NDArray[np.float64]
    accumulators: NDArray[np.float64]
    answer_confidence: NDArray[np.float64]
    productive_counts: NDArray[np.int64]
    effective_variance_multipliers: NDArray[np.float64]
    accuracy_formula_applicable: NDArray[np.bool_]
    signal_to_noise: NDArray[np.float64]
    conditional_accuracy_targets: NDArray[np.float64]
    chosen_actions: NDArray[np.uint8]
    is_correct: NDArray[np.bool_]


def _require_leakage(leakage: float) -> float:
    if isinstance(leakage, bool) or not isinstance(leakage, Real):
        raise AnswerLayerValidationError(
            "type", "leakage", "a finite real number (not boolean) in [0, 1]"
        )
    value = float(leakage)
    if not np.isfinite(value):
        raise AnswerLayerValidationError("finiteness", "leakage", "a finite value in [0, 1]")
    if not 0.0 <= value <= 1.0:
        raise AnswerLayerValidationError("domain", "leakage", "a value in [0, 1]")
    return value


def _require_positive_scalar(value: float, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise AnswerLayerValidationError(
            "type", field, "a finite positive real number (not boolean)"
        )
    result = float(value)
    if not np.isfinite(result):
        raise AnswerLayerValidationError("finiteness", field, "a finite positive real number")
    if result <= 0.0:
        raise AnswerLayerValidationError("domain", field, "a value > 0")
    return result


def _require_array(
    values: object,
    *,
    field: str,
    dtype: np.dtype[np.generic],
    ndim: int = 2,
    shape: tuple[int, ...] | None = None,
    finite: bool = False,
) -> NDArray[np.generic]:
    if not isinstance(values, np.ndarray):
        raise AnswerLayerValidationError("object", field, "a numpy.ndarray")
    if values.dtype != dtype:
        raise AnswerLayerValidationError("dtype", field, str(dtype))
    if values.ndim != ndim:
        raise AnswerLayerValidationError("shape", field, f"a rank-{ndim} array")
    if shape is not None and values.shape != shape:
        raise AnswerLayerValidationError("shape", field, f"shape {shape!r}")
    if any(length <= 0 for length in values.shape):
        raise AnswerLayerValidationError("shape", field, "non-empty path axes")
    if finite and not np.all(np.isfinite(values)):
        raise AnswerLayerValidationError("finiteness", field, "only finite values")
    return values


def _require_productivity(
    values: object, *, shape: tuple[int, int] | None = None
) -> NDArray[np.uint8]:
    result = _require_array(
        values,
        field="productivity_indicators",
        dtype=np.dtype(np.uint8),
        shape=shape,
    )
    if not np.all((result == 0) | (result == 1)):
        raise AnswerLayerValidationError(
            "code", "productivity_indicators", "only canonical codes 0 and 1"
        )
    return result  # type: ignore[return-value]


def _require_float_paths(
    values: object, *, field: str, shape: tuple[int, int] | None = None
) -> NDArray[np.float64]:
    return _require_array(
        values,
        field=field,
        dtype=np.dtype(np.float64),
        shape=shape,
        finite=True,
    )  # type: ignore[return-value]


def _require_counts(values: object, *, shape: tuple[int, int] | None = None) -> NDArray[np.int64]:
    counts = _require_array(
        values,
        field="productive_counts",
        dtype=np.dtype(np.int64),
        shape=shape,
    )
    step_numbers = np.arange(1, counts.shape[1] + 1, dtype=np.int64)[np.newaxis, :]
    if np.any(counts < 0) or np.any(counts > step_numbers):
        raise AnswerLayerValidationError(
            "domain", "productive_counts", "0 <= N_s <= the one-based step number"
        )
    if np.any(np.diff(counts, axis=1) < 0):
        raise AnswerLayerValidationError(
            "domain", "productive_counts", "nondecreasing cumulative counts"
        )
    increments = np.diff(
        counts,
        axis=1,
        prepend=np.zeros((counts.shape[0], 1), dtype=np.int64),
    )
    if np.any((increments < 0) | (increments > 1)):
        raise AnswerLayerValidationError(
            "domain", "productive_counts", "cumulative binary-indicator counts"
        )
    return counts  # type: ignore[return-value]


def _require_configuration(configuration: ExecutableConfiguration) -> tuple[int, int]:
    if not isinstance(configuration, ExecutableConfiguration):
        raise AnswerLayerValidationError(
            "object", "configuration", "a validated ExecutableConfiguration instance"
        )
    model = configuration.model
    if not isinstance(model, ModelParameters):
        raise AnswerLayerValidationError(
            "object", "configuration.model", "a validated ModelParameters instance"
        )
    if not isinstance(configuration.runtime, RuntimeParameters):
        raise AnswerLayerValidationError(
            "object", "configuration.runtime", "a validated RuntimeParameters instance"
        )
    required_finite = (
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
    for field in required_finite:
        value = getattr(model, field)
        if isinstance(value, bool) or not isinstance(value, Real):
            raise AnswerLayerValidationError(
                "type", f"configuration.model.{field}", "a finite real number (not boolean)"
            )
        if not np.isfinite(float(value)):
            raise AnswerLayerValidationError(
                "finiteness", f"configuration.model.{field}", "a finite real number"
            )
    if not 0.0 < model.volatility <= 1.0:
        raise AnswerLayerValidationError(
            "domain", "configuration.model.volatility", "0 < volatility <= 1"
        )
    if not 0.0 < model.stationary_high_probability < 1.0:
        raise AnswerLayerValidationError(
            "domain",
            "configuration.model.stationary_high_probability",
            "a value strictly between zero and one",
        )
    if not (0.0 < model.productive_probability_low < model.productive_probability_high < 1.0):
        raise AnswerLayerValidationError(
            "domain",
            "configuration.model.productive_probability_low,productive_probability_high",
            "0 < productive_probability_low < productive_probability_high < 1",
        )
    if model.deliberation_cost <= 0.0:
        raise AnswerLayerValidationError(
            "domain", "configuration.model.deliberation_cost", "a value > 0"
        )
    if not 0.0 < model.conservatism <= 1.0:
        raise AnswerLayerValidationError(
            "domain", "configuration.model.conservatism", "a value in (0, 1]"
        )
    _require_leakage(model.leakage)
    _require_positive_scalar(model.signal_mean, field="signal_mean")
    _require_positive_scalar(model.signal_std, field="signal_std")
    replications = configuration.runtime.replications
    horizon = configuration.runtime.horizon
    if isinstance(replications, bool) or not isinstance(replications, int) or replications <= 0:
        raise AnswerLayerValidationError(
            "domain", "configuration.runtime.replications", "a positive integer"
        )
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon <= 0:
        raise AnswerLayerValidationError(
            "domain", "configuration.runtime.horizon", "a positive integer"
        )
    seed = configuration.runtime.seed
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise AnswerLayerValidationError(
            "domain", "configuration.runtime.seed", "a non-negative integer"
        )
    return replications, horizon


def _validate_observables(
    observables: ObservablePaths, *, shape: tuple[int, int]
) -> tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.float64]]:
    if not isinstance(observables, ObservablePaths):
        raise AnswerLayerValidationError("object", "observables", "an ObservablePaths instance")
    answers = _require_array(
        observables.correct_answers,
        field="correct_answers",
        dtype=np.dtype(np.uint8),
        ndim=1,
        shape=(shape[0],),
    )
    if not np.all((answers == CorrectAnswer.B) | (answers == CorrectAnswer.A)):
        raise AnswerLayerValidationError(
            "code", "correct_answers", "only CorrectAnswer.B (0) and CorrectAnswer.A (1)"
        )
    productivity = _require_productivity(observables.productivity_indicators, shape=shape)
    content = _require_float_paths(
        observables.content_signals, field="content_signals", shape=shape
    )
    return (
        answers,  # type: ignore[return-value]
        productivity,
        content,
    )


def compute_leakage_weights(
    productivity_indicators: NDArray[np.uint8], *, leakage: float
) -> NDArray[np.float64]:
    r"""Calculate ``z + leakage * (1 - z)`` at every path cell."""

    productivity = _require_productivity(productivity_indicators)
    alpha = _require_leakage(leakage)
    return np.where(productivity == 1, 1.0, alpha).astype(np.float64, copy=False)


def compute_weighted_content(
    content_signals: NDArray[np.float64],
    leakage_weights: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Multiply retained content by aligned leakage weights without mutation."""

    content = _require_float_paths(content_signals, field="content_signals")
    weights = _require_float_paths(leakage_weights, field="leakage_weights", shape=content.shape)
    if np.any((weights < 0.0) | (weights > 1.0)):
        raise AnswerLayerValidationError("domain", "leakage_weights", "finite weights in [0, 1]")
    return np.asarray(content * weights, dtype=np.float64)


def compute_accumulators(weighted_content: NDArray[np.float64]) -> NDArray[np.float64]:
    r"""Calculate prefix accumulators along time; column zero is :math:`y_1`."""

    values = _require_float_paths(weighted_content, field="weighted_content")
    return np.cumsum(values, axis=1, dtype=np.float64)


def compute_productive_counts(
    productivity_indicators: NDArray[np.uint8],
) -> NDArray[np.int64]:
    """Calculate prefix productive counts in int64 to avoid uint8 overflow."""

    productivity = _require_productivity(productivity_indicators)
    return np.cumsum(productivity, axis=1, dtype=np.int64)


def compute_effective_variance_multipliers(
    productive_counts: NDArray[np.int64], *, leakage: float
) -> NDArray[np.float64]:
    r"""Calculate ``N_s + leakage**2 * (s - N_s)`` for one-based steps."""

    counts = _require_counts(productive_counts)
    alpha = _require_leakage(leakage)
    steps = np.arange(1, counts.shape[1] + 1, dtype=np.float64)[np.newaxis, :]
    count_values = counts.astype(np.float64)
    return np.asarray(count_values + alpha**2 * (steps - count_values), dtype=np.float64)


def compute_answer_confidence(
    accumulators: NDArray[np.float64],
    *,
    signal_mean: float,
    signal_std: float,
) -> NDArray[np.float64]:
    r"""Calculate stable confidence ``logistic(2 * mu * y / sigma**2)``."""

    values = _require_float_paths(accumulators, field="accumulators")
    mean = _require_positive_scalar(signal_mean, field="signal_mean")
    std = _require_positive_scalar(signal_std, field="signal_std")
    scale = (2.0 * mean / std) / std
    with np.errstate(over="ignore", invalid="ignore"):
        scaled = values * scale
    # A mathematically zero accumulator has zero log odds even if a valid but
    # extreme signal scale overflowed to infinity in float64.
    scaled = np.where(values == 0.0, 0.0, scaled)
    return np.asarray(expit(scaled), dtype=np.float64)


def choose_actions(accumulators: NDArray[np.float64]) -> NDArray[np.uint8]:
    """Choose A exactly for positive accumulators; all numeric ties choose B."""

    values = _require_float_paths(accumulators, field="accumulators")
    return (values > 0.0).astype(np.uint8)


def compute_realized_correctness(
    chosen_actions: NDArray[np.uint8],
    correct_answers: NDArray[np.uint8],
) -> NDArray[np.bool_]:
    """Compare each stepwise action with its path-level correct answer."""

    actions = _require_array(
        chosen_actions,
        field="chosen_actions",
        dtype=np.dtype(np.uint8),
    )
    if not np.all((actions == CorrectAnswer.B) | (actions == CorrectAnswer.A)):
        raise AnswerLayerValidationError(
            "code", "chosen_actions", "only CorrectAnswer.B (0) and CorrectAnswer.A (1)"
        )
    answers = _require_array(
        correct_answers,
        field="correct_answers",
        dtype=np.dtype(np.uint8),
        ndim=1,
        shape=(actions.shape[0],),
    )
    if not np.all((answers == CorrectAnswer.B) | (answers == CorrectAnswer.A)):
        raise AnswerLayerValidationError(
            "code", "correct_answers", "only CorrectAnswer.B (0) and CorrectAnswer.A (1)"
        )
    return np.asarray(actions == answers[:, np.newaxis], dtype=np.bool_)


def compute_accuracy_targets(
    productive_counts: NDArray[np.int64],
    effective_variance_multipliers: NDArray[np.float64],
    *,
    signal_mean: float,
    signal_std: float,
) -> tuple[NDArray[np.bool_], NDArray[np.float64], NDArray[np.float64]]:
    r"""Return applicability, SNR, and Gaussian conditional-accuracy targets.

    The ratio and target are ``NaN`` exactly where the effective variance is
    zero.  No epsilon or prior-average substitute is used at that boundary.
    """

    counts = _require_counts(productive_counts)
    variance = _require_float_paths(
        effective_variance_multipliers,
        field="effective_variance_multipliers",
        shape=counts.shape,
    )
    steps = np.arange(1, counts.shape[1] + 1, dtype=np.float64)[np.newaxis, :]
    if np.any((variance < counts.astype(np.float64)) | (variance > steps)):
        raise AnswerLayerValidationError(
            "domain",
            "effective_variance_multipliers",
            "N_s <= D_s <= the one-based step number",
        )
    mean = _require_positive_scalar(signal_mean, field="signal_mean")
    std = _require_positive_scalar(signal_std, field="signal_std")
    applicable = np.asarray(variance > 0.0, dtype=np.bool_)
    signal_to_noise = np.full(counts.shape, np.nan, dtype=np.float64)
    np.divide(
        counts,
        np.sqrt(variance, where=applicable, out=np.zeros_like(variance)),
        out=signal_to_noise,
        where=applicable,
    )
    targets = np.full(counts.shape, np.nan, dtype=np.float64)
    accuracy_argument = np.zeros(counts.shape, dtype=np.float64)
    informative = applicable & (counts > 0)
    with np.errstate(over="ignore", invalid="ignore"):
        accuracy_argument[informative] = (mean / std) * signal_to_noise[informative]
    targets[applicable] = ndtr(accuracy_argument[applicable])
    return applicable, signal_to_noise, targets


def _owned_read_only(values: NDArray[np.generic]) -> NDArray[np.generic]:
    result = np.array(values, copy=True, order="C")
    result.flags.writeable = False
    return result


def compute_answer_paths(
    configuration: ExecutableConfiguration,
    observables: ObservablePaths,
) -> AnswerPaths:
    r"""Convert one retained observable batch into a complete answer-layer view.

    ``observables`` must have been generated with the same signal parameters as
    ``configuration``; :class:`ObservablePaths` intentionally stores no
    parameter provenance.  No exogenous value is regenerated or mutated.
    """

    shape = _require_configuration(configuration)
    answers, productivity, content = _validate_observables(observables, shape=shape)
    model = configuration.model

    weights = compute_leakage_weights(productivity, leakage=model.leakage)
    weighted = compute_weighted_content(content, weights)
    accumulators = compute_accumulators(weighted)
    confidence = compute_answer_confidence(
        accumulators,
        signal_mean=model.signal_mean,
        signal_std=model.signal_std,
    )
    counts = compute_productive_counts(productivity)
    variance = compute_effective_variance_multipliers(counts, leakage=model.leakage)
    applicable, signal_to_noise, targets = compute_accuracy_targets(
        counts,
        variance,
        signal_mean=model.signal_mean,
        signal_std=model.signal_std,
    )
    actions = choose_actions(accumulators)
    is_correct = compute_realized_correctness(actions, answers)

    owned = [
        _owned_read_only(values)
        for values in (
            weights,
            weighted,
            accumulators,
            confidence,
            counts,
            variance,
            applicable,
            signal_to_noise,
            targets,
            actions,
            is_correct,
        )
    ]
    return AnswerPaths(*owned)  # type: ignore[arg-type]


__all__ = [
    "AnswerLayerValidationError",
    "AnswerPaths",
    "choose_actions",
    "compute_accumulators",
    "compute_accuracy_targets",
    "compute_answer_confidence",
    "compute_answer_paths",
    "compute_effective_variance_multipliers",
    "compute_leakage_weights",
    "compute_productive_counts",
    "compute_realized_correctness",
    "compute_weighted_content",
]
