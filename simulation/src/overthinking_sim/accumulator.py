r"""Deterministic answer statistics derived from retained observable paths.

Every path array has shape ``(replications, horizon)`` and column zero is
reasoning step one.  This module owns no random stream.  In particular, a
caller must pair :class:`~overthinking_sim.observables.ObservablePaths` with
the configuration that generated it: the arrays contain no provenance from
which the configured signal mean and standard deviation could be recovered.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from numbers import Integral, Real

import numpy as np
from numpy.typing import NDArray
from scipy.special import expit, ndtr

from overthinking_sim.observables import (
    CORRECT_ANSWER_DTYPE,
    PRODUCTIVITY_DTYPE,
    CorrectAnswer,
    ObservablePaths,
)
from overthinking_sim.parameters import (
    ExecutableConfiguration,
    LimitOnlyConfigurationError,
    ModelParameters,
    RuntimeParameters,
)

PRODUCTIVE_COUNT_DTYPE = np.dtype(np.int64)
"""Data type of :attr:`AnswerPaths.productive_counts`."""

ANSWER_PATH_FLOAT_DTYPE = np.dtype(np.float64)
"""Data type of every floating-point :class:`AnswerPaths` field."""


class AnswerLayerValidationError(ValueError):
    """An input violates the deterministic Phase 3 answer-layer contract."""


def _require_float(value: object, *, field: str, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        qualifier = "positive " if positive else ""
        raise TypeError(f"{field} must be a finite {qualifier}real number (not boolean)")
    result = float(value)
    if not np.isfinite(result) or (positive and result <= 0.0):
        qualifier = "finite and > 0" if positive else "finite"
        raise AnswerLayerValidationError(f"{field} must be {qualifier}; received {value!r}")
    return result


def _require_leakage(leakage: object) -> float:
    result = _require_float(leakage, field="leakage")
    if not 0.0 <= result <= 1.0:
        raise AnswerLayerValidationError(
            f"leakage must lie in the closed interval [0, 1]; received {leakage!r}"
        )
    return result


def _require_array(
    value: object,
    *,
    field: str,
    dtype: np.dtype[np.generic],
    ndim: int,
) -> np.ndarray:
    if not isinstance(value, np.ndarray):
        raise TypeError(f"{field} must be a numpy.ndarray")
    if value.ndim != ndim:
        raise AnswerLayerValidationError(
            f"{field} must have rank {ndim}; received shape {value.shape}"
        )
    if value.dtype != dtype:
        raise AnswerLayerValidationError(f"{field} must have dtype {dtype}; received {value.dtype}")
    if any(dimension <= 0 for dimension in value.shape):
        raise AnswerLayerValidationError(
            f"{field} dimensions must be positive; received {value.shape}"
        )
    return value


def _require_codes(
    value: object,
    *,
    field: str,
    ndim: int,
    dtype: np.dtype[np.generic],
) -> NDArray[np.uint8]:
    result = _require_array(value, field=field, dtype=dtype, ndim=ndim)
    if not np.all((result == CorrectAnswer.B) | (result == CorrectAnswer.A)):
        raise AnswerLayerValidationError(f"{field} must contain only canonical codes 0 and 1")
    return result  # type: ignore[return-value]


def _require_float_path(value: object, *, field: str) -> NDArray[np.float64]:
    result = _require_array(value, field=field, dtype=ANSWER_PATH_FLOAT_DTYPE, ndim=2)
    if not np.all(np.isfinite(result)):
        raise AnswerLayerValidationError(f"{field} must contain only finite values")
    return result  # type: ignore[return-value]


def _require_productivity(value: object) -> NDArray[np.uint8]:
    return _require_codes(
        value,
        field="productivity_indicators",
        ndim=2,
        dtype=PRODUCTIVITY_DTYPE,
    )


def _require_configuration(configuration: object) -> ExecutableConfiguration:
    if isinstance(configuration, ExecutableConfiguration):
        if not isinstance(configuration.model, ModelParameters):
            raise TypeError("configuration.model must be a validated ModelParameters instance")
        if not isinstance(configuration.runtime, RuntimeParameters):
            raise TypeError("configuration.runtime must be a validated RuntimeParameters instance")
        volatility = _require_float(configuration.model.volatility, field="volatility")
        if volatility <= 0.0:
            raise LimitOnlyConfigurationError(
                "limit_only",
                "volatility",
                volatility,
                "0 < volatility <= 1 under the executable-domain rule; "
                "v=0 is analytic-limit metadata",
            )
        if volatility > 1.0:
            raise AnswerLayerValidationError(
                f"volatility must lie in the interval (0, 1]; received {volatility!r}"
            )
        _require_leakage(configuration.model.leakage)
        _require_float(configuration.model.signal_mean, field="signal_mean", positive=True)
        _require_float(configuration.model.signal_std, field="signal_std", positive=True)
        for field, value in (
            ("replications", configuration.runtime.replications),
            ("horizon", configuration.runtime.horizon),
        ):
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise TypeError(f"configuration.runtime.{field} must be a positive integer")
            if value <= 0:
                raise AnswerLayerValidationError(
                    f"configuration.runtime.{field} must be positive; received {value!r}"
                )
        return configuration
    model = getattr(configuration, "model", None)
    if isinstance(model, ModelParameters) and model.volatility <= 0.0:
        raise LimitOnlyConfigurationError(
            "limit_only",
            "volatility",
            model.volatility,
            "0 < volatility <= 1 under the executable-domain rule; v=0 is analytic-limit metadata",
        )
    raise TypeError("configuration must be a validated ExecutableConfiguration instance")


def _validate_observables(
    configuration: ExecutableConfiguration,
    observables: object,
) -> ObservablePaths:
    if not isinstance(observables, ObservablePaths):
        raise TypeError("observables must be an ObservablePaths instance")
    expected_path_shape = (
        configuration.runtime.replications,
        configuration.runtime.horizon,
    )
    answers = _require_codes(
        observables.correct_answers,
        field="correct_answers",
        ndim=1,
        dtype=CORRECT_ANSWER_DTYPE,
    )
    productivity = _require_productivity(observables.productivity_indicators)
    content = _require_float_path(observables.content_signals, field="content_signals")
    if answers.shape != (configuration.runtime.replications,):
        raise AnswerLayerValidationError(
            "correct_answers must have configured shape "
            f"{(configuration.runtime.replications,)}; received {answers.shape}"
        )
    for field_name, array in (
        ("productivity_indicators", productivity),
        ("content_signals", content),
    ):
        if array.shape != expected_path_shape:
            raise AnswerLayerValidationError(
                f"{field_name} must have configured shape {expected_path_shape}; "
                f"received {array.shape}"
            )
    return observables


def _immutable_copy(value: np.ndarray) -> np.ndarray:
    result = value.copy()
    result.flags.writeable = False
    return result


@dataclass(frozen=True, slots=True)
class AnswerPaths:
    r"""Immutable answer history for a retained observable batch.

    Every field has shape ``(replications, horizon)``.  The floating fields
    use ``float64``, ``productive_counts`` uses ``int64``, and
    ``chosen_actions`` uses the canonical ``uint8`` answer encoding.  Column
    zero contains the result after step one; the conceptual step-zero state is
    not stored.  Arrays are defensively copied and marked non-writeable.
    """

    weighted_content_signals: NDArray[np.float64]
    productive_counts: NDArray[np.int64]
    effective_variance_steps: NDArray[np.float64]
    leaky_accumulators: NDArray[np.float64]
    answer_beliefs: NDArray[np.float64]
    chosen_actions: NDArray[np.uint8]

    def __post_init__(self) -> None:
        expected_dtypes = {
            "weighted_content_signals": ANSWER_PATH_FLOAT_DTYPE,
            "productive_counts": PRODUCTIVE_COUNT_DTYPE,
            "effective_variance_steps": ANSWER_PATH_FLOAT_DTYPE,
            "leaky_accumulators": ANSWER_PATH_FLOAT_DTYPE,
            "answer_beliefs": ANSWER_PATH_FLOAT_DTYPE,
            "chosen_actions": CORRECT_ANSWER_DTYPE,
        }
        common_shape: tuple[int, int] | None = None
        for field_definition in fields(self):
            name = field_definition.name
            value = _require_array(
                getattr(self, name),
                field=name,
                dtype=expected_dtypes[name],
                ndim=2,
            )
            if common_shape is None:
                common_shape = value.shape
            elif value.shape != common_shape:
                raise AnswerLayerValidationError(
                    f"all AnswerPaths fields must have the same shape; {name} has {value.shape}, "
                    f"expected {common_shape}"
                )
            if name == "chosen_actions":
                if not np.all((value == CorrectAnswer.B) | (value == CorrectAnswer.A)):
                    raise AnswerLayerValidationError(
                        "chosen_actions must contain only canonical codes 0 and 1"
                    )
            elif name == "productive_counts":
                if np.any(value < 0):
                    raise AnswerLayerValidationError("productive_counts must be nonnegative")
            elif not np.all(np.isfinite(value)):
                raise AnswerLayerValidationError(f"{name} must contain only finite values")
            object.__setattr__(self, name, _immutable_copy(value))
        counts = self.productive_counts
        steps = np.arange(1, counts.shape[1] + 1, dtype=np.int64)
        _validate_count_step_relation(counts, steps)
        if np.any(self.effective_variance_steps < counts) or np.any(
            self.effective_variance_steps > steps
        ):
            raise AnswerLayerValidationError(
                "effective_variance_steps must lie between productive counts and one-based steps"
            )
        if np.any((self.answer_beliefs < 0.0) | (self.answer_beliefs > 1.0)):
            raise AnswerLayerValidationError(
                "answer_beliefs must lie in the closed interval [0, 1]"
            )


def leakage_weights(
    productivity_indicators: NDArray[np.uint8],
    leakage: float,
) -> NDArray[np.float64]:
    r"""Return ``z + leakage * (1 - z)`` without clipping or mutation."""

    productivity = _require_productivity(productivity_indicators)
    alpha = _require_leakage(leakage)
    return productivity.astype(np.float64) + alpha * (1.0 - productivity)


def weight_content_signals(
    productivity_indicators: NDArray[np.uint8],
    content_signals: NDArray[np.float64],
    leakage: float,
) -> NDArray[np.float64]:
    r"""Return aligned increments ``[z + leakage * (1-z)] * x``."""

    productivity = _require_productivity(productivity_indicators)
    content = _require_float_path(content_signals, field="content_signals")
    alpha = _require_leakage(leakage)
    if productivity.shape != content.shape:
        raise AnswerLayerValidationError(
            "productivity_indicators and content_signals must have the same shape"
        )
    result = (productivity.astype(np.float64) + alpha * (1.0 - productivity)) * content
    if not np.all(np.isfinite(result)):
        raise AnswerLayerValidationError("weighted content is non-finite for the supplied values")
    return result


def accumulate_weighted_content(
    weighted_content_signals: NDArray[np.float64],
) -> NDArray[np.float64]:
    r"""Cumulatively sum weighted content over reasoning steps (axis one)."""

    weighted = _require_float_path(
        weighted_content_signals,
        field="weighted_content_signals",
    )
    with np.errstate(over="ignore", invalid="ignore"):
        result = np.cumsum(weighted, axis=1, dtype=np.float64)
    if not np.all(np.isfinite(result)):
        raise AnswerLayerValidationError("leaky accumulator is non-finite for the supplied values")
    return result


def count_productive_steps(
    productivity_indicators: NDArray[np.uint8],
) -> NDArray[np.int64]:
    r"""Return ``N_s = sum_{t <= s} z_t`` as an ``int64`` path array."""

    productivity = _require_productivity(productivity_indicators)
    return np.cumsum(productivity, axis=1, dtype=np.int64)


def compute_effective_variance_steps(
    productive_counts: NDArray[np.int64],
    leakage: float,
    one_based_step_positions: NDArray[np.int64] | None = None,
) -> NDArray[np.float64]:
    r"""Return ``N_s + leakage**2 * (s - N_s)`` for one-based steps.

    When positions are omitted, columns are the canonical contiguous steps
    ``1`` through the path horizon.  Explicit positive, increasing positions
    support vectorized analytic cells selected from later steps.
    """

    counts = _require_count_path(productive_counts)
    alpha = _require_leakage(leakage)
    steps = (
        np.arange(1, counts.shape[1] + 1, dtype=np.int64)
        if one_based_step_positions is None
        else _require_step_positions(one_based_step_positions)
    )
    _validate_count_step_relation(counts, steps)
    if alpha == 0.0:
        return counts.astype(np.float64)
    if alpha == 1.0:
        return np.broadcast_to(steps, counts.shape).astype(np.float64, copy=True)
    return counts.astype(np.float64) + alpha**2 * (steps - counts)


def compute_answer_beliefs(
    leaky_accumulators: NDArray[np.float64],
    signal_mean: float,
    signal_std: float,
) -> NDArray[np.float64]:
    r"""Return stable ``expit((2 * signal_mean / signal_std**2) * y)`` values."""

    accumulators = _require_float_path(leaky_accumulators, field="leaky_accumulators")
    mean = _require_float(signal_mean, field="signal_mean", positive=True)
    standard_deviation = _require_float(signal_std, field="signal_std", positive=True)
    scale = 2.0 * mean / standard_deviation**2
    with np.errstate(over="ignore", invalid="ignore"):
        logits = scale * accumulators
    if np.any(np.isnan(logits)):
        raise AnswerLayerValidationError("answer-belief logits contain NaN")
    result = np.asarray(expit(logits), dtype=np.float64)
    if not np.all(np.isfinite(result)):
        raise AnswerLayerValidationError("answer beliefs must be finite")
    return result


def choose_actions(
    leaky_accumulators: NDArray[np.float64],
) -> NDArray[np.uint8]:
    r"""Choose ``A`` exactly for positive accumulators; ties choose ``B``."""

    accumulators = _require_float_path(leaky_accumulators, field="leaky_accumulators")
    return (accumulators > 0.0).astype(CORRECT_ANSWER_DTYPE, copy=False)


def action_correctness(
    chosen_actions: NDArray[np.uint8],
    correct_answers: NDArray[np.uint8],
) -> NDArray[np.bool_]:
    """Compare action paths with one canonical correct answer per replication."""

    actions = _require_codes(
        chosen_actions,
        field="chosen_actions",
        ndim=2,
        dtype=CORRECT_ANSWER_DTYPE,
    )
    answers = _require_codes(
        correct_answers,
        field="correct_answers",
        ndim=1,
        dtype=CORRECT_ANSWER_DTYPE,
    )
    if actions.shape[0] != answers.shape[0]:
        raise AnswerLayerValidationError(
            "chosen_actions and correct_answers must have the same replication count"
        )
    return actions == answers[:, np.newaxis]


def _require_count_path(value: object) -> NDArray[np.int64]:
    result = _require_array(
        value,
        field="productive_counts",
        dtype=PRODUCTIVE_COUNT_DTYPE,
        ndim=2,
    )
    if np.any(result < 0):
        raise AnswerLayerValidationError("productive_counts must be nonnegative")
    return result  # type: ignore[return-value]


def _require_step_positions(value: object) -> NDArray[np.int64]:
    result = _require_array(
        value,
        field="one_based_steps",
        dtype=PRODUCTIVE_COUNT_DTYPE,
        ndim=1,
    )
    if np.any(result <= 0) or np.any(np.diff(result) <= 0):
        raise AnswerLayerValidationError(
            "one_based_steps must contain positive, strictly increasing int64 positions"
        )
    return result  # type: ignore[return-value]


def _validate_count_step_relation(
    productive_counts: NDArray[np.int64],
    one_based_steps: NDArray[np.int64],
) -> None:
    if one_based_steps.shape[-1] != productive_counts.shape[1]:
        raise AnswerLayerValidationError(
            "one_based_steps length must equal the productive-count horizon"
        )
    if np.any(productive_counts > one_based_steps):
        raise AnswerLayerValidationError("productive_counts cannot exceed the one-based step")
    count_increments = np.diff(
        productive_counts,
        axis=1,
        prepend=np.zeros((productive_counts.shape[0], 1), dtype=np.int64),
    )
    step_increments = np.diff(one_based_steps, prepend=np.int64(0))
    if np.any(count_increments < 0) or np.any(count_increments > step_increments):
        raise AnswerLayerValidationError(
            "productive counts must be nondecreasing and cannot increase by more than elapsed steps"
        )


def one_based_steps(horizon: int) -> NDArray[np.int64]:
    """Return the canonical ``int64`` reasoning-step vector ``[1, ..., horizon]``."""

    if isinstance(horizon, bool) or not isinstance(horizon, Integral):
        raise TypeError("horizon must be a positive integer (not boolean)")
    result = int(horizon)
    if result <= 0:
        raise AnswerLayerValidationError("horizon must be positive")
    return np.arange(1, result + 1, dtype=np.int64)


def leakage_law_mean(
    correct_answers: NDArray[np.uint8],
    productive_counts: NDArray[np.int64],
    signal_mean: float,
) -> NDArray[np.float64]:
    r"""Return conditional means ``signal_mean * answer_sign * N_s``."""

    answers = _require_codes(
        correct_answers,
        field="correct_answers",
        ndim=1,
        dtype=CORRECT_ANSWER_DTYPE,
    )
    counts = _require_count_path(productive_counts)
    mean = _require_float(signal_mean, field="signal_mean", positive=True)
    if answers.shape[0] != counts.shape[0]:
        raise AnswerLayerValidationError(
            "correct_answers and productive_counts must have the same replication count"
        )
    signs = np.where(answers == CorrectAnswer.A, 1.0, -1.0)[:, np.newaxis]
    return mean * signs * counts


def leakage_law_variance(
    productive_counts: NDArray[np.int64],
    one_based_step_positions: NDArray[np.int64],
    leakage: float,
    signal_std: float,
) -> NDArray[np.float64]:
    r"""Return ``signal_std**2 * [N_s + leakage**2 * (s - N_s)]``."""

    counts = _require_count_path(productive_counts)
    steps = _require_step_positions(one_based_step_positions)
    alpha = _require_leakage(leakage)
    standard_deviation = _require_float(signal_std, field="signal_std", positive=True)
    _validate_count_step_relation(counts, steps)
    effective_steps = compute_effective_variance_steps(counts, alpha, steps)
    return standard_deviation**2 * effective_steps


def signal_to_noise_index(
    productive_counts: NDArray[np.int64],
    effective_variance_steps: NDArray[np.float64],
) -> NDArray[np.float64]:
    r"""Return ``N_s / sqrt(D_s)`` and zero for the valid ``N=D=0`` boundary."""

    counts = _require_count_path(productive_counts)
    effective_steps = _require_float_path(
        effective_variance_steps,
        field="effective_variance_steps",
    )
    if counts.shape != effective_steps.shape:
        raise AnswerLayerValidationError(
            "productive_counts and effective_variance_steps must have the same shape"
        )
    if np.any(effective_steps < 0.0):
        raise AnswerLayerValidationError("effective_variance_steps must be nonnegative")
    if np.any(effective_steps < counts):
        raise AnswerLayerValidationError(
            "effective_variance_steps cannot be smaller than productive_counts"
        )
    zero_denominator = effective_steps == 0.0
    if np.any(zero_denominator & (counts > 0)):
        raise AnswerLayerValidationError(
            "zero effective variance is inconsistent with a positive productive count"
        )
    result = np.zeros(counts.shape, dtype=np.float64)
    np.divide(
        counts,
        np.sqrt(effective_steps),
        out=result,
        where=~zero_denominator,
    )
    if not np.all(np.isfinite(result)):
        raise AnswerLayerValidationError("signal-to-noise index must be finite")
    return result


def prior_averaged_conditional_accuracy(
    productive_counts: NDArray[np.int64],
    one_based_step_positions: NDArray[np.int64],
    leakage: float,
    signal_mean: float,
    signal_std: float,
) -> NDArray[np.float64]:
    r"""Return the uniform-prior conditional-accuracy target.

    For positive effective variance this is
    ``ndtr((signal_mean / signal_std) * N_s / sqrt(D_s))``.  At the sole
    valid zero-denominator boundary (perfect filtering with ``N_s=0``), the
    returned value is ``0.5``: this averages the deterministic ``B`` tie over
    the uniform answer prior and is not a fixed-answer Gaussian claim.
    """

    counts = _require_count_path(productive_counts)
    steps = _require_step_positions(one_based_step_positions)
    alpha = _require_leakage(leakage)
    mean = _require_float(signal_mean, field="signal_mean", positive=True)
    standard_deviation = _require_float(signal_std, field="signal_std", positive=True)
    _validate_count_step_relation(counts, steps)
    effective_steps = compute_effective_variance_steps(counts, alpha, steps)
    index = signal_to_noise_index(counts, effective_steps)
    return np.asarray(ndtr((mean / standard_deviation) * index), dtype=np.float64)


def compute_answer_paths(
    configuration: ExecutableConfiguration,
    observables: ObservablePaths,
) -> AnswerPaths:
    r"""Transform one retained observable batch into immutable answer paths.

    The function is pure and accepts no RNG.  Structural validation cannot
    establish the provenance of content shocks, so callers must supply the
    same validated configuration that generated ``observables``.
    """

    validated_configuration = _require_configuration(configuration)
    validated_observables = _validate_observables(validated_configuration, observables)
    leakage = validated_configuration.model.leakage
    weighted = weight_content_signals(
        validated_observables.productivity_indicators,
        validated_observables.content_signals,
        leakage,
    )
    counts = count_productive_steps(validated_observables.productivity_indicators)
    effective_steps = compute_effective_variance_steps(counts, leakage)
    accumulators = accumulate_weighted_content(weighted)
    beliefs = compute_answer_beliefs(
        accumulators,
        validated_configuration.model.signal_mean,
        validated_configuration.model.signal_std,
    )
    actions = choose_actions(accumulators)
    return AnswerPaths(
        weighted_content_signals=weighted,
        productive_counts=counts,
        effective_variance_steps=effective_steps,
        leaky_accumulators=accumulators,
        answer_beliefs=beliefs,
        chosen_actions=actions,
    )


__all__ = [
    "ANSWER_PATH_FLOAT_DTYPE",
    "PRODUCTIVE_COUNT_DTYPE",
    "AnswerLayerValidationError",
    "AnswerPaths",
    "accumulate_weighted_content",
    "action_correctness",
    "choose_actions",
    "compute_answer_beliefs",
    "compute_answer_paths",
    "compute_effective_variance_steps",
    "count_productive_steps",
    "leakage_law_mean",
    "leakage_law_variance",
    "leakage_weights",
    "one_based_steps",
    "prior_averaged_conditional_accuracy",
    "signal_to_noise_index",
    "weight_content_signals",
]
