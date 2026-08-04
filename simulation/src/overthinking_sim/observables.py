r"""Generation of answer, productivity, and content observables.

The observable layer consumes an already-realized latent-state array.  It never
regenerates latent states and it assigns each random quantity to one distinct,
caller-owned :class:`numpy.random.Generator`.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from numbers import Integral, Real

import numpy as np
from numpy.typing import NDArray

from overthinking_sim.parameters import (
    DERIVED_VALUE_ABS_TOLERANCE,
    DERIVED_VALUE_REL_TOLERANCE,
    ExecutableConfiguration,
    ModelParameters,
    RuntimeParameters,
)
from overthinking_sim.process import LATENT_STATE_DTYPE, LatentState

CORRECT_ANSWER_DTYPE = np.dtype(np.uint8)
PRODUCTIVITY_DTYPE = np.dtype(np.uint8)
CONTENT_DTYPE = np.dtype(np.float64)


class CorrectAnswer(IntEnum):
    """Numeric encoding of the path-level correct answer."""

    B = 0
    A = 1


class ObservableValidationError(ValueError):
    """An actionable observable-layer boundary failure."""

    def __init__(self, category: str, field: str, expected: str) -> None:
        self.category = category
        self.field = field
        self.expected = expected
        super().__init__(f"{category}: field '{field}' expected {expected}")


class CorrectAnswerValidationError(ObservableValidationError):
    """A scalar or array does not use the canonical answer encoding."""


@dataclass(frozen=True, slots=True)
class ObservablePaths:
    r"""One reusable exogenous batch aligned by replication and reasoning step.

    ``correct_answers`` has shape ``(replications,)``.  The productivity and
    content arrays have shape ``(replications, horizon)``; column zero is step
    one.  Generated instances contain owned, read-only arrays.
    """

    correct_answers: NDArray[np.uint8]
    productivity_indicators: NDArray[np.uint8]
    content_signals: NDArray[np.float64]


def _require_model(parameters: ModelParameters) -> None:
    if not isinstance(parameters, ModelParameters):
        raise ObservableValidationError(
            "object", "parameters", "a validated ModelParameters instance"
        )
    numeric_fields = (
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
    for field in numeric_fields:
        value = getattr(parameters, field)
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ObservableValidationError("type", field, "a finite real number (not boolean)")
        if not np.isfinite(float(value)):
            raise ObservableValidationError("finiteness", field, "a finite real number")
    if not 0.0 < parameters.volatility <= 1.0:
        raise ObservableValidationError(
            "domain", "volatility", "0 < volatility <= 1 for executable observations"
        )
    if not 0.0 < parameters.stationary_high_probability < 1.0:
        raise ObservableValidationError(
            "domain", "stationary_high_probability", "a value strictly between zero and one"
        )
    if not (
        0.0 < parameters.productive_probability_low < parameters.productive_probability_high < 1.0
    ):
        raise ObservableValidationError(
            "domain",
            "productive_probability_low,productive_probability_high",
            "0 < productive_probability_low < productive_probability_high < 1",
        )
    if parameters.signal_mean <= 0.0:
        raise ObservableValidationError("domain", "signal_mean", "a finite value > 0")
    if parameters.signal_std <= 0.0:
        raise ObservableValidationError("domain", "signal_std", "a finite value > 0")
    if parameters.deliberation_cost <= 0.0:
        raise ObservableValidationError("domain", "deliberation_cost", "a finite value > 0")
    if not 0.0 <= parameters.leakage <= 1.0:
        raise ObservableValidationError("domain", "leakage", "a finite value in [0, 1]")
    if not 0.0 < parameters.conservatism <= 1.0:
        raise ObservableValidationError(
            "domain", "conservatism", "a finite value strictly above zero and at most one"
        )
    expected_derived = (
        (
            "low_to_high_probability",
            parameters.stationary_high_probability * parameters.volatility,
        ),
        (
            "high_to_low_probability",
            (1.0 - parameters.stationary_high_probability) * parameters.volatility,
        ),
        ("persistence", 1.0 - parameters.volatility),
    )
    for field, expected in expected_derived:
        value = getattr(parameters, field)
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not np.isfinite(float(value))
            or not np.isclose(
                float(value),
                expected,
                rtol=DERIVED_VALUE_REL_TOLERANCE,
                atol=DERIVED_VALUE_ABS_TOLERANCE,
            )
        ):
            raise ObservableValidationError(
                "derived", field, "the value derived from volatility and the stationary mix"
            )


def _require_configuration(configuration: ExecutableConfiguration) -> tuple[int, int]:
    if not isinstance(configuration, ExecutableConfiguration):
        raise ObservableValidationError(
            "object", "configuration", "a validated ExecutableConfiguration instance"
        )
    _require_model(configuration.model)
    if not isinstance(configuration.runtime, RuntimeParameters):
        raise ObservableValidationError(
            "object", "configuration.runtime", "a validated RuntimeParameters instance"
        )
    replications = configuration.runtime.replications
    horizon = configuration.runtime.horizon
    if (
        isinstance(replications, bool)
        or not isinstance(replications, Integral)
        or replications <= 0
    ):
        raise ObservableValidationError("domain", "runtime.replications", "a positive integer")
    if isinstance(horizon, bool) or not isinstance(horizon, Integral) or horizon <= 0:
        raise ObservableValidationError("domain", "runtime.horizon", "a positive integer")
    seed = configuration.runtime.seed
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ObservableValidationError("domain", "runtime.seed", "a non-negative integer")
    initial_probability = configuration.initial_high_probability
    if (
        isinstance(initial_probability, bool)
        or not isinstance(initial_probability, Real)
        or not np.isfinite(float(initial_probability))
        or not 0.0 <= float(initial_probability) <= 1.0
    ):
        raise ObservableValidationError(
            "domain", "initial_high_probability", "a finite value in [0, 1]"
        )
    return int(replications), int(horizon)


def _require_binary_array(
    values: object,
    *,
    field: str,
    shape: tuple[int, ...] | None = None,
    answer: bool = False,
) -> NDArray[np.uint8]:
    error_type = CorrectAnswerValidationError if answer else ObservableValidationError
    if not isinstance(values, np.ndarray):
        raise error_type("object", field, "a numpy.ndarray")
    if values.dtype != np.dtype(np.uint8):
        raise error_type("dtype", field, "numpy.uint8")
    if shape is not None and values.shape != shape:
        raise error_type("shape", field, f"shape {shape!r}")
    if not np.all((values == 0) | (values == 1)):
        raise error_type("code", field, "only canonical codes 0 and 1")
    return values


def _require_float_array(
    values: object,
    *,
    field: str,
    shape: tuple[int, ...] | None = None,
) -> NDArray[np.float64]:
    if not isinstance(values, np.ndarray):
        raise ObservableValidationError("object", field, "a numpy.ndarray")
    if values.dtype != np.dtype(np.float64):
        raise ObservableValidationError("dtype", field, "numpy.float64")
    if shape is not None and values.shape != shape:
        raise ObservableValidationError("shape", field, f"shape {shape!r}")
    if not np.all(np.isfinite(values)):
        raise ObservableValidationError("finiteness", field, "only finite values")
    return values


def _answer_code(answer: CorrectAnswer | int) -> int:
    if isinstance(answer, bool) or not isinstance(answer, Integral):
        raise CorrectAnswerValidationError(
            "code", "correct_answer", "CorrectAnswer.B (0) or CorrectAnswer.A (1)"
        )
    code = int(answer)
    if code not in (CorrectAnswer.B, CorrectAnswer.A):
        raise CorrectAnswerValidationError(
            "code", "correct_answer", "CorrectAnswer.B (0) or CorrectAnswer.A (1)"
        )
    return code


def answer_sign(answer: CorrectAnswer | int) -> float:
    """Map ``B`` to ``-1.0`` and ``A`` to ``+1.0`` without coercion."""

    return 1.0 if _answer_code(answer) == CorrectAnswer.A else -1.0


def answer_signs(correct_answers: NDArray[np.uint8]) -> NDArray[np.float64]:
    """Vectorize :func:`answer_sign` over a canonical one-dimensional answer array."""

    answers = _require_binary_array(correct_answers, field="correct_answers", answer=True)
    if answers.ndim != 1:
        raise CorrectAnswerValidationError(
            "shape", "correct_answers", "a one-dimensional array of shape (replications,)"
        )
    return np.where(answers == CorrectAnswer.A, 1.0, -1.0).astype(np.float64, copy=False)


def state_productivity_probability(parameters: ModelParameters, state: LatentState | int) -> float:
    """Return the configured productive probability for one canonical latent state."""

    _require_model(parameters)
    if isinstance(state, bool) or not isinstance(state, Integral):
        raise ObservableValidationError(
            "code", "latent_state", "LatentState.LOW (0) or LatentState.HIGH (1)"
        )
    code = int(state)
    if code == LatentState.LOW:
        return parameters.productive_probability_low
    if code == LatentState.HIGH:
        return parameters.productive_probability_high
    raise ObservableValidationError(
        "code", "latent_state", "LatentState.LOW (0) or LatentState.HIGH (1)"
    )


def productivity_probabilities(
    parameters: ModelParameters, latent_states: NDArray[np.uint8]
) -> NDArray[np.float64]:
    """Map each latent state to its aligned Bernoulli productivity probability."""

    _require_model(parameters)
    states = _require_binary_array(latent_states, field="latent_states")
    if states.ndim != 2:
        raise ObservableValidationError(
            "shape", "latent_states", "a two-dimensional (replications, horizon) array"
        )
    return np.where(
        states == LatentState.HIGH,
        parameters.productive_probability_high,
        parameters.productive_probability_low,
    ).astype(np.float64, copy=False)


def content_means(
    parameters: ModelParameters,
    correct_answers: NDArray[np.uint8],
    productivity_indicators: NDArray[np.uint8],
) -> NDArray[np.float64]:
    r"""Return ``z * signal_mean * chi(answer)`` with explicit path broadcasting."""

    _require_model(parameters)
    answers = _require_binary_array(correct_answers, field="correct_answers", answer=True)
    if answers.ndim != 1:
        raise CorrectAnswerValidationError(
            "shape", "correct_answers", "a one-dimensional array of shape (replications,)"
        )
    productivity = _require_binary_array(productivity_indicators, field="productivity_indicators")
    if productivity.ndim != 2:
        raise ObservableValidationError(
            "shape",
            "productivity_indicators",
            "a two-dimensional (replications, horizon) array",
        )
    if productivity.shape[0] != answers.shape[0]:
        raise ObservableValidationError(
            "shape",
            "correct_answers,productivity_indicators",
            "matching replication axes",
        )
    signs = answer_signs(answers)
    return productivity.astype(np.float64) * parameters.signal_mean * signs[:, np.newaxis]


def generate_correct_answers(replications: int, *, rng: np.random.Generator) -> NDArray[np.uint8]:
    """Draw one uniformly distributed correct-answer code per replication."""

    if (
        isinstance(replications, bool)
        or not isinstance(replications, Integral)
        or replications <= 0
    ):
        raise ObservableValidationError("domain", "replications", "a positive integer")
    if not isinstance(rng, np.random.Generator):
        raise ObservableValidationError(
            "object", "answer_rng", "a caller-owned numpy.random.Generator"
        )
    return rng.integers(0, 2, size=int(replications), dtype=CORRECT_ANSWER_DTYPE)


def generate_productivity_indicators(
    parameters: ModelParameters,
    latent_states: NDArray[np.uint8],
    *,
    rng: np.random.Generator,
) -> NDArray[np.uint8]:
    """Draw all state-conditioned Bernoulli productivity indicators at once."""

    probabilities = productivity_probabilities(parameters, latent_states)
    if not isinstance(rng, np.random.Generator):
        raise ObservableValidationError(
            "object", "productivity_rng", "a caller-owned numpy.random.Generator"
        )
    return (rng.random(probabilities.shape) < probabilities).astype(PRODUCTIVITY_DTYPE)


def generate_content_signals(
    parameters: ModelParameters,
    correct_answers: NDArray[np.uint8],
    productivity_indicators: NDArray[np.uint8],
    *,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Draw all Gaussian content values from the dedicated content stream."""

    means = content_means(parameters, correct_answers, productivity_indicators)
    if not isinstance(rng, np.random.Generator):
        raise ObservableValidationError(
            "object", "content_rng", "a caller-owned numpy.random.Generator"
        )
    innovations = rng.standard_normal(means.shape)
    return np.asarray(means + parameters.signal_std * innovations, dtype=CONTENT_DTYPE)


def _validate_batch_inputs(
    configuration: ExecutableConfiguration,
    latent_states: NDArray[np.uint8],
    answer_rng: np.random.Generator,
    productivity_rng: np.random.Generator,
    content_rng: np.random.Generator,
) -> tuple[int, int]:
    replications, horizon = _require_configuration(configuration)
    states = _require_binary_array(
        latent_states,
        field="latent_states",
        shape=(replications, horizon),
    )
    if states.dtype != LATENT_STATE_DTYPE:
        # Kept explicit even though both canonical dtypes currently resolve to uint8.
        raise ObservableValidationError("dtype", "latent_states", str(LATENT_STATE_DTYPE))
    streams = {
        "answer_rng": answer_rng,
        "productivity_rng": productivity_rng,
        "content_rng": content_rng,
    }
    for field, stream in streams.items():
        if not isinstance(stream, np.random.Generator):
            raise ObservableValidationError(
                "object", field, "a caller-owned numpy.random.Generator"
            )
    if len({id(stream) for stream in streams.values()}) != len(streams):
        raise ObservableValidationError(
            "ownership",
            "answer_rng,productivity_rng,content_rng",
            "three distinct numpy.random.Generator objects",
        )
    return replications, horizon


def _owned_read_only(values: NDArray[np.generic]) -> NDArray[np.generic]:
    result = np.array(values, copy=True, order="C")
    result.flags.writeable = False
    return result


def generate_observable_paths(
    configuration: ExecutableConfiguration,
    latent_states: NDArray[np.uint8],
    *,
    answer_rng: np.random.Generator,
    productivity_rng: np.random.Generator,
    content_rng: np.random.Generator,
) -> ObservablePaths:
    r"""Generate one reusable ``(omega, z, x)`` batch.

    All configuration, latent-array, and stream checks run before any generator
    advances.  The three stream objects must be distinct.  The caller must keep
    the paired latent-state array if later truth-based evaluation needs it.
    """

    replications, _ = _validate_batch_inputs(
        configuration, latent_states, answer_rng, productivity_rng, content_rng
    )
    answers = generate_correct_answers(replications, rng=answer_rng)
    productivity = generate_productivity_indicators(
        configuration.model, latent_states, rng=productivity_rng
    )
    content = generate_content_signals(configuration.model, answers, productivity, rng=content_rng)
    return ObservablePaths(
        correct_answers=_owned_read_only(answers),  # type: ignore[arg-type]
        productivity_indicators=_owned_read_only(productivity),  # type: ignore[arg-type]
        content_signals=_owned_read_only(content),  # type: ignore[arg-type]
    )


__all__ = [
    "CONTENT_DTYPE",
    "CORRECT_ANSWER_DTYPE",
    "PRODUCTIVITY_DTYPE",
    "CorrectAnswer",
    "CorrectAnswerValidationError",
    "ObservablePaths",
    "ObservableValidationError",
    "answer_sign",
    "answer_signs",
    "content_means",
    "generate_content_signals",
    "generate_correct_answers",
    "generate_observable_paths",
    "generate_productivity_indicators",
    "productivity_probabilities",
    "state_productivity_probability",
]
