r"""Observable generation from a validated configuration and latent-state paths.

One correct answer is drawn per replication.  Productivity indicators and
content signals have the same ``(replications, horizon)`` axes as the supplied
latent-state array, with column zero representing reasoning step one.  Each
random layer is owned by a distinct caller-provided NumPy generator.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from numbers import Integral

import numpy as np
from numpy.typing import NDArray

from overthinking_sim.parameters import (
    ExecutableConfiguration,
    LimitOnlyConfigurationError,
    ModelParameters,
)
from overthinking_sim.process import LATENT_STATE_DTYPE, LatentState, LatentStateValidationError


class CorrectAnswer(IntEnum):
    """Numeric encoding of the path-level correct answer."""

    B = 0
    A = 1


CORRECT_ANSWER_DTYPE = np.dtype(np.uint8)
"""Data type of :attr:`ObservablePaths.correct_answers`."""

PRODUCTIVITY_DTYPE = np.dtype(np.uint8)
"""Data type of :attr:`ObservablePaths.productivity_indicators`."""

CONTENT_SIGNAL_DTYPE = np.dtype(np.float64)
"""Data type of :attr:`ObservablePaths.content_signals`."""


class AnswerValidationError(ValueError):
    """An answer value or array violates the canonical ``B=0, A=1`` encoding."""


class ObservableValidationError(ValueError):
    """An observable or latent path array violates the Phase 2 contract."""


@dataclass(frozen=True, slots=True)
class ObservablePaths:
    """A reusable batch of exogenous paths.

    ``correct_answers`` has shape ``(replications,)`` and ``uint8`` dtype.
    ``productivity_indicators`` and ``content_signals`` both have shape
    ``(replications, horizon)`` and respectively use ``uint8`` and ``float64``.
    The structure is immutable; consumers must also treat its arrays as shared,
    read-only common-path input.
    """

    correct_answers: NDArray[np.uint8]
    productivity_indicators: NDArray[np.uint8]
    content_signals: NDArray[np.float64]


def _require_model(parameters: ModelParameters) -> None:
    if not isinstance(parameters, ModelParameters):
        raise TypeError("parameters must be a validated ModelParameters instance")


def _require_configuration(configuration: ExecutableConfiguration) -> None:
    if isinstance(configuration, ExecutableConfiguration):
        _require_model(configuration.model)
        if configuration.model.volatility <= 0.0:
            raise LimitOnlyConfigurationError(
                "limit_only",
                "volatility",
                configuration.model.volatility,
                "0 < volatility <= 1 under the executable-domain rule; "
                "v=0 is analytic-limit metadata",
            )
        return
    model = getattr(configuration, "model", None)
    if isinstance(model, ModelParameters) and model.volatility <= 0.0:
        raise LimitOnlyConfigurationError(
            "limit_only",
            "volatility",
            model.volatility,
            "0 < volatility <= 1 under the executable-domain rule; v=0 is analytic-limit metadata",
        )
    raise TypeError("configuration must be a validated ExecutableConfiguration instance")


def _answer_index(answer: CorrectAnswer | int) -> int:
    expected = "expected CorrectAnswer.B (0) or CorrectAnswer.A (1)"
    if isinstance(answer, bool) or not isinstance(answer, Integral):
        raise AnswerValidationError(f"correct answer received {answer!r}; {expected}")
    index = int(answer)
    if index not in (CorrectAnswer.B, CorrectAnswer.A):
        raise AnswerValidationError(f"correct answer received {answer!r}; {expected}")
    return index


def _state_index(state: LatentState | int) -> int:
    if isinstance(state, bool) or not isinstance(state, Integral):
        raise LatentStateValidationError(
            f"latent state received {state!r}; expected LatentState.LOW (0) or LatentState.HIGH (1)"
        )
    index = int(state)
    if index not in (LatentState.LOW, LatentState.HIGH):
        raise LatentStateValidationError(
            f"latent state received {state!r}; expected LatentState.LOW (0) or LatentState.HIGH (1)"
        )
    return index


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
        raise ObservableValidationError(
            f"{field} must have rank {ndim}; received shape {value.shape}"
        )
    if value.dtype != dtype:
        raise ObservableValidationError(f"{field} must have dtype {dtype}; received {value.dtype}")
    if not np.all((value == 0) | (value == 1)):
        raise ObservableValidationError(f"{field} must contain only canonical codes 0 and 1")
    return value


def _require_answers(answers: object) -> NDArray[np.uint8]:
    try:
        result = _require_array(
            answers,
            field="correct_answers",
            dtype=CORRECT_ANSWER_DTYPE,
            ndim=1,
        )
    except ObservableValidationError as exc:
        raise AnswerValidationError(str(exc)) from exc
    return result  # type: ignore[return-value]


def _require_productivity(productivity: object) -> NDArray[np.uint8]:
    return _require_array(
        productivity,
        field="productivity_indicators",
        dtype=PRODUCTIVITY_DTYPE,
        ndim=2,
    )  # type: ignore[return-value]


def _require_latent_array(latent_states: object) -> NDArray[np.uint8]:
    return _require_array(
        latent_states,
        field="latent_states",
        dtype=LATENT_STATE_DTYPE,
        ndim=2,
    )  # type: ignore[return-value]


def answer_sign(answer: CorrectAnswer | int) -> float:
    r"""Map :math:`\mathsf B` to ``-1.0`` and :math:`\mathsf A` to ``+1.0``."""

    return 1.0 if _answer_index(answer) == CorrectAnswer.A else -1.0


def answer_signs(correct_answers: NDArray[np.uint8]) -> NDArray[np.float64]:
    """Vectorize :func:`answer_sign` while preserving answer order."""

    answers = _require_answers(correct_answers)
    return np.where(answers == CorrectAnswer.A, 1.0, -1.0).astype(CONTENT_SIGNAL_DTYPE, copy=False)


def state_productivity_probability(
    parameters: ModelParameters,
    state: LatentState | int,
) -> float:
    r"""Return :math:`\rho_L` for ``LOW`` or :math:`\rho_H` for ``HIGH``."""

    _require_model(parameters)
    if _state_index(state) == LatentState.LOW:
        return parameters.productive_probability_low
    return parameters.productive_probability_high


def productivity_probabilities(
    parameters: ModelParameters,
    latent_states: NDArray[np.uint8],
) -> NDArray[np.float64]:
    r"""Map aligned latent states to the canonical :math:`\rho_L,\rho_H` array."""

    _require_model(parameters)
    states = _require_latent_array(latent_states)
    return np.where(
        states == LatentState.HIGH,
        parameters.productive_probability_high,
        parameters.productive_probability_low,
    ).astype(CONTENT_SIGNAL_DTYPE, copy=False)


def content_means(
    parameters: ModelParameters,
    correct_answers: NDArray[np.uint8],
    productivity_indicators: NDArray[np.uint8],
) -> NDArray[np.float64]:
    r"""Return ``z[r,s] * mu * chi(answer[r])`` in path-array order."""

    _require_model(parameters)
    answers = _require_answers(correct_answers)
    productivity = _require_productivity(productivity_indicators)
    if answers.shape[0] != productivity.shape[0]:
        raise ObservableValidationError(
            "correct_answers and productivity_indicators must have the same replication count"
        )
    return productivity.astype(CONTENT_SIGNAL_DTYPE, copy=False) * (
        parameters.signal_mean * answer_signs(answers)[:, np.newaxis]
    )


def _validate_rngs(
    answer_rng: object,
    productivity_rng: object,
    content_rng: object,
) -> tuple[np.random.Generator, np.random.Generator, np.random.Generator]:
    streams = {
        "answer_rng": answer_rng,
        "productivity_rng": productivity_rng,
        "content_rng": content_rng,
    }
    for name, stream in streams.items():
        if not isinstance(stream, np.random.Generator):
            raise TypeError(f"{name} must be a caller-owned numpy.random.Generator")
    if len({id(stream) for stream in streams.values()}) != len(streams):
        raise ObservableValidationError(
            "answer_rng, productivity_rng, and content_rng must be three distinct generator objects"
        )
    return answer_rng, productivity_rng, content_rng  # type: ignore[return-value]


def generate_observable_paths(
    configuration: ExecutableConfiguration,
    latent_states: NDArray[np.uint8],
    *,
    answer_rng: np.random.Generator,
    productivity_rng: np.random.Generator,
    content_rng: np.random.Generator,
) -> ObservablePaths:
    r"""Generate one reusable batch of :math:`(\omega,z_s,x_s)` paths.

    All configuration, array, and generator checks finish before any random
    stream advances.  The latent input is inspected but never mutated or
    regenerated.  Sampling is vectorized over the complete relevant axis.
    """

    _require_configuration(configuration)
    states = _require_latent_array(latent_states)
    expected_shape = (
        configuration.runtime.replications,
        configuration.runtime.horizon,
    )
    if states.shape != expected_shape:
        raise ObservableValidationError(
            f"latent_states must have configured shape {expected_shape}; received {states.shape}"
        )
    answers_stream, productivity_stream, content_stream = _validate_rngs(
        answer_rng, productivity_rng, content_rng
    )

    answers = answers_stream.integers(
        CorrectAnswer.B,
        CorrectAnswer.A + 1,
        size=configuration.runtime.replications,
        dtype=CORRECT_ANSWER_DTYPE,
    )
    probabilities = productivity_probabilities(configuration.model, states)
    productivity = (productivity_stream.random(expected_shape) < probabilities).astype(
        PRODUCTIVITY_DTYPE, copy=False
    )
    means = content_means(configuration.model, answers, productivity)
    content = means + configuration.model.signal_std * content_stream.standard_normal(
        expected_shape
    )

    return ObservablePaths(
        correct_answers=answers,
        productivity_indicators=productivity,
        content_signals=content,
    )


__all__ = [
    "CONTENT_SIGNAL_DTYPE",
    "CORRECT_ANSWER_DTYPE",
    "PRODUCTIVITY_DTYPE",
    "AnswerValidationError",
    "CorrectAnswer",
    "ObservablePaths",
    "ObservableValidationError",
    "answer_sign",
    "answer_signs",
    "content_means",
    "generate_observable_paths",
    "productivity_probabilities",
    "state_productivity_probability",
]
