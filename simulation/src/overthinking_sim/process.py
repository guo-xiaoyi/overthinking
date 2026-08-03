r"""Latent two-state Markov process.

States and both transition-matrix axes use ``(LOW, HIGH)`` order.  A generated
array has shape ``(replications, horizon)`` and column zero is :math:`\theta_1`.
All randomness belongs to the caller-provided :class:`numpy.random.Generator`.
"""

from __future__ import annotations

from enum import IntEnum
from numbers import Integral

import numpy as np
from numpy.typing import NDArray

from overthinking_sim.parameters import (
    ExecutableConfiguration,
    LimitOnlyConfigurationError,
    ModelParameters,
)


class LatentState(IntEnum):
    """Numeric encoding of the paper's latent productivity states."""

    LOW = 0
    HIGH = 1


LATENT_STATE_ORDER = (LatentState.LOW, LatentState.HIGH)
"""Row and column order used by :func:`transition_matrix`."""

LATENT_STATE_DTYPE = np.dtype(np.uint8)
"""Data type returned by :func:`generate_latent_paths`."""


class LatentStateValidationError(ValueError):
    """A scalar state is not exactly ``LOW`` or ``HIGH``."""


def _require_executable_model(parameters: ModelParameters) -> None:
    """Reject the analytic ``v downarrow 0`` metadata at every process entry point."""

    if not isinstance(parameters, ModelParameters):
        raise TypeError("parameters must be a validated ModelParameters instance")
    if parameters.volatility <= 0.0:
        raise LimitOnlyConfigurationError(
            "limit_only",
            "volatility",
            parameters.volatility,
            "0 < volatility <= 1 under the executable-domain rule; v=0 is analytic-limit metadata",
        )


def _state_index(state: LatentState | int) -> int:
    """Return a matrix index without coercing booleans, floats, or other values."""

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


def next_high_probability(parameters: ModelParameters, current_state: LatentState | int) -> float:
    r"""Return ``Pr(theta[s+1] = HIGH | theta[s])``.

    For ``LOW`` this is :math:`\phi_L`; for ``HIGH`` it is
    :math:`1-\phi_H`.  The transition probabilities are the canonical values
    derived from :math:`(v, \bar\nu)` by the Phase 0 parameter loader.
    """

    _require_executable_model(parameters)
    state = _state_index(current_state)
    if state == LatentState.LOW:
        return parameters.low_to_high_probability
    return 1.0 - parameters.high_to_low_probability


def transition_matrix(parameters: ModelParameters) -> NDArray[np.float64]:
    r"""Return the two-state kernel in ``(LOW, HIGH)`` row/column order.

    The matrix is built directly from canonical :math:`\phi_L` and
    :math:`\phi_H`.  Values are never clipped, rounded, or renormalized.  Its
    second eigenvalue is the stored persistence :math:`\lambda=1-v`.
    """

    _require_executable_model(parameters)
    phi_low_to_high = parameters.low_to_high_probability
    phi_high_to_low = parameters.high_to_low_probability
    return np.array(
        (
            (1.0 - phi_low_to_high, phi_low_to_high),
            (phi_high_to_low, 1.0 - phi_high_to_low),
        ),
        dtype=np.float64,
    )


def generate_latent_paths(
    configuration: ExecutableConfiguration,
    *,
    rng: np.random.Generator,
) -> NDArray[np.uint8]:
    r"""Generate latent-state paths from a validated executable configuration.

    Sampling is vectorized across replications.  The only Python loop advances
    the dependent time axis.  ``states[:, 0]`` contains :math:`\theta_1`, so a
    horizon of one samples initialization but performs no transition.
    """

    if not isinstance(configuration, ExecutableConfiguration):
        model = getattr(configuration, "model", None)
        if isinstance(model, ModelParameters) and model.volatility <= 0.0:
            _require_executable_model(model)
        raise TypeError("configuration must be a validated ExecutableConfiguration instance")
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a caller-owned numpy.random.Generator")

    kernel = transition_matrix(configuration.model)
    replications = configuration.runtime.replications
    horizon = configuration.runtime.horizon
    states = np.empty((replications, horizon), dtype=LATENT_STATE_DTYPE)

    states[:, 0] = (rng.random(replications) < configuration.initial_high_probability).astype(
        LATENT_STATE_DTYPE, copy=False
    )

    for time_index in range(1, horizon):
        previous_states = states[:, time_index - 1]
        probability_high = kernel[previous_states, LatentState.HIGH]
        states[:, time_index] = (rng.random(replications) < probability_high).astype(
            LATENT_STATE_DTYPE, copy=False
        )

    return states


__all__ = [
    "LATENT_STATE_DTYPE",
    "LATENT_STATE_ORDER",
    "LatentState",
    "LatentStateValidationError",
    "generate_latent_paths",
    "next_high_probability",
    "transition_matrix",
]
