# Overthinking simulation: observable and answer layers

This package contains the frozen notation and parameter contract, executable two-state latent
process, exogenous observable generation, and deterministic answer layer. It does not yet
implement productivity filtering, continuation values, or stopping decisions.

Python 3.12 or later is required. From this directory, install the development environment and
run the complete implemented-phase gate with:

```powershell
python -m pip install -e ".[dev]"
overthinking-phase0
```

The command retains its historical Phase 0 name and now runs the complete Phase 0-3 suite. For the
exact reviewed direct dependency versions, use `requirements.lock` before the editable install.
The compatible ranges in `pyproject.toml` remain the package metadata for future updates.

The individual canonical checks are:

```powershell
python -m pytest
ruff check .
ruff format --check .
python -m overthinking_sim.notation_audit --check
```

Regenerate the notation glossary after an intentional registry change with:

```powershell
python -m overthinking_sim.notation_audit --write
```

Ordinary configurations load through `load_executable_configuration`. The named
`volatility_zero_limit` fixture is intentionally accepted only by `load_limit_case`; it does not
define a Phase 1 transition process.

## Latent-process API

`LatentState.LOW` is encoded as `0` and `LatentState.HIGH` as `1`. Transition-matrix rows and
columns both use `(LOW, HIGH)` order. Generated arrays have shape `(replications, horizon)`, use
`numpy.uint8`, and contain only these two values. Column zero is `theta_1`; column one is the first
transition result `theta_2`. Consequently, `horizon=1` samples initialization and no transition.

The caller owns all random-number state. A minimal reproducible run is:

```python
from pathlib import Path

import numpy as np

from overthinking_sim import (
    compute_answer_paths,
    generate_latent_paths,
    generate_observable_paths,
    load_executable_configuration,
)

configuration = load_executable_configuration(Path("tests/fixtures/parameters/interior.yaml"))
seed_sequence = np.random.SeedSequence(configuration.runtime.seed)
children = seed_sequence.spawn(4)
latent_rng, answer_rng, productivity_rng, content_rng = map(np.random.default_rng, children)
states = generate_latent_paths(configuration, rng=latent_rng)
observables = generate_observable_paths(
    configuration,
    states,
    answer_rng=answer_rng,
    productivity_rng=productivity_rng,
    content_rng=content_rng,
)
answers = compute_answer_paths(configuration, observables)

assert states.shape == (
    configuration.runtime.replications,
    configuration.runtime.horizon,
)
```

For multiple independent stochastic cases, spawn named child streams from one `SeedSequence` and
record their `spawn_key` values. Reusing an already-advanced generator intentionally produces new
draws. Sampling code never seeds or samples from NumPy's legacy global random state.

## Observable API

`CorrectAnswer.B` is encoded as `0` and `CorrectAnswer.A` as `1`; their deterministic signs are
`-1.0` and `+1.0`. `ObservablePaths` contains exactly:

- `correct_answers`: shape `(replications,)`, `uint8`, one answer fixed per path;
- `productivity_indicators`: shape `(replications, horizon)`, `uint8`; and
- `content_signals`: shape `(replications, horizon)`, `float64`.

Productivity is Bernoulli with the low- or high-state probability at the same aligned cell.
Content is Gaussian with standard deviation `signal_std`; its mean is zero for a null cell and
`+/- signal_mean` for a productive cell according to the path answer. Null content remains genuine
Gaussian data—it is not erased or leakage-weighted during generation.

The canonical child-stream order is latent state, correct answer, productivity, content. The
three observable generators must be distinct objects, and invalid calls are rejected before any
stream advances. Generated arrays own their storage and are read-only. Generate a batch once and
pass that identical `ObservablePaths` object to later agents and leakage comparisons.

## Answer-layer API

`compute_answer_paths(configuration, observables)` is deterministic and accepts no RNG. At each
step it computes:

```text
weight              = z + alpha * (1 - z)
weighted content    = weight * x
accumulator          = cumulative sum of weighted content
answer confidence    = logistic(2 * mu * accumulator / sigma**2)
productive count     = cumulative sum of z
variance multiplier  = N + alpha**2 * (step - N)
```

The action is `A` exactly when the accumulator is strictly positive. Exact, positive-zero, and
negative-zero ties all choose `B`. Answer confidence, realized correctness, and analytic
conditional accuracy are separate result fields.

For `D > 0`, the result reports signal-to-noise `N / sqrt(D)` and conditional-accuracy target
`Phi((mu / sigma) * N / sqrt(D))`. When `alpha == 0` and a prefix has no productive signal,
`D == 0`: confidence is exactly one half, the tie action is `B`, the applicability mask is false,
and both analytic fields are `NaN`. No epsilon or prior-average substitute is used.

Every `AnswerPaths` field has shape `(replications, horizon)`. Counts use `int64`; actions use
`uint8`; applicability and correctness use Boolean arrays; all other fields use `float64`.
Returned arrays own their storage and are read-only. `ObservablePaths` does not carry parameter
provenance, so callers must pair it with the same signal parameters that generated it.
