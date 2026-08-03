# Overthinking simulation: Phase 1

This package contains the frozen notation and parameter contract plus the executable two-state
latent productivity process. It does not yet generate productivity indicators, content, beliefs,
or stopping decisions.

Python 3.12 or later is required. From this directory, install the development environment and
run the complete Phase 1 gate with:

```powershell
python -m pip install -e ".[dev]"
overthinking-phase0
```

The command retains its historical Phase 0 name and now runs the complete Phase 1 suite. For the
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

from overthinking_sim import generate_latent_paths, load_executable_configuration

configuration = load_executable_configuration(Path("tests/fixtures/parameters/interior.yaml"))
seed_sequence = np.random.SeedSequence(configuration.runtime.seed)
rng = np.random.default_rng(seed_sequence)
states = generate_latent_paths(configuration, rng=rng)

assert states.shape == (
    configuration.runtime.replications,
    configuration.runtime.horizon,
)
```

For multiple independent stochastic cases, spawn named child streams from one `SeedSequence` and
record their `spawn_key` values. Reusing an already-advanced generator intentionally produces new
draws. The process never seeds or samples from NumPy's legacy global random state.
