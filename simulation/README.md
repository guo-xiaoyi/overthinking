# Overthinking simulation: Phase 2

This package contains the frozen parameter contract, the executable two-state latent process, and
the exogenous observable generator. It does not yet calculate accumulators, beliefs, answers,
filters, stopping decisions, or accuracy.

Python 3.12 or later is required. From this directory, install the reviewed direct dependencies
and editable package, then run the complete gate:

```powershell
py -3.13 -m pip install -r requirements.lock
py -3.13 -m pip install -e . --no-deps
py -3.13 -m overthinking_sim.phase0_check
```

The command retains its historical Phase 0 name but runs all Phase 0–2 tests, Ruff lint and format
checks, and the notation audit. The individual commands are:

```powershell
py -3.13 -m pytest
py -3.13 -m ruff check .
py -3.13 -m ruff format --check .
py -3.13 -m overthinking_sim.notation_audit --check
```

Ordinary configurations load through `load_executable_configuration`. The
`volatility_zero_limit` fixture is analytic metadata accepted only by `load_limit_case`; neither
latent nor observable generators execute it.

## Latent-process contract

`LatentState.LOW` is `0` and `LatentState.HIGH` is `1`. Transition-matrix rows and columns use
`(LOW, HIGH)` order. Generated arrays have shape `(replications, horizon)`, dtype `numpy.uint8`,
and column zero is `theta_1`. A horizon of one samples initialization and no transition.

## Observable contract

`CorrectAnswer.B` is `0`, has sign `-1.0`, and represents \(\mathsf B\).
`CorrectAnswer.A` is `1`, has sign `+1.0`, and represents \(\mathsf A\). One answer is drawn per
replication and remains fixed over its path.

`ObservablePaths` is a frozen, slotted container with aligned arrays:

| Field | Shape | dtype |
|---|---:|---|
| `correct_answers` | `(replications,)` | `numpy.uint8` |
| `productivity_indicators` | `(replications, horizon)` | `numpy.uint8` |
| `content_signals` | `(replications, horizon)` | `numpy.float64` |

At position `(r, s)`, productivity obeys
`Pr(z=1 | LOW) = productive_probability_low` and
`Pr(z=1 | HIGH) = productive_probability_high`. Content is
`x = z * signal_mean * answer_sign + signal_std * standard_normal`. Null content therefore remains
a genuine mean-zero Gaussian draw; it is not replaced by zero or leakage-weighted.

## Named streams and common-path reuse

The canonical child-stream order is latent state, correct answer, productivity, content. The
caller owns every generator and supplies three distinct observable generators by keyword:

```python
from pathlib import Path

import numpy as np

from overthinking_sim import (
    generate_latent_paths,
    generate_observable_paths,
    load_executable_configuration,
)

configuration = load_executable_configuration(Path("tests/fixtures/parameters/interior.yaml"))
children = np.random.SeedSequence(configuration.runtime.seed).spawn(4)

latent_states = generate_latent_paths(
    configuration,
    rng=np.random.default_rng(children[0]),
)
observables = generate_observable_paths(
    configuration,
    latent_states,
    answer_rng=np.random.default_rng(children[1]),
    productivity_rng=np.random.default_rng(children[2]),
    content_rng=np.random.default_rng(children[3]),
)
```

Generate this batch once and pass the same `observables` object to every later benchmark or biased
agent. Recreating a batch from a seed is not a substitute for sharing the realized arrays.
Changing leakage, conservatism, cost, or agent identity must not regenerate or alter this batch.
Reusing an already-advanced generator intentionally consumes new draws.

Regenerate the notation glossary after an intentional registry change with:

```powershell
py -3.13 -m overthinking_sim.notation_audit --write
```
