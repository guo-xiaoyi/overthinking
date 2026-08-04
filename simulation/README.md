# Overthinking simulation: Phase 3

This package contains the frozen parameter contract, executable two-state latent process,
exogenous observable generator, and deterministic answer layer. It does not yet calculate
productivity-filter beliefs, continuation values, stopping decisions, or late-stopping outcomes.

Python 3.12 or later is required. From this directory, install the reviewed direct dependencies
and editable package, then run the complete gate:

```powershell
py -3.13 -m pip install -r requirements.lock
py -3.13 -m pip install -e . --no-deps
py -3.13 -m overthinking_sim.phase0_check
```

The command retains its historical Phase 0 name but runs all tests through Phase 3, Ruff lint and
format checks, and the notation audit. The individual commands are:

```powershell
py -3.13 -m pytest
py -3.13 -m ruff check .
py -3.13 -m ruff format --check .
py -3.13 -m overthinking_sim.notation_audit --check
```

Ordinary configurations load through `load_executable_configuration`. The
`volatility_zero_limit` fixture is analytic metadata accepted only by `load_limit_case`; process,
observable, and answer-layer entry points do not execute it.

## Latent and observable contracts

`LatentState.LOW` is `0` and `LatentState.HIGH` is `1`. Transition-matrix rows and columns use
`(LOW, HIGH)` order. Generated latent arrays have shape `(replications, horizon)`, dtype
`numpy.uint8`, and column zero is `theta_1`.

`CorrectAnswer.B` is `0`, has sign `-1.0`, and represents \(\mathsf B\).
`CorrectAnswer.A` is `1`, has sign `+1.0`, and represents \(\mathsf A\). One answer is drawn per
replication and remains fixed over its path. `ObservablePaths` is a frozen, slotted container with
aligned arrays:

| Field | Shape | dtype |
|---|---:|---|
| `correct_answers` | `(replications,)` | `numpy.uint8` |
| `productivity_indicators` | `(replications, horizon)` | `numpy.uint8` |
| `content_signals` | `(replications, horizon)` | `numpy.float64` |

At position `(r, s)`, productivity obeys
`Pr(z=1 | LOW) = productive_probability_low` and
`Pr(z=1 | HIGH) = productive_probability_high`. Content is
`x = z * signal_mean * answer_sign + signal_std * standard_normal`. Null content therefore remains
a genuine mean-zero Gaussian draw; it is not replaced by zero or leakage-weighted until the answer
layer consumes it.

## Answer-layer contract

For leakage \(\alpha\), the deterministic answer layer calculates

\[
\widetilde x_s=[z_s+\alpha(1-z_s)]x_s,\qquad
y_s^\alpha=\sum_{t\le s}\widetilde x_t,
\]

\[
N_s=\sum_{t\le s}z_t,\qquad
D_s^\alpha=N_s+\alpha^2(s-N_s),
\]

and

\[
q_s^\alpha=\operatorname{logistic}\!\left(\frac{2\mu}{\sigma^2}y_s^\alpha\right).
\]

`AnswerPaths` is a frozen, slotted container whose arrays are defensive copies marked
non-writeable. Every field has shape `(replications, horizon)` and column zero is the result after
step one; the conceptual step-zero values are not stored.

| Field | Meaning | dtype |
|---|---|---|
| `weighted_content_signals` | \(\widetilde x_s\) | `numpy.float64` |
| `productive_counts` | \(N_s\) | `numpy.int64` |
| `effective_variance_steps` | \(D_s^\alpha\) | `numpy.float64` |
| `leaky_accumulators` | \(y_s^\alpha\) | `numpy.float64` |
| `answer_beliefs` | \(q_s^\alpha\) | `numpy.float64` |
| `chosen_actions` | `CorrectAnswer` code | `numpy.uint8` |

An accumulator chooses `CorrectAnswer.A` only when it is strictly positive. Negative values,
`+0.0`, and `-0.0` choose `CorrectAnswer.B`. For positive effective variance, the public analytic
accuracy target is

\[
\Phi\!\left(\frac{\mu}{\sigma}\frac{N_s}{\sqrt{D_s^\alpha}}\right).
\]

At `alpha = 0, N = 0`, the accumulator is deterministically tied. The signal-to-noise helper
returns zero and `prior_averaged_conditional_accuracy` returns one half under the uniform answer
prior. This does not mean each fixed-answer path has accuracy one half: the fixed tie is correct
for `B` and incorrect for `A`.

`compute_answer_paths` owns no random generator, never regenerates observables, and does not mutate
its inputs. `ObservablePaths` carries no signal-parameter provenance metadata, so the caller must
pair it with the same configuration that generated it; Phase 3 can validate shape, dtype, codes,
and finiteness but cannot reconstruct that provenance.

## Named streams and pure Phase 2-to-Phase 3 use

The canonical child-stream order is latent state, correct answer, productivity, content. Generate
one observable batch, retain it, and transform that same object for every relevant leakage:

```python
from dataclasses import replace
from pathlib import Path

import numpy as np

from overthinking_sim import (
    compute_answer_paths,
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

interior_answers = compute_answer_paths(configuration, observables)
perfect_filter_answers = compute_answer_paths(
    replace(configuration, model=replace(configuration.model, leakage=0.0)),
    observables,
)
```

Changing leakage can alter weighting, effective variance, accumulators, beliefs, and actions, but
not productive counts or the retained observables. Changing conservatism or deliberation cost
changes no answer-layer field. Recreating a batch from a seed is not a substitute for sharing the
realized arrays.

Regenerate the notation glossary after an intentional registry change with:

```powershell
py -3.13 -m overthinking_sim.notation_audit --write
```
