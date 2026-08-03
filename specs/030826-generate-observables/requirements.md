# Phase 2 - Generate Observables: Requirements

## Feature summary

Generate the exogenous observable data used by every later answer, filtering, stopping, and
comparative-static calculation. Phase 2 consumes the validated Phase 0 configuration and a Phase
1 latent-state array, draws one correct answer \(\omega\) per replication, and generates the
per-step productivity indicators \(z_s\) and content signals \(x_s\).

The public result is a typed `ObservablePaths` batch. Its arrays can be generated once and reused
unchanged by benchmark and conservative agents so differences in later outcomes are not caused by
different random paths.

This is Phase 2 in `Supporting materials/roadmap.md`. Phase 0 froze the parameter meanings and
domains, and Phase 1 established the latent-state encoding, path shape, time indexing, and
caller-owned RNG convention. This feature extends those contracts rather than redefining them.

## Context from the mission and theory

The correct answer is fixed within a replication and independent of its latent productivity path:

\[
\omega\in\{\mathsf A,\mathsf B\},
\qquad
\Pr(\omega=\mathsf A)=\Pr(\omega=\mathsf B)=\tfrac12.
\]

At every reasoning step, the latent state determines the success probability of a productive
draw:

\[
\Pr(z_s=1\mid\theta_s=H)=\rho_H,
\qquad
\Pr(z_s=1\mid\theta_s=L)=\rho_L,
\qquad
0<\rho_L<\rho_H<1.
\]

Conditional on productivity and the answer, content follows

\[
x_s\mid(z_s=1,\omega)
\sim \mathcal N\!\left(\mu\chi(\omega),\sigma^2\right),
\qquad
x_s\mid z_s=0
\sim \mathcal N(0,\sigma^2),
\]

where \(\chi(\mathsf A)=+1\), \(\chi(\mathsf B)=-1\), \(\mu>0\), and \(\sigma>0\).
The generated history through step \(s\) is the prefix
\(h_s=(z_1,x_1,\ldots,z_s,x_s)\). Phase 2 represents this history through aligned arrays; it does
not create a second list-of-records representation.

The simulation construction treats the answer draw, Bernoulli innovations, and Gaussian
innovations as mutually independent streams. Conditional on the supplied latent path, productivity
innovations are independent across replications and steps. Conditional on \((z,\omega)\), content
innovations are likewise independent across replications and steps.

## Decisions confirmed for this feature

- Scope is the full Phase 2 feature: draw \(\omega\), generate \(z\) conditional on \(\theta\),
  generate productive and null \(x\), and make the complete exogenous batch reusable.
- The Phase 3 answer layer is excluded. This feature does not compute \(y_s^\alpha\),
  \(q_s^\alpha\), \(N_s\), \(D_s^\alpha\), an action, or accuracy.
- The public result is a typed `ObservablePaths` batch rather than an unlabelled tuple.
- The public generator receives three distinct, keyword-only, caller-owned
  `numpy.random.Generator` objects named for correct-answer, productivity, and content draws.
- Stochastic validation uses deterministic identities and predeclared, sample-size-derived
  familywise bounds. Unexplained fixed tolerances are not sufficient.
- Common exogenous paths are preserved by generating one batch and passing that same batch to all
  later agents. Phase 2 must not regenerate paths according to leakage \(\alpha\), conservatism
  \(\gamma\), or agent identity.

## In scope

### R1. Add a focused observable-generation module

1. Implement reusable logic in `simulation/src/overthinking_sim/observables.py`.
2. Add focused tests in `simulation/tests/test_observables.py`. Tests may be split only when the
   observable contract remains easy to audit.
3. Export the stable observable types, encodings, mappings, and batch generator from
   `overthinking_sim.__init__`.
4. Consume `ExecutableConfiguration` and the Phase 1 latent-state representation. Do not add a
   second YAML loader, parameter object, latent-state enum, or horizon convention.
5. Keep generation under `src/`; notebooks may call the package but may not own any indispensable
   observable logic.
6. Add SciPy to the development/test dependency set if it is used for normal or chi-square
   validation quantiles, and pin the reviewed version in `requirements.lock`. It need not become a
   runtime dependency until reusable package code imports it.

### R2. Canonical correct-answer representation

Use one explicit numeric representation throughout the package:

- `CorrectAnswer.B = 0` represents \(\mathsf B\);
- `CorrectAnswer.A = 1` represents \(\mathsf A\);
- generated answer arrays have shape `(replications,)` and `numpy.uint8` dtype; and
- a deterministic answer-sign mapping returns `-1.0` for `B` and `+1.0` for `A`.

The answer is sampled once for each replication, not once for each step. Broadcasting its sign
over the time axis must be explicit. Booleans, floats, strings, and integer codes other than zero
and one are invalid inputs to scalar answer helpers and must not be silently coerced.

### R3. Typed `ObservablePaths` batch

Provide a frozen, slotted typed container with these normative fields:

| Field | Meaning | Shape | dtype |
|---|---|---:|---|
| `correct_answers` | one \(\omega\) per replication | `(replications,)` | `numpy.uint8` |
| `productivity_indicators` | \(z_s\) aligned with \(\theta_s\) | `(replications, horizon)` | `numpy.uint8` |
| `content_signals` | \(x_s\) aligned with \(z_s\) | `(replications, horizon)` | `numpy.float64` |

Generated arrays must own their data, retain singleton dimensions, and contain no object dtype.
The container structure is immutable. Consumers must treat its arrays as shared exogenous input
and must not mutate them. The implementation may set NumPy write-protection flags if that can be
done consistently without modifying the caller's latent array; regardless, later feature tests
must verify that consumers do not mutate the batch.

The batch does not include accumulators, beliefs, stopping decisions, summaries, or plots. The
caller retains the corresponding latent-state array for truth-based evaluation in later phases.

### R4. Validate the latent-state boundary

The batch generator accepts a Phase 1 array with exactly:

- shape `(configuration.runtime.replications, configuration.runtime.horizon)`;
- dtype `numpy.uint8`;
- values only `LatentState.LOW` (`0`) and `LatentState.HIGH` (`1`); and
- column zero representing \(\theta_1\).

Reject a wrong rank, shape, dtype, state value, non-array input, or limit-only configuration before
consuming any random draw. Never squeeze dimensions, broadcast an incorrectly shaped path, clip a
state, or regenerate latent states inside Phase 2. The input latent array must remain byte-for-byte
unchanged after generation, including on a raised exception.

### R5. Deterministic probability and mean mappings

Implement typed, testable deterministic mappings that sampling uses directly:

1. A scalar or vectorized state-to-productivity mapping with
   `LOW -> productive_probability_low` and
   `HIGH -> productive_probability_high`.
2. An answer-to-sign mapping with `A -> +1.0` and `B -> -1.0`.
3. A broadcast content-mean mapping

   \[
   m_{r,s}=z_{r,s}\,\mu\,\chi(\omega_r).
   \]

For every valid combination, the content target is therefore:

| `z` | answer | mean |
|---:|---|---:|
| `0` | `A` | \(0\) |
| `0` | `B` | \(0\) |
| `1` | `A` | \(+\mu\) |
| `1` | `B` | \(-\mu\) |

These mappings must read \(\rho_L\), \(\rho_H\), \(\mu\), and \(\sigma\) from the validated
Phase 0 `ModelParameters`. They must not accept contradictory raw parameter alternatives or use
leakage, conservatism, cost, volatility, or stationary probability in the mappings.

### R6. Generate correct answers

For `replications = R`, sample exactly one uniform binary answer for each path using the dedicated
correct-answer generator. The output must have shape `(R,)`, `uint8` dtype, and valid answer codes.

The answer draw must not depend on the latent-state values, horizon, \(\rho_L\), \(\rho_H\),
\(\mu\), \(\sigma\), \(\alpha\), \(\gamma\), or \(c\), except that the configuration supplies
the required replication count. Repeating an answer across steps must be done by broadcasting in
the mean calculation, not by drawing additional answers.

### R7. Generate productivity indicators

Construct a `float64` probability array from the supplied latent states:

\[
p_{r,s}=\begin{cases}
\rho_H,&\theta_{r,s}=H,\\
\rho_L,&\theta_{r,s}=L.
\end{cases}
\]

Draw one Bernoulli innovation per cell from the dedicated productivity generator and return a
`uint8` array of the same shape as the latent array. Sampling must be vectorized across both axes;
there is no state dependency that justifies a Python time loop in this phase.

Do not infer \(z_s\) from `x_s`, resample \(\theta_s\), or alter the configured probabilities.
Every `z` cell corresponds to the latent state at the same zero-based array position, representing
the same one-based reasoning step.

### R8. Generate content signals

Use the deterministic content-mean array and the dedicated content generator to draw

\[
x_{r,s}=m_{r,s}+\sigma\varepsilon_{r,s},
\qquad
\varepsilon_{r,s}\overset{\mathrm{iid}}\sim\mathcal N(0,1).
\]

Generate all content cells in one vectorized operation and return `float64`. The generator must
draw the same number of standard-normal innovations for a fixed `(replications, horizon)` shape
regardless of the realized answer or productivity pattern. This makes the Gaussian shock stream
matchable across parameter comparisons.

Null content is a genuine Gaussian draw centered at zero; it must not be replaced by zero,
dropped, or multiplied by leakage. Productive content receives only the signed mean shift in this
phase. No draw may be clipped, rounded, sign-corrected, or replaced after inspection.

### R9. Public batch-generation API

The stable API must have the following semantic contract, with final names allowed to vary only
slightly for package consistency:

```python
def generate_observable_paths(
    configuration: ExecutableConfiguration,
    latent_states: numpy.typing.NDArray[numpy.uint8],
    *,
    answer_rng: numpy.random.Generator,
    productivity_rng: numpy.random.Generator,
    content_rng: numpy.random.Generator,
) -> ObservablePaths: ...
```

The function must:

1. validate the complete configuration, latent array, and all RNG arguments before sampling;
2. require three distinct generator objects and reject reuse of the same object under multiple
   stream names;
3. sample answers, then productivity, then content only from their respective named streams;
4. return a self-consistent batch with the shapes and dtypes in R3;
5. leave the supplied latent array and configuration unchanged; and
6. avoid exposing incidental NumPy draw layout as a cross-version compatibility promise.

The implementation may use private sampling helpers or stable public lower-level generators, but
there must be one primary batch entry point. A partial output must never be returned after an
error.

### R10. RNG ownership, named streams, and reproducibility

1. Every sampling operation uses only its caller-owned `numpy.random.Generator`.
2. Observable code must not call `numpy.random.seed`, module-level NumPy sampling functions,
   Python's `random` module, or construct hidden replacement generators.
3. Canonical orchestration creates one `SeedSequence` from `configuration.runtime.seed` and assigns
   stable child positions in this order: latent state, correct answer, productivity, content.
4. The names, child `spawn_key` values, master seed, NumPy version, and configuration name must be
   recorded with retained Phase 2 evidence.
5. Equivalent fresh seed-sequence metadata and inputs reproduce equal arrays under the reviewed
   NumPy version. Reusing an already-advanced generator intentionally consumes new draws.
6. Changing one stream must affect only the field it owns and fields downstream of it. In
   particular, changing the content stream cannot alter answers or productivity; changing the
   productivity stream cannot alter answers.
7. Changing \(\alpha\), \(\gamma\), or \(c\) while using equivalent inputs and fresh streams must
   leave the complete observable batch unchanged.
8. Later agent comparisons must reuse the realized arrays. They must not recreate a batch from the
   same seed as a substitute for passing the same data.

Appending later stream names to the canonical plan is allowed. Existing stream positions must not
be silently renumbered because that would break reviewed common-path metadata.

### R11. Vectorization and performance boundary

- Correct-answer sampling is vectorized over replications.
- Productivity and content sampling are vectorized over the full path shape.
- No Python loop may sample individual paths or time steps.
- Temporary arrays may have path shape, but the implementation must not build per-cell Python
  objects or a duplicated list-of-records history.
- A platform-specific timing threshold is not merge-blocking. Structural vectorization plus a
  representative full-fixture run is sufficient at this phase.

### R12. Documentation, evidence, and non-regression

1. Update `simulation/README.md` with the answer encoding, array shapes, observable distributions,
   named-stream example, and common-path reuse rule.
2. Create `simulation/review/phase2-evidence.md` during implementation with versions, commands,
   test totals, stream metadata, sample sizes, estimates, analytic bounds, and the exit decision.
3. Run all Phase 0 and Phase 1 tests unchanged and keep the notation audit green.
4. Do not assign a final supported status to any formal claim. Phase 2 validates data-generation
   primitives; the conditional accumulator law and accuracy formula belong to Phase 3.
5. Do not create notebooks, plots, or durable result datasets in this phase. The evidence note may
   contain compact validation tables needed for the merge decision.

## Out of scope

- The leaky accumulator \(y_s^\alpha\), answer belief \(q_s^\alpha\), productive count \(N_s\),
  effective variance \(D_s^\alpha\), sign choice, and conditional accuracy formula (Phase 3).
- Bayesian or conservative productivity filters (Phase 4).
- Continuation values, thresholds, stopping rules, dynamic programming, agent comparisons, or
  later comparative statics.
- Regenerating or changing the Phase 1 latent process.
- Applying leakage to null content or conservatism to productivity draws.
- A second path-table, pandas, plotting, notebook, or persistent result-storage layer.
- Executing the analytic-only \(v=0\) configuration.
- Adding alternative content distributions or the misleading-signal extension mentioned in the
  theory footnote.

## Phase 2 completion rule

Phase 2 is complete only when the package returns a correctly typed, aligned, reproducible
`ObservablePaths` batch; answer frequencies, conditional productivity frequencies, and conditional
Gaussian means and variances agree with their analytic targets under the predeclared validation
protocol; common-path and stream-isolation tests pass; and the complete Phase 0/1 gate remains
green. Completion authorizes Phase 3 to consume the retained \((\omega,z,x)\) arrays without
regenerating them.
