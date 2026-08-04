# Phase 3 - Implement the Answer Layer: Requirements

## Feature summary

Implement the deterministic sampling/answer layer that converts a retained Phase 2
`ObservablePaths` batch into leaky evidence, an answer accumulator, answer confidence, stepwise
choices, and the sufficient statistics used to state the conditional Gaussian law and accuracy
formula.

Phase 3 consumes one already-realized exogenous batch. It must not redraw the correct answer,
productivity indicators, content signals, or latent states. This preserves common paths when the
same observations are evaluated at different leakage values and later when benchmark and
conservative stopping rules are compared.

The public API contains both small, typed mathematical primitives and one typed composed result.
The primitives make each equation independently auditable; the composed result gives later
filtering, stopping, summary, and plotting code one aligned path representation.

This is Phase 3 in `Supporting materials/roadmap.md`. It extends the Phase 0 notation contract and
the planned Phase 2 observable contract without redefining their encodings, parameter domains,
array axes, or RNG ownership.

## Context from the mission and theory

For each step, the answer layer applies the leakage weight

\[
w_s^\alpha=z_s+\alpha(1-z_s)
\]

to the observed content signal and accumulates

\[
\widetilde x_s=w_s^\alpha x_s,
\qquad
y_s^\alpha=\sum_{t\le s}\widetilde x_t,
\qquad
y_0^\alpha=0.
\]

A productive signal always has unit weight. A null signal has weight \(\alpha\), where
\(\alpha\in[0,1]\). The accumulator induces confidence in answer \(\mathsf A\):

\[
q_s^\alpha=
\operatorname{logistic}\!\left(\frac{2\mu}{\sigma^2}y_s^\alpha\right).
\]

The stepwise action uses the committed sign rule

\[
a_s=\mathsf A \quad\Longleftrightarrow\quad y_s^\alpha>0,
\]

with an exact tie assigned to \(\mathsf B\).

The productive count, effective variance multiplier, and signal-to-noise statistic are

\[
N_s=\sum_{t\le s}z_t,
\qquad
D_s^\alpha=N_s+\alpha^2(s-N_s),
\qquad
\xi_s^\alpha=\frac{N_s}{\sqrt{D_s^\alpha}}.
\]

Whenever \(D_s^\alpha>0\), the target conditional law and accuracy are

\[
y_s^\alpha\mid(\omega,N_s)
\sim
\mathcal N\!\left(\mu\chi(\omega)N_s,\sigma^2D_s^\alpha\right),
\]

\[
\Pr(a_s=\omega\mid\omega,N_s)
=
\Phi\!\left(\frac{\mu}{\sigma}\xi_s^\alpha\right).
\]

Here `CorrectAnswer.A = 1`, `CorrectAnswer.B = 0`, \(\chi(\mathsf A)=+1\), and
\(\chi(\mathsf B)=-1\), as fixed by Phase 2.

### Degenerate zero-information prefix

The formulas require an explicit boundary convention when \(\alpha=0\) and \(N_s=0\). At such a
prefix, \(D_s^0=0\) and the accumulator is deterministically zero. Therefore:

- \(q_s^0=1/2\);
- the exact tie rule chooses \(\mathsf B\);
- realized correctness is deterministic conditional on \(\omega\); and
- \(N_s/\sqrt{D_s^0}\) and the displayed conditional Gaussian accuracy formula are not defined as
  ordinary positive-variance expressions.

The implementation must expose an applicability mask and use `NaN` for the SNR and analytic
accuracy target at those cells. It must not replace the denominator with epsilon, report the
conditional accuracy as one half, or hide the tie asymmetry. The ex-ante accuracy under the
uniform answer prior is one half, but that separate marginal statement is not a substitute for
the conditional formula.

## Decisions confirmed for this feature

- Scope is the complete Phase 3 roadmap item: leakage weights, weighted content, accumulator,
  confidence, productive counts, effective variance, SNR, conditional accuracy target, sign
  choice, realized correctness, and validation of the leakage law and accuracy formula.
- The public API provides focused mathematical primitives plus one frozen, slotted
  `AnswerPaths` result.
- The composed API is deterministic and accepts the validated configuration and retained
  `ObservablePaths`; it accepts no RNG and generates no exogenous data.
- All result arrays represent steps \(s=1,\ldots,S\) with shape `(replications, horizon)`. The
  initial values at \(s=0\) are documented but are not added as an extra output column.
- Statistical validation combines exact pathwise identities and boundary checks with a
  predeclared, familywise-controlled seeded protocol for the conditional Gaussian law and
  accuracy formula.
- The zero-information boundary is flagged explicitly with an applicability mask and `NaN`
  analytic values.
- This phase validates answer-layer identities, not the later finite-window leakage lemma or any
  stopping-time comparative static.

## In scope

### R1. Add a focused answer-layer module

1. Implement reusable answer-layer logic in
   `simulation/src/overthinking_sim/answer_layer.py`.
2. Add focused tests in `simulation/tests/test_answer_layer.py`. Statistical tests may be split
   into `test_answer_layer_statistics.py` if that keeps the deterministic contract easy to audit.
3. Export only the stable types and public functions from `overthinking_sim.__init__`.
4. Reuse `ExecutableConfiguration`, `CorrectAnswer`, and `ObservablePaths`; do not introduce a
   second parameter loader, answer enum, observable container, or time-index convention.
5. Keep indispensable logic under `src/`. Notebooks and report code may consume this API but may
   not reimplement its equations.
6. Use SciPy's reviewed stable logistic and Gaussian-CDF routines if available under the Phase 2
   dependency contract. Do not add a home-grown approximation when a checked routine is already
   part of the technical stack.

### R2. Validate the deterministic input boundary

The primary composed function accepts exactly:

- an `ExecutableConfiguration`;
- an `ObservablePaths` instance generated or validly constructed under the Phase 2 contract; and
- no RNG, seed, latent-state array, filtering belief, stopping rule, or raw parameter override.

Before calculating a result, validate that:

1. every observable array has the Phase 2 shape and dtype;
2. the path shape equals `(configuration.runtime.replications,
   configuration.runtime.horizon)`;
3. correct-answer and productivity codes contain only their canonical values;
4. content signals are finite `float64` values;
5. the configuration is executable and its leakage, signal mean, and signal standard deviation
   retain their validated domains; and
6. singleton replication and horizon axes have not been squeezed.

Reject a wrong object, shape, rank, dtype, code, non-finite content value, or limit-only
configuration with an actionable answer-layer validation error. Do not coerce Python lists,
booleans, signed integers, or floats into canonical Phase 2 arrays. Validation must not mutate the
configuration or observable batch.

`ObservablePaths` does not carry parameter provenance. The caller is responsible for passing the
same validated signal parameters that generated the retained batch. Document this precondition;
do not infer \(\mu\) or \(\sigma\) from realized signals.

### R3. Deterministic leakage weights and weighted content

Provide typed primitives used directly by the composed function to calculate

\[
w_{r,s}^\alpha=z_{r,s}+\alpha(1-z_{r,s}),
\qquad
\widetilde x_{r,s}=w_{r,s}^\alpha x_{r,s}.
\]

Required behavior:

1. weights and weighted content have the input path shape and `float64` dtype;
2. productive cells have weight exactly `1.0` for every valid leakage value;
3. null cells have weight exactly `alpha`;
4. `alpha = 0` drops null content by multiplication while retaining the original observable
   signal unchanged;
5. `alpha = 1` assigns unit weight to every content signal;
6. no signal is randomly retained, resampled, clipped, rounded, or sign-corrected; and
7. changing conservatism, cost, volatility, or latent-state parameters cannot change these
   arrays when `(z, x, alpha)` is fixed.

The lower-level primitive may accept an explicit keyword-only leakage scalar for equation-level
testing, but it must apply the same finite type and closed-interval validation as the canonical
configuration. The primary composed function always uses `configuration.model.leakage`.

### R4. Stepwise accumulator

Calculate the cumulative sum across the time axis:

\[
y_{r,s}^\alpha=\sum_{t=1}^{s}\widetilde x_{r,t}.
\]

The accumulator must:

- have shape `(replications, horizon)` and `float64` dtype;
- use column zero for \(y_1^\alpha\), not \(y_0^\alpha\);
- reset to the conceptual initial value zero independently for every replication;
- preserve path order and never sum across replications;
- agree with a scalar prefix-sum reference at every cell; and
- be produced without a Python replication loop.

Floating-point accumulation follows NumPy's reviewed `float64` semantics. Tests must use exact
comparisons where the same arithmetic sequence is normative and named tolerances for an
independently ordered scalar reference. No hidden compensation, rounding, or tolerance-based
zeroing is allowed.

### R5. Productive counts and effective variance multipliers

Calculate

\[
N_{r,s}=\sum_{t=1}^{s}z_{r,t},
\qquad
D_{r,s}^\alpha=N_{r,s}+\alpha^2(s-N_{r,s}).
\]

Required contracts:

| Quantity | Shape | dtype | Required range |
|---|---:|---|---|
| productive counts | `(R, S)` | `numpy.int64` | `0 <= N_s <= s` |
| effective variance multipliers | `(R, S)` | `numpy.float64` | `0 <= D_s^alpha <= s` |

Use `int64` for cumulative counts so a valid horizon cannot silently overflow the `uint8`
productivity encoding. Construct one-based step numbers explicitly along the time axis. At every
cell, assert or test the invariants

\[
N_s-N_{s-1}=z_s,
\qquad
D_s^\alpha-D_{s-1}^\alpha=z_s+\alpha^2(1-z_s),
\]

with conceptual \(N_0=D_0=0\). The actual conditional variance is \(\sigma^2D_s^\alpha\); the
stored `D` field must not be mislabeled as already multiplied by \(\sigma^2\).

### R6. Stable answer confidence

Calculate

\[
q_s^\alpha=
\operatorname{logistic}\!\left(\frac{2\mu}{\sigma^2}y_s^\alpha\right)
\]

with a numerically stable implementation that does not overflow for large finite accumulator
values. Confidence arrays have path shape and `float64` dtype. Required identities include:

- `y == 0 -> q == 0.5` exactly under the reviewed routine;
- `q(-y) == 1 - q(y)` to the named floating-point tolerance away from natural endpoint
  saturation;
- confidence is nondecreasing in the accumulator for fixed \(\mu,\sigma\);
- changing \(\mu\) or \(\sigma\) changes confidence according to the displayed scale while leaving
  the already-computed accumulator unchanged; and
- no manual probability clipping is permitted.

Natural floating-point saturation of a reviewed stable logistic routine at zero or one is not
clipping, but it must be documented and covered by an extreme-finite-input test.

### R7. Sign choice and realized correctness

Map every accumulator cell to the canonical answer encoding:

```text
accumulator > 0  -> CorrectAnswer.A (1)
accumulator <= 0 -> CorrectAnswer.B (0)
```

The chosen-action array has path shape and `numpy.uint8` dtype. The comparison must be strict:
positive zero, negative zero, and exact numeric zero all resolve to `B`. `NaN` accumulators are
invalid upstream and must not reach the action helper.

Broadcast `ObservablePaths.correct_answers` over the time axis and expose a Boolean
`is_correct` array. This is realized pathwise correctness only. It must not be confused with
`q_s^alpha` or the analytic conditional-accuracy target.

### R8. SNR, conditional-accuracy target, and applicability

For every cell with \(D_s^\alpha>0\), calculate

\[
\xi_s^\alpha=N_s/\sqrt{D_s^\alpha},
\qquad
A_s^\alpha=\Phi((\mu/\sigma)\xi_s^\alpha).
\]

Expose all three aligned arrays:

| Field | dtype | Defined behavior |
|---|---|---|
| `accuracy_formula_applicable` | `numpy.bool_` | true exactly when `D > 0` |
| `signal_to_noise` | `numpy.float64` | formula value where applicable, `NaN` otherwise |
| `conditional_accuracy_targets` | `numpy.float64` | Gaussian-CDF value where applicable, `NaN` otherwise |

Compute only on the applicable mask so divide-by-zero warnings are neither emitted nor globally
suppressed. Do not substitute epsilon, infinity, zero, or one half for the undefined ratio.
Where defined, targets lie in `[0.5, 1.0]`, are independent of the answer code, and use the
validated positive `signal_mean / signal_std` ratio.

### R9. Typed composed `AnswerPaths` result

Provide a frozen, slotted typed container with these normative fields:

| Field | Meaning | dtype |
|---|---|---|
| `leakage_weights` | \(w_s^\alpha\) | `numpy.float64` |
| `weighted_content` | \(\widetilde x_s\) | `numpy.float64` |
| `accumulators` | \(y_s^\alpha\) | `numpy.float64` |
| `answer_confidence` | \(q_s^\alpha\) | `numpy.float64` |
| `productive_counts` | \(N_s\) | `numpy.int64` |
| `effective_variance_multipliers` | \(D_s^\alpha\) | `numpy.float64` |
| `accuracy_formula_applicable` | positive-variance mask | `numpy.bool_` |
| `signal_to_noise` | \(\xi_s^\alpha\), where defined | `numpy.float64` |
| `conditional_accuracy_targets` | analytic accuracy, where defined | `numpy.float64` |
| `chosen_actions` | sign-rule action | `numpy.uint8` |
| `is_correct` | realized correctness | `numpy.bool_` |

Every field has shape `(replications, horizon)`, including singleton cases. Result arrays must not
alias or mutate observable inputs. The container structure is immutable, and result arrays must
be made read-only before return so later phases can safely share them.

The result intentionally does not duplicate correct answers, productivity indicators, or content
signals. Callers retain the paired `ObservablePaths` object as the source of those exogenous
fields.

### R10. Primary composed API and public primitives

The primary API has this semantic contract, with minor naming changes allowed only for package
consistency:

```python
def compute_answer_paths(
    configuration: ExecutableConfiguration,
    observables: ObservablePaths,
) -> AnswerPaths: ...
```

It must validate once, call the same public or internal primitives tested independently, and
return a self-consistent result. It must not accept a separate `alpha`, `mu`, or `sigma` that could
contradict the configuration.

Public mathematical primitives should cover at least:

- leakage weights and weighted content;
- prefix accumulators;
- productive counts and effective variance multipliers;
- stable answer confidence;
- sign-rule actions;
- SNR and analytic conditional accuracy with the applicability mask; and
- realized correctness.

Avoid an API that requires callers to manually align axes or reconstruct one-based step numbers.
Statistical acceptance helpers belong in tests unless they are independently useful simulation
summary functions.

### R11. Determinism, common paths, and parameter separation

1. Importing or calling the answer layer consumes no random state.
2. The module must not call NumPy global randomness, Python `random`, create a generator, or accept
   a seed.
3. Repeating a call with equal configuration values and the same observable batch returns exactly
   equal result arrays, including equal `NaN` placement.
4. Calls never modify observable arrays, configuration objects, or a previously returned result.
5. Evaluating two valid leakage configurations against the same observable object preserves the
   exogenous object identity and changes only quantities downstream of leakage.
6. Productive counts and realized observable fields are identical across leakage values.
7. With fixed `(z, x, alpha, mu, sigma)`, changing conservatism, cost, volatility, stationary
   probability, or productivity probabilities has no direct effect on the answer-layer result.
8. No answer-layer function imports the Phase 4 filtering module or any stopping, plotting,
   notebook, pandas, or reporting layer.

### R12. Vectorization and resource boundary

- Perform path-shaped leakage, confidence, variance, SNR, target, action, and correctness
  operations with NumPy/SciPy array operations.
- Use cumulative operations along the time axis; no Python replication loop is allowed.
- A Python time loop is unnecessary for this phase and must not be used unless a documented
  numerical reason is reviewed.
- Do not construct per-cell Python objects or a second list-of-records history.
- A platform timing threshold is not merge-blocking. Structural vectorization and a
  representative full-fixture calculation are sufficient.

### R13. Exact boundary and algebra validation

Tests must cover, at minimum:

1. mixed controlled paths with a scalar reference at every prefix;
2. `replications = 1`, `horizon = 1`, and ordinary rectangular arrays;
3. all-productive and all-null productivity paths;
4. exact `alpha = 0` and `alpha = 1` fixtures;
5. positive, negative, positive-zero, negative-zero, and exact-zero accumulators;
6. the `alpha = 0, N = 0` degeneracy and applicability mask;
7. confidence symmetry, monotonicity, stable extreme inputs, and `q = 0.5` at zero;
8. pathwise invariance of productive contributions to leakage;
9. null-step changes in \(y\), \(D\), and SNR for interior leakage; and
10. independence from conservatism and other filtering/stopping parameters on fixed observables.

### R14. Seeded validation of the conditional law and accuracy

Use retained/generated Phase 2 observable batches and independent replications to validate the
distributional targets. Before observing canonical estimates:

1. fix a familywise failure probability;
2. enumerate every mean, variance, and accuracy assertion;
3. allocate a positive per-check failure probability whose sum does not exceed the familywise
   budget;
4. declare the evaluated step, leakage fixtures, conditioned `(answer, N)` groups, seed and stream
   metadata, minimum cell counts, and total replications; and
5. derive each acceptance interval from the target distribution and actual independent sample
   count.

Use only one fixed prefix from each independent replication within a check. Multiple overlapping
prefixes from the same path must not be counted as independent observations. For every applicable
predeclared group, test:

- the accumulator mean with its exact normal-theory bound;
- the accumulator variance with chi-square quantiles; and
- the chosen-action accuracy with a familywise Hoeffding or exact binomial bound around the
  Gaussian-CDF target.

The zero-information group is an exact boundary test, not a stochastic Gaussian check. A group
that misses its predeclared minimum count is a failed canonical design rather than a skipped or
silently dropped assertion. Seeds, groups, sample sizes, and bounds must not be changed after
results are inspected merely to obtain a pass.

### R15. Documentation, retained evidence, and non-regression

1. Update `simulation/README.md` during implementation with the answer-layer equations, public API,
   shapes, dtypes, tie rule, leakage endpoints, and zero-information boundary.
2. Create `simulation/review/phase3-evidence.md` with versions, canonical commands, test totals,
   deterministic boundary results, statistical family definition, actual conditional sample
   counts, estimates, bounds, and the roadmap exit decision.
3. Run every implemented Phase 0, Phase 1, and Phase 2 check unchanged, plus the notation audit.
4. Record that the same `ObservablePaths` instance was used for leakage comparisons.
5. Do not assign a supported status to `lem:leakage-rule` or another formal claim. Phase 3 tests
   the one-prefix distribution and accuracy identity; Phase 9 owns the finite-window threshold.
6. Do not create a notebook, plot, durable result table, or report section in this phase. Compact
   evidence tables may live in the phase review note.

## Out of scope

- Regenerating latent states, correct answers, productivity indicators, or content signals.
- Bayesian or conservative productivity filtering and every use of \(\gamma\) (Phase 4).
- Continuation values, thresholds, stopping decisions, stopping-time extraction, or dynamic
  programming (Phases 5 and 6).
- Benchmark-versus-conservative comparisons and excess-window calculations (Phase 7 onward).
- The exact finite-window leakage threshold and short-window approximation in
  `lem:leakage-rule` (Phase 9).
- Alternative accumulators, nonlinear leakage, random retention of null content, misleading-signal
  treatments, or changes to the theory designed to remove a failing validation.
- pandas tables, plots, notebooks, interactive controls, caches, or persistent simulation output.
- Treating the analytic-only \(v=0\) fixture as an executable path configuration.

## Phase 3 completion rule

Phase 3 is complete only when the package deterministically converts a retained observable batch
into the complete typed `AnswerPaths` result; every pathwise equation, shape, dtype, boundary,
tie, common-path, and separation check passes; the conditional Gaussian mean, variance, and
accuracy estimates pass their predeclared familywise validation for every applicable group; the
zero-information boundary is visibly flagged; and the complete implemented earlier-phase gate
remains green.

Completion authorizes Phase 4 to consume the retained productivity indicators and answer-layer
paths while implementing productivity filters. It does not authorize a formal-claim conclusion or
a stopping-time result.
