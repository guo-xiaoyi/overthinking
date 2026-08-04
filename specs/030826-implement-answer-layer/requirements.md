# Phase 3 - Implement the Answer Layer: Requirements

## Feature summary

Implement the deterministic sampling/answer layer that consumes one retained Phase 2
`ObservablePaths` batch and derives the complete path of answer statistics for a fixed leakage
level. The feature computes weighted content, the leaky accumulator \(y_s^\alpha\), productive
count \(N_s\), effective variance steps \(D_s^\alpha\), accumulator-implied belief
\(q_s^\alpha\), and the chosen action at every reasoning step.

The public result is a typed, immutable `AnswerPaths` batch implemented in
`simulation/src/overthinking_sim/accumulator.py`. It is a pure transformation: Phase 3 owns no
random-number stream and never regenerates or mutates Phase 2 observables.

This is Phase 3 in `Supporting materials/roadmap.md`. It follows the mission's strict separation
between the answer channel, where leakage weights null content, and the filtering/stopping channel,
where conservatism affects productivity beliefs. Phase 4 and later layers will consume the answer
paths without changing their meaning.

## Context from the mission and theory

For each path and step, define the retained content increment

\[
\widetilde x_s = [z_s+\alpha(1-z_s)]x_s,
\]

and initialize and update the accumulator as

\[
y_0^\alpha=0,
\qquad
y_s^\alpha=y_{s-1}^\alpha+\widetilde x_s.
\]

The productive count and effective variance steps are

\[
N_s=\sum_{t\le s}z_t,
\qquad
D_s^\alpha=N_s+\alpha^2(s-N_s).
\]

Conditional on the correct answer and productive count, the theory gives the leakage law

\[
y_s^\alpha\mid(\omega,N_s)
\sim
\mathcal N\!\left(\mu\chi(\omega)N_s,\sigma^2D_s^\alpha\right),
\]

where \(\chi(\mathsf A)=1\) and \(\chi(\mathsf B)=-1\). The accumulator-implied confidence that
the answer is \(\mathsf A\) is

\[
q_s^\alpha=
\operatorname{logistic}\!\left(\frac{2\mu}{\sigma^2}y_s^\alpha\right).
\]

The action is \(\mathsf A\) exactly when \(y_s^\alpha>0\); zero and negative values choose
\(\mathsf B\). For nondegenerate cells with \(D_s^\alpha>0\), conditional accuracy is

\[
\Pr(a_s=\omega\mid\omega,N_s)
=
\Phi\!\left(\frac{\mu}{\sigma}\xi_s^\alpha\right),
\qquad
\xi_s^\alpha=
\frac{N_s}{\sqrt{D_s^\alpha}}.
\]

At \(\alpha=0,N_s=0\), both numerator and denominator in the displayed signal-to-noise ratio are
zero and the accumulator is deterministically tied. The implementation must not evaluate this as
an unexplained `NaN`. It must expose a documented prior-averaged accuracy convention of one half,
while pathwise validation separately proves that the fixed tie is correct for \(\mathsf B\) and
incorrect for \(\mathsf A\).

## Decisions confirmed for this feature

- Scope is the complete Phase 3 roadmap item: accumulator, confidence, productive counts,
  effective variance, sign choice, leakage-law validation, and conditional-accuracy validation.
- The implementation uses a new `accumulator.py` module with typed vectorized helpers and a
  frozen, slotted `AnswerPaths` batch.
- Phase 3 consumes `ExecutableConfiguration` and one already-realized `ObservablePaths` object.
  It does not generate, copy with new randomness, or reinterpret exogenous paths by agent.
- All path calculations are vectorized over the existing `(replications, horizon)` axes.
- `CorrectAnswer.B = 0` and `CorrectAnswer.A = 1` remain the sole answer/action encoding. The exact
  tie rule is `B`.
- SciPy's checked special functions are used for numerically stable logistic and Gaussian CDF
  evaluation and therefore become a direct runtime dependency.
- Phase 2 working-tree changes are preserved on the Phase 3 feature branch and treated as the
  prerequisite implementation that this specification consumes.

## In scope

### R1. Add a focused accumulator module

1. Implement reusable answer-layer logic in
   `simulation/src/overthinking_sim/accumulator.py`.
2. Add focused tests in `simulation/tests/test_accumulator.py`.
3. Export the stable answer-layer types and helpers from `overthinking_sim.__init__`.
4. Use the canonical `ExecutableConfiguration`, `ModelParameters`, `ObservablePaths`, and
   `CorrectAnswer` definitions. Do not introduce a second parameter loader, observable container,
   answer enum, leakage setting, or time convention.
5. Keep all indispensable logic under `src/`; notebooks, reports, and test-only helpers may call
   the package but may not reimplement its equations.
6. Move SciPy from development-only status to the direct project dependency set when reusable
   package code imports `scipy.special.expit` or `scipy.special.ndtr`, and retain the reviewed
   direct version in `requirements.lock`.

### R2. Validate the Phase 2 input boundary

The primary batch function accepts only a validated executable configuration and an
`ObservablePaths` instance whose fields satisfy the Phase 2 contracts:

- `correct_answers`: shape `(R,)`, dtype `numpy.uint8`, values in `{0, 1}`;
- `productivity_indicators`: shape `(R, S)`, dtype `numpy.uint8`, values in `{0, 1}`; and
- `content_signals`: shape `(R, S)`, dtype `numpy.float64`, all finite.

Here `R = configuration.runtime.replications` and `S = configuration.runtime.horizon`. Reject a
wrong object type, rank, shape, dtype, code, non-finite content value, or analytic-only `v=0`
configuration before calculating a partial answer result. Inputs must not be squeezed, coerced,
clipped, reordered, or mutated. A rejected call must leave the configuration and every observable
array byte-for-byte unchanged.

Because `ObservablePaths` does not carry provenance metadata, the function cannot prove that its
signals were generated from the supplied \(\mu\) and \(\sigma\). The public contract requires the
caller to pair a batch with the configuration that generated it. Phase 3 validates structural
consistency and documents this provenance precondition rather than pretending to infer it.

### R3. Typed immutable `AnswerPaths` batch

Provide a frozen, slotted typed container with these normative fields:

| Field | Meaning | Shape | dtype |
|---|---|---:|---|
| `weighted_content_signals` | \(\widetilde x_s\) | `(R, S)` | `numpy.float64` |
| `productive_counts` | \(N_s\) | `(R, S)` | `numpy.int64` |
| `effective_variance_steps` | \(D_s^\alpha\) | `(R, S)` | `numpy.float64` |
| `leaky_accumulators` | \(y_s^\alpha\) | `(R, S)` | `numpy.float64` |
| `answer_beliefs` | \(q_s^\alpha\) | `(R, S)` | `numpy.float64` |
| `chosen_actions` | \(a_s\), encoded like `CorrectAnswer` | `(R, S)` | `numpy.uint8` |

All fields retain singleton dimensions and preserve the Phase 2 path and step order. Output arrays
must not alias any input array. The dataclass structure is immutable, and arrays exposed by the
batch must be marked non-writeable so later filtering and stopping consumers cannot alter shared
answer history in place.

The batch does not contain latent states, productivity beliefs, continuation values, stopping
times, summaries, or plots. Correctness at a selected step is derived by comparing
`chosen_actions` with `ObservablePaths.correct_answers[:, None]`; it need not be stored as a
duplicate field.

### R4. Compute leakage weights, increments, and accumulator paths

For every valid cell, compute

\[
w_{r,s}=z_{r,s}+\alpha(1-z_{r,s}),
\qquad
\widetilde x_{r,s}=w_{r,s}x_{r,s},
\]

then calculate `leaky_accumulators` as a cumulative sum over axis one only. Column zero represents
step one and equals the first weighted increment; there is no stored column for \(y_0^\alpha\).

Requirements:

1. Productive content always receives exact weight `1.0`.
2. Null content receives the validated leakage value without clipping or epsilon substitution.
3. At `alpha = 0`, weighted null content is exactly zero and the accumulator is the cumulative sum
   of productive content only.
4. At `alpha = 1`, every weight is exactly one and the accumulator is the ordinary cumulative sum
   of all content.
5. No Python loop may iterate over replications or steps to calculate increments or accumulators.
6. Floating comparisons use explicit tolerances where cumulative rounding is possible; endpoint
   identities that are exactly representable must be tested exactly.

### R5. Compute productive counts and effective variance steps

Calculate `productive_counts` with an `int64` cumulative sum over the time axis. Construct the
one-based step vector \((1,\ldots,S)\) explicitly and compute

\[
D_{r,s}^\alpha=N_{r,s}+\alpha^2[(s+1)-N_{r,s}]
\]

for zero-based array column `s`.

Counts must be integers from zero through the one-based step number and must be nondecreasing by
increments of zero or one. Effective variance steps must be finite, nonnegative, and no larger
than the one-based step number for \(\alpha\in[0,1]\). At `alpha = 0`, \(D=N\) exactly; at
`alpha = 1`, \(D=s\) exactly for every path.

### R6. Compute accumulator-implied answer beliefs

Compute

\[
q=\operatorname{expit}(\kappa y),
\qquad
\kappa=\frac{2\mu}{\sigma^2},
\]

using a numerically stable checked implementation. The result has `float64` dtype, contains no
`NaN`, and lies in the floating-point interval `[0, 1]`. Exact accumulator ties map to `0.5`.
Very large finite logits may round to a floating-point endpoint; the implementation must not use a
naive exponential expression that overflows, nor clip the result merely to preserve the theory's
open mathematical interval.

The belief depends on the realized accumulator and the configured \(\mu,\sigma\). It does not
depend on volatility, stationary state probability, productivity probabilities, conservatism, or
deliberation cost once the observables and accumulator are fixed.

### R7. Apply the sign choice and tie rule

Map each accumulator cell to `CorrectAnswer.A` only when it is strictly greater than zero;
otherwise map it to `CorrectAnswer.B`. Return the canonical `uint8` codes. Tests must include
positive values, negative values, `+0.0`, and `-0.0`; both signed zero representations choose
`B`.

Provide a typed helper for comparing an action path with one correct answer per replication. It
must broadcast only over the time axis, retain `(R, S)` shape, and return Boolean correctness
without changing the action or answer arrays.

### R8. Provide analytic leakage-law and accuracy helpers

Provide vectorized, typed helpers that use productive counts and one-based step positions to
calculate:

1. leakage-law mean \(\mu\chi(\omega)N_s\);
2. leakage-law variance \(\sigma^2D_s^\alpha\);
3. signal-to-noise index \(\xi_s^\alpha=N_s/\sqrt{D_s^\alpha}\); and
4. prior-averaged conditional accuracy
   \(\Phi((\mu/\sigma)\xi_s^\alpha)\).

For `D > 0`, calculate the displayed equations directly with stable NumPy/SciPy primitives. For
the sole valid zero-denominator case `alpha = 0, N = 0`, set the reported signal-to-noise index to
zero and prior-averaged accuracy to one half. Reject inconsistent raw pairs such as `N > s`,
negative counts, nonintegral counts, `D < 0`, or a zero denominator with a positive numerator.

The helper name and documentation must state that the one-half convention averages over the
uniform answer prior. It must not claim that the theory's fixed-\(\omega\) Gaussian formula is
nondegenerate at `alpha = 0, N = 0`.

### R9. Public batch-computation API

The stable API must have this semantic contract, with final names allowed to vary only slightly
for package consistency:

```python
def compute_answer_paths(
    configuration: ExecutableConfiguration,
    observables: ObservablePaths,
) -> AnswerPaths: ...
```

The function must:

1. complete all configuration and observable validation before constructing the result;
2. calculate all fields from the same supplied arrays and leakage value;
3. perform no sampling and accept no RNG;
4. leave the configuration and observables unchanged on success and failure;
5. return a self-consistent batch with the fields, shapes, dtypes, and write protection in R3; and
6. delegate to the same deterministic helpers tested independently, avoiding parallel formula
   implementations.

### R10. Preserve layer separation and common paths

Given the same `ObservablePaths` batch:

- changing only leakage may change weighted content, effective variance, accumulator, belief, and
  action, but never productive counts or any Phase 2 array;
- changing only conservatism or deliberation cost changes no `AnswerPaths` field;
- changing volatility, stationary state probability, or productivity probabilities changes no
  answer result after observables are fixed;
- changing \(\mu\) or \(\sigma\) changes the belief and analytic accuracy targets, but does not
  retroactively change the supplied content, weights, accumulator, counts, or chosen actions; and
- benchmark and conservative filtering agents at the same leakage must receive the same
  `AnswerPaths` object or exactly equal derived arrays.

The implementation imports no filtering, stopping, plotting, pandas, or notebook module. It may
import Phase 0 parameter types and Phase 2 observable/answer types only.

### R11. Validate the leakage law and conditional accuracy

Add deterministic equation checks and seeded stochastic checks using designs declared before
results are observed:

1. For controlled productivity patterns, verify accumulator mean and variance against
   \(\mu\chi(\omega)N_s\) and \(\sigma^2D_s^\alpha\).
2. Cover `alpha = 0`, the interior `alpha = 0.3`, and `alpha = 1` with both answer signs and with
   productive and null steps present where the case permits.
3. Estimate choice accuracy for independent paths with fixed declared \((s,N_s,\alpha)\) cells and
   compare it with the Gaussian CDF target using a familywise Bernoulli bound.
4. Validate an end-to-end Phase 1 -> Phase 2 -> Phase 3 run separately from controlled equation
   tests.
5. At `alpha = 0, N = 0`, verify the deterministic tie outcomes by answer and verify one-half only
   for a predeclared balanced or uniform-prior average.
6. Report actual independent sample counts, targets, estimates, family size, allocated failure
   probabilities, and acceptance intervals in failures and retained evidence.

Monte Carlo checks corroborate the distributional construction; they do not replace exact
recurrence, endpoint, dtype, and alignment tests.

### R12. Documentation, evidence, and non-regression

1. Update `simulation/README.md` with the answer-layer formulas, `AnswerPaths` fields, tie rule,
   pure-computation example, and the `alpha = 0, N = 0` convention.
2. Create `simulation/review/phase3-evidence.md` during implementation with versions, commands,
   test totals, deterministic endpoint results, statistical design and outcomes, and the roadmap
   exit decision.
3. Run all Phase 0-2 tests unchanged and keep the notation audit green.
4. Run Ruff lint and formatting checks; add mypy only if it has become an explicit project gate.
5. Do not assign a supported status to a later formal claim. Phase 3 validates answer-layer
   definitions and distributional identities, but not filtering, stopping, late-stopping,
   leakage-comparative-static, or reversal claims.
6. Do not create notebooks, plots, or durable result datasets in this phase. Compact review tables
   belong in the evidence note.

## Out of scope

- Bayesian and conservative productivity filters (Phase 4).
- Continuation values, thresholds, stopping rules, or dynamic programming (Phases 5-6).
- Benchmark-versus-conservative stopping comparisons and excess windows (Phase 7 onward).
- Formal validation of `prop:leaknaive`, `lem:leakage-rule`, `cor:alpha0`, or any other later claim.
- Regenerating or modifying latent states, correct answers, productivity indicators, or content.
- Agent-specific copies of exogenous or answer paths at the same leakage.
- pandas tables, plotting, notebooks, interactive controls, caching, or persistent result storage.
- Alternative accumulator rules, random tie breaking, misleading signals, or leakage outside
  `[0, 1]`.
- Treating conservatism as an answer-layer parameter.

## Phase 3 completion rule

Phase 3 is complete only when one validated Phase 2 batch deterministically produces a correctly
typed, immutable, aligned `AnswerPaths` batch; the recurrence, counts, effective variance,
confidence, sign rule, and both leakage endpoints pass pathwise checks; seeded accumulator moments
and choice frequencies agree with their analytic targets under the predeclared familywise
protocol; the degenerate perfect-filtering tie is handled explicitly; and the complete Phase 0-2
gate remains green. Completion authorizes Phase 4 to combine these retained answer paths with
productivity-filter beliefs without changing the answer-layer contract.
