# Phase 3 - Implement the Answer Layer: Implementation Plan

This plan is organized as numbered task groups. Establish the deterministic array contract and
zero-information semantics first, implement each equation as an independently testable primitive,
compose the typed path result, and only then run seeded distributional validation.

## 1. Freeze the answer-layer and boundary contracts

**Goal:** Make every output, dependency, time index, and mathematical boundary unambiguous before
implementation begins.

Tasks:

1. Confirm the Phase 2 `ObservablePaths`, `CorrectAnswer`, and array-axis contracts that Phase 3
   consumes.
2. Define a focused `AnswerLayerValidationError` with actionable diagnostic categories for object,
   shape, dtype, code, finiteness, and parameter failures.
3. Define a frozen, slotted `AnswerPaths` container with the fields and dtypes required by
   `requirements.md`.
4. Keep every result array at shape `(replications, horizon)`; document that column zero represents
   step one and that \(y_0=N_0=D_0=0\) are conceptual initial values rather than stored columns.
5. Record the distinction among answer confidence, analytic conditional accuracy, and realized
   correctness.
6. Fix the exact sign rule, including positive zero, negative zero, and numeric zero resolving to
   answer `B`.
7. Specify `D > 0` as the applicability condition for SNR and analytic accuracy, with an explicit
   Boolean mask and `NaN` values outside the formula's domain.
8. Decide the minimal stable package-root exports; leave statistical test helpers private.

**Complete when:** a reviewer can determine the meaning, type, shape, formula domain, and source
dependency of every result field without reading implementation details.

## 2. Implement input validation and primitive signatures

**Goal:** Reject malformed or inconsistent boundaries before performing any answer-layer
calculation.

Tasks:

1. Add `simulation/src/overthinking_sim/answer_layer.py` with typed public declarations.
2. Validate `ExecutableConfiguration` and reject the analytic-only volatility-zero configuration.
3. Validate that `ObservablePaths` fields retain the configured Phase 2 shapes, dtypes, finite
   content values, and canonical answer/productivity codes.
4. Reject lists, squeezed arrays, object arrays, booleans, signed or floating code arrays, and
   non-finite content without coercion.
5. Validate explicit scalar leakage accepted by low-level equation primitives with the same finite
   closed-interval rule as Phase 0.
6. Define public primitives for weights, weighted content, accumulators, counts, effective
   variance, confidence, actions, correctness, SNR, and conditional-accuracy targets.
7. Define the composed `compute_answer_paths(configuration, observables)` entry point without raw
   parameter overrides, RNGs, seeds, or latent paths.
8. Test that every invalid composed input fails without mutating the configuration or observable
   arrays.

**Complete when:** every accepted input has one canonical interpretation and every malformed input
fails with a field-specific message before a partial result can escape.

## 3. Implement leakage weights, weighted content, and accumulators

**Goal:** Reproduce the leaky evidence equation at every path prefix.

Tasks:

1. Calculate `z + alpha * (1 - z)` as a path-shaped `float64` leakage-weight array.
2. Verify productive weights equal one and null weights equal leakage exactly.
3. Multiply the retained content signals by the weights without altering or aliasing the
   observable arrays.
4. Compute cumulative weighted content along axis one as the stepwise accumulator.
5. Test a hand-calculated mixed path at every prefix, including positive, negative, and exact-zero
   cumulative values.
6. Test all-productive and all-null paths at interior leakage and both leakage endpoints.
7. Prove that productive weighted content is invariant to leakage and that only null content is
   attenuated.
8. Review the implementation for replication-axis sums, Python loops, clipping, rounding, and
   hidden zero tolerances.

**Complete when:** weights, increments, and every accumulator prefix agree with the scalar theory
reference and leave the exogenous batch byte-for-byte unchanged.

## 4. Implement productive counts and effective variance

**Goal:** Produce the sufficient statistics that determine the conditional accumulator law.

Tasks:

1. Cumulatively sum productivity indicators along the time axis into an `int64` count array.
2. Construct one-based step numbers with an aligned array broadcast rather than a stored path copy.
3. Calculate `N + alpha**2 * (s - N)` as a `float64` effective-variance multiplier.
4. Test `0 <= N <= s`, `0 <= D <= s`, count monotonicity, and the per-step increment identities.
5. Verify `alpha = 0 -> D = N` and `alpha = 1 -> D = s` exactly.
6. Verify an all-null path has `N = 0` and `D = alpha**2 * s`, while an all-productive path has
   `N = D = s` for every leakage value.
7. Use a configured horizon above 255 to prove cumulative counts do not inherit `uint8` overflow.
8. Confirm the stored multiplier is not prematurely multiplied by `signal_std**2`.

**Complete when:** every prefix count and variance multiplier satisfies the algebraic identities,
endpoint formulas, dtype contract, and long-horizon safety rule.

## 5. Implement confidence, actions, and realized correctness

**Goal:** Convert the accumulator into the answer belief and committed sign-rule choice without
conflating subjective confidence and realized accuracy.

Tasks:

1. Compute the log-odds scale `2 * signal_mean / signal_std**2` from validated model parameters.
2. Apply the reviewed stable logistic routine to the scaled accumulator.
3. Test `y = 0 -> q = 0.5`, sign symmetry, monotonicity, ordinary reference values, and natural
   floating-point saturation at extreme finite inputs.
4. Confirm no manual clipping or naive exponential overflow is present.
5. Map `y > 0` to `CorrectAnswer.A` and every `y <= 0` to `CorrectAnswer.B` as `uint8`.
6. Test positive, negative, exact-zero, positive-zero, and negative-zero choices directly.
7. Broadcast the path-level correct answer over time and calculate Boolean realized correctness.
8. Test answer `A` and answer `B` paths separately, including exact ties.
9. Prove that changing \(\mu\) or \(\sigma\) affects confidence as specified but does not alter an
   already-calculated accumulator or its sign action.

**Complete when:** confidence is stable and equation-consistent, actions follow the strict tie rule,
and realized correctness is aligned with the one answer assigned to each replication.

## 6. Implement SNR, analytic accuracy, and degeneracy handling

**Goal:** Calculate the Gaussian accuracy target only on its valid positive-variance domain and
make the excluded boundary visible.

Tasks:

1. Construct `accuracy_formula_applicable` as `effective_variance_multipliers > 0`.
2. Allocate SNR and conditional-target arrays with `NaN` at non-applicable cells.
3. Calculate `N / sqrt(D)` only on the applicability mask without emitting or suppressing global
   divide-by-zero warnings.
4. Apply the reviewed Gaussian CDF to `(signal_mean / signal_std) * signal_to_noise` only where
   defined.
5. Test that defined targets lie in `[0.5, 1.0]` and do not depend on the answer code.
6. Test that the mask is false exactly for `alpha = 0, N = 0` under valid Phase 0 domains.
7. At that boundary, assert `y = 0`, `q = 0.5`, action `B`, `NaN` SNR, and `NaN` analytic target.
8. Test conditional realized correctness at the boundary separately for fixed answers `A` and `B`,
   and document why the uniform-prior marginal of one half is not the displayed conditional law.
9. Confirm no epsilon denominator, silent zero extension, or unconditional one-half substitution is
   present.

**Complete when:** all ordinary cells match the SNR/CDF formulas and every zero-information cell is
detectable, warning-free, and semantically distinct from a positive-variance draw.

## 7. Compose immutable `AnswerPaths` and common-path behavior

**Goal:** Provide one deterministic path result that later phases can reuse alongside the retained
exogenous observations.

Tasks:

1. Implement `compute_answer_paths` by composing the exact primitives used in focused tests.
2. Return every required `AnswerPaths` field with the configured shape and normative dtype.
3. Ensure result arrays own their data, do not alias observable inputs, and are read-only before
   return.
4. Prove repeated equal calls return exactly equal arrays and identical `NaN` placement without
   touching random state.
5. Pass the same `ObservablePaths` object to two valid leakage configurations and verify the object
   and all of its arrays remain unchanged.
6. Verify productive counts are identical across leakage values and every other difference follows
   only the documented leakage dependency graph.
7. With fixed answer-layer inputs, prove conservatism, cost, volatility, stationary probability,
   and productivity probabilities have no direct effect.
8. Confirm the module imports no filtering, stopping, pandas, plotting, notebook, or reporting
   code.

**Complete when:** one retained observable batch can safely produce multiple deterministic answer
views without regeneration, mutation, parameter leakage, or hidden state.

## 8. Add exact algebraic, boundary, and structural tests

**Goal:** Make deterministic evidence the primary Phase 3 correctness gate.

Tasks:

1. Add focused tests in `simulation/tests/test_answer_layer.py` for every public primitive and
   composed field.
2. Compare a mixed multi-path fixture against an independently written scalar prefix reference at
   every cell.
3. Cover singleton axes, ordinary rectangles, all-productive paths, all-null paths, and horizons
   above the observable encoding width.
4. Exercise exact `alpha_zero`, `alpha_one`, and compatible `gamma_one` configurations.
5. Check formulas, shapes, dtypes, finiteness or documented `NaN` locations, value ranges,
   read-only flags, and non-aliasing.
6. Parameterize invalid object, rank, shape, dtype, code, finiteness, and leakage cases and assert
   diagnostic categories.
7. Test no-mutation behavior on both success and every reachable validation failure.
8. Inspect source or behavior for loops, global RNG, hidden generator creation, clipping, epsilon
   substitution, broad warning suppression, and imports across the phase boundary.
9. Run the earlier implemented phase tests unchanged throughout development.

**Complete when:** every answer-layer equation and boundary is covered by exact or tolerance-named
tests before any Monte Carlo result is considered.

## 9. Add predeclared seeded validation of the conditional law

**Goal:** Show that the composed implementation reproduces the conditional Gaussian accumulator
law and its sign-accuracy formula within analytically derived familywise bounds.

Tasks:

1. Declare one canonical master seed, reviewed stream metadata, familywise failure probability,
   replication count, horizon, evaluated prefix, leakage fixtures, conditioned `(answer, N)`
   groups, and minimum group counts before inspecting estimates.
2. Enumerate the complete mean, variance, and accuracy assertion family and allocate positive
   per-check failure probabilities whose sum does not exceed the family budget.
3. Generate the canonical batch through Phase 2 and pass that exact realized object to Phase 3.
4. Use one fixed prefix per independent replication for each check; never count overlapping
   prefixes as independent samples.
5. For each applicable group, test the accumulator mean against
   `signal_mean * answer_sign * N` with an exact normal-theory interval.
6. Test the accumulator variance against `signal_std**2 * D` with chi-square quantiles and the
   unbiased sample variance.
7. Test the action-accuracy frequency against the Gaussian-CDF target with a familywise Hoeffding
   or exact binomial bound.
8. Fail rather than skip if a predeclared group has too few realized observations.
9. Validate the zero-information group through exact boundary assertions outside the stochastic
   family.
10. Put `K`, allocated error, seed and spawn keys, group definition, actual independent count,
    target, estimate, and interval into every failure diagnostic and the evidence note.
11. Never change seeds, groups, replication counts, or bounds after observing a failure merely to
    obtain a passing result.

**Complete when:** all predeclared positive-variance groups pass their analytic mean, variance, and
accuracy bounds, while the degenerate group remains explicitly excluded and exactly checked.

## 10. Document and run the Phase 3 exit review

**Goal:** Leave a reviewable API and complete merge evidence without claiming a later theorem or
comparative static.

Tasks:

1. Update `simulation/README.md` with formulas, the public API, array contracts, sign/tie behavior,
   leakage endpoints, common-path usage, and zero-information semantics.
2. Export the stable `AnswerPaths`, validation error, primary entry point, and selected primitives
   from the package root.
3. Confirm SciPy is declared and locked at the correct dependency layer if runtime code uses its
   logistic or Gaussian-CDF implementation.
4. Run focused deterministic and statistical answer-layer tests.
5. Run the complete implemented test suite, Ruff lint and formatting checks, and notation audit.
6. Review `answer_layer.py` for hidden randomness, input mutation, axis errors, unstable formulas,
   unflagged `NaN`, clipping, warning suppression, and accidental Phase 4 or stopping logic.
7. Create `simulation/review/phase3-evidence.md` with versions, commands, pass/fail/skip totals,
   boundary results, common-path confirmation, statistical family, counts, estimates, bounds, and
   the Phase 3 exit decision.
8. State explicitly that Phase 3 does not validate `lem:leakage-rule` or assign a final supported
   status to any formal claim.
9. Resolve every failed merge criterion or retain it visibly as a Phase 3 blocker.

**Complete when:** every criterion in `validation.md` passes, all earlier implemented phase gates
remain green, and the retained evidence supports the roadmap exit without overstating its scope.

## Delivery order and dependencies

- Group 1 fixes the public meanings and the degenerate boundary used by all later groups.
- Group 2 establishes the validated entry points.
- Groups 3 and 4 can proceed independently after Group 2.
- Group 5 depends on the accumulator; Group 6 depends on counts and effective variance.
- Group 7 composes Groups 3-6 without changing their individual contracts.
- Group 8 is the deterministic implementation gate.
- Group 9 begins only after Group 8 passes and the Phase 2 generator is available.
- Group 10 is the final merge review.

Phase 4 must consume the retained productivity indicators and may pair its filtering output with
`AnswerPaths`; it must not move conservatism into the answer layer or regenerate exogenous paths.
