# Phase 3 - Implement the Answer Layer: Implementation Plan

This plan is organized as numbered task groups. Establish the immutable data contract and exact
deterministic equations first, then compose the batch API, add stochastic validation, and finish
with the complete regression and evidence gate.

## 1. Freeze the answer-layer API and dependency boundary

**Goal:** Define one public representation for every Phase 3 path statistic before implementing
the equations.

Tasks:

1. Create `simulation/src/overthinking_sim/accumulator.py` with typed public declarations.
2. Define a frozen, slotted `AnswerPaths` container with `weighted_content_signals`,
   `productive_counts`, `effective_variance_steps`, `leaky_accumulators`, `answer_beliefs`, and
   `chosen_actions`.
3. Fix each field's `(replications, horizon)` shape, dtype, one-based step interpretation, and
   ownership contract.
4. Define `compute_answer_paths(configuration, observables)` as a pure function with no RNG
   argument or hidden generator.
5. Select the minimal stable lower-level helpers for weighting, accumulation, counts, effective
   variance, confidence, actions, correctness, and analytic accuracy.
6. Reuse `CorrectAnswer` for action codes and do not create a second enum.
7. Promote SciPy to a direct dependency because stable `expit` and Gaussian CDF evaluation are
   reusable package behavior, then retain the reviewed version in `requirements.lock`.
8. Document the configuration-provenance precondition for `ObservablePaths`.

**Complete when:** public signatures and docstrings let a reviewer identify the meaning, shape,
dtype, source, and dependencies of every output field without reading implementation internals.

## 2. Implement strict input validation and immutable outputs

**Goal:** Reject malformed Phase 2 inputs before any partial answer result is observable and make
the returned batch safe for reuse.

Tasks:

1. Validate `ExecutableConfiguration` and reject analytic-only `v=0` metadata.
2. Require an actual `ObservablePaths` instance rather than duck-typed or tuple alternatives.
3. Validate configured replication and horizon dimensions across all three observable fields.
4. Require the canonical ranks, `uint8` codes and dtypes for answers and productivity, and finite
   `float64` content.
5. Reject lists, Boolean arrays, signed integer substitutes, squeezed singleton arrays, invalid
   codes, non-finite signals, and mismatched shapes without coercion.
6. Snapshot or otherwise test every input to prove validation and successful calculation do not
   mutate it.
7. Ensure output arrays do not alias inputs and mark every array stored in `AnswerPaths`
   non-writeable.
8. Test `replications = 1` and `horizon = 1` without special-case squeezing.

**Complete when:** every malformed input fails deterministically, all inputs remain unchanged, and
the output's structural and array immutability contracts are enforced.

## 3. Implement leakage weights and accumulator recurrence

**Goal:** Recover \(\widetilde x_s\) and \(y_s^\alpha\) exactly from aligned Phase 2 arrays.

Tasks:

1. Compute `z + leakage * (1 - z)` as a `float64` weight array.
2. Multiply weights by the aligned content array without modifying either input.
3. Calculate accumulator paths with a vectorized cumulative sum over axis one.
4. Verify column zero equals the first weighted increment and each later difference equals the
   corresponding increment.
5. Test productive cells at exact unit weight for every leakage setting.
6. Test null cells at exact weights zero, the interior fixture's `0.3`, and one.
7. At `alpha = 0`, compare pathwise with `cumsum(z * x)` and prove every null step leaves the
   accumulator unchanged.
8. At `alpha = 1`, compare pathwise with `cumsum(x)` and prove all content enters at unit weight.
9. Review the implementation for loops, clipping, epsilon replacement, transposition, and an
   accidental stored \(s=0\) column.

**Complete when:** every accumulator cell satisfies the recurrence and both leakage endpoints pass
exact pathwise identities.

## 4. Implement productive counts and effective variance paths

**Goal:** Compute the path aggregates that determine the leakage law's drift and variance.

Tasks:

1. Cumulatively sum productivity indicators over axis one into canonical `int64` counts.
2. Construct a broadcast one-based step vector from one through the configured horizon.
3. Compute `N + leakage**2 * (step - N)` as `float64`.
4. Prove counts begin with `z[:, 0]`, are nondecreasing, change only by zero or one, and never
   exceed the step number.
5. Prove effective variance is finite and lies from zero through the step number.
6. Test `D == N` exactly at `alpha = 0` and `D == step` exactly at `alpha = 1`.
7. Test all-null, all-productive, mixed, singleton, and ordinary path arrays.
8. Verify that changing content values cannot change counts or effective variance.

**Complete when:** \(N_s\) and \(D_s^\alpha\) match their algebraic definitions at every cell,
including boundaries.

## 5. Implement stable confidence, actions, and correctness

**Goal:** Translate the accumulator into the model's answer belief and committed choice without
numerical or tie ambiguity.

Tasks:

1. Calculate the logit scale `2 * signal_mean / signal_std**2` from validated model parameters.
2. Use a stable checked `expit` implementation for the complete accumulator array.
3. Verify finite outputs in `[0, 1]`, exact `0.5` at zero, monotonicity in the accumulator, and
   symmetry `q(-y) = 1 - q(y)` to an explicit floating tolerance.
4. Exercise very large positive and negative finite logits and prove there is no overflow warning
   or `NaN`.
5. Map strictly positive accumulators to `CorrectAnswer.A` and all other values to
   `CorrectAnswer.B` with `uint8` dtype.
6. Test positive, negative, `+0.0`, and `-0.0` values and retain the `B` tie convention.
7. Broadcast path-level correct answers across the time axis in a typed correctness helper.
8. Prove the confidence and action helpers do not mutate or reorder their inputs.

**Complete when:** beliefs and actions are stable, aligned, correctly encoded, and exact ties have
one documented behavior.

## 6. Implement analytic leakage-law and accuracy helpers

**Goal:** Make the Phase 3 analytic targets reusable and explicit, including the degenerate
perfect-filtering boundary.

Tasks:

1. Implement vectorized leakage-law mean from signed answers and productive counts.
2. Implement leakage-law variance from signal variance and effective variance steps.
3. Implement the signal-to-noise index `N / sqrt(D)` for positive `D`.
4. Implement the prior-averaged conditional-accuracy target with a checked Gaussian CDF.
5. Validate raw count/step inputs and reject negative, nonintegral, or logically inconsistent
   values rather than clipping them.
6. For `alpha = 0, N = 0`, return signal-to-noise zero and prior-averaged accuracy one half without
   a runtime warning or `NaN`.
7. Separately test that the tied path chooses `B`, hence is correct for answer `B` and incorrect for
   answer `A`; do not describe both fixed-answer cases as one-half.
8. Check algebraic endpoint simplifications and monotonic changes from productive versus null
   steps where those statements follow directly from the formula.

**Complete when:** all analytic targets are reproducible through public typed helpers and the
zero-denominator boundary is mathematically and computationally transparent.

## 7. Compose and audit the immutable batch computation

**Goal:** Build one internally consistent `AnswerPaths` result from one retained observable batch.

Tasks:

1. Implement `compute_answer_paths` by calling the independently tested deterministic helpers.
2. Validate every input before constructing result fields.
3. Confirm that all fields have identical path axes and describe the same leakage value and step.
4. Mark result arrays non-writeable only after computation is complete.
5. Prove repeated calls on equal inputs return exactly equal arrays and consume no random state.
6. Pass one result to read-only stand-ins for later rational and conservative filtering agents and
   prove both see equal data without mutation.
7. Vary leakage over zero, the interior fixture, and one on the same `ObservablePaths` instance;
   prove inputs and productive counts remain unchanged.
8. Vary conservatism and deliberation cost on structurally equivalent configurations and prove the
   complete answer result is unchanged.
9. Review module imports and structure for filtering, stopping, pandas, plotting, notebook logic,
   global randomness, per-path loops, and duplicated Phase 2 generation.

**Complete when:** the public function is pure, vectorized, immutable at its output boundary, and
safe to share with every later consumer.

## 8. Validate the leakage law with controlled paths

**Goal:** Confirm that simulated accumulator moments match the conditional Gaussian law under a
design fixed independently of results.

Tasks:

1. Declare the complete family of answer sign, leakage, step, and productive-count cells before
   generating canonical results.
2. Use controlled productivity patterns with fixed \(N_s\) and independent Gaussian content so
   each cell has an unambiguous analytic mean and variance.
3. Cover both answer signs, leakage zero, interior leakage `0.3`, leakage one, and patterns
   containing productive and null steps.
4. Use exact normal-theory intervals for sample means and chi-square intervals for sample
   variances, with a predeclared familywise failure allocation.
5. Treat zero-variance cases as deterministic identity checks rather than applying a chi-square
   statistic to a degenerate distribution.
6. Report the family size, allocated error probability, independent count, target, estimate, and
   interval for every assertion.
7. Add an integrated Phase 1 -> Phase 2 -> Phase 3 run as corroborating evidence without replacing
   the controlled conditional design.

**Complete when:** all nondegenerate moment estimates lie inside their predeclared analytic
intervals and every degenerate case passes exactly.

## 9. Validate conditional accuracy and endpoint behavior

**Goal:** Show that the sign choice reproduces the Gaussian CDF accuracy formula on declared cells
and handles perfect filtering correctly.

Tasks:

1. Predeclare independent path groups with fixed `(step, productive count, leakage)` values and
   sufficient counts for both answers.
2. Compare realized action correctness with the analytic target using a two-sided familywise
   Hoeffding radius or a stricter predeclared exact binomial interval.
3. Cover `alpha = 0`, `0.3`, and `1`, including low, intermediate, and fully productive counts.
4. Verify productive steps increase the signal-to-noise index and null steps weakly reduce it as
   specified by the equation.
5. Check the exact `alpha = 0, N = 0` action outcomes separately by answer and the one-half
   prior-averaged convention with a balanced or uniform answer design.
6. Confirm `horizon = 1`, `replications = 1`, all-null, all-productive, and mixed paths keep their
   expected shapes and meanings.
7. Record sample definitions, counts, targets, estimates, bounds, seed metadata, and SciPy/NumPy
   versions in diagnostics and evidence.

**Complete when:** the predicted and realized accuracy decisions agree under the predeclared
protocol and every endpoint has an explicit result rather than a skip or `NaN`.

## 10. Document and run the Phase 3 exit review

**Goal:** Leave a reviewable answer-layer API and retained evidence while preserving every earlier
phase guarantee.

Tasks:

1. Update the package README with formulas, fields, shapes, tie behavior, dependency boundaries,
   and a pure Phase 2-to-Phase 3 example.
2. Export the stable answer-layer API from `overthinking_sim.__init__`.
3. Run focused accumulator tests and the complete pytest suite.
4. Run Ruff lint and formatting checks and the notation audit.
5. Confirm the complete Phase 0-2 test gate still passes unchanged.
6. Create `simulation/review/phase3-evidence.md` with environment versions, commands, test totals,
   deterministic cases, stochastic family declarations and outcomes, and the exit decision.
7. Confirm no later formal claim status changed and no Phase 4 filtering behavior entered the
   module.
8. Resolve discrepancies without changing seeds, groups, sample sizes, or statistical bounds
   after observing whether a canonical assertion passed.

**Complete when:** every criterion in `validation.md` passes and the retained evidence supports the
Phase 3 roadmap exit condition.

## Delivery order and dependencies

- Group 1 fixes the public contract and dependency boundary used by all later groups.
- Group 2 establishes rejection, ownership, and immutability behavior before calculations are
  composed.
- Groups 3 and 4 implement independent deterministic path aggregates after Groups 1-2.
- Group 5 depends on the accumulator from Group 3 and canonical answer encoding from Phase 2.
- Group 6 depends on counts and effective variance from Group 4.
- Group 7 composes Groups 3-6 into the stable public batch.
- Groups 8 and 9 validate the distributional exit conditions after the deterministic API is
  complete.
- Group 10 is the merge gate and runs only after every implementation and validation group passes.

Phase 4 must consume the retained `ObservablePaths` and `AnswerPaths`; it must not rebuild answer
statistics inside filtering code or allow conservatism to alter the answer layer.
