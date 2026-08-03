# Phase 2 - Generate Observables: Implementation Plan

This plan is organized as numbered task groups. Complete the contract and deterministic mappings
before adding stochastic generation, then validate the three random layers separately before the
integrated merge review.

## 1. Freeze the observable and stream contracts

**Goal:** Establish one public representation for answers and generated paths before implementing
sampling.

Tasks:

1. Create `simulation/src/overthinking_sim/observables.py` with typed public declarations.
2. Define `CorrectAnswer.B = 0` and `CorrectAnswer.A = 1`, plus the `uint8` answer-array contract.
3. Define a frozen, slotted `ObservablePaths` container with `correct_answers`,
   `productivity_indicators`, and `content_signals` fields.
4. Document the normative shapes and dtypes for every field and their alignment with the Phase 1
   `(replications, horizon)` latent-state axes.
5. Define `generate_observable_paths` with distinct keyword-only `answer_rng`, `productivity_rng`,
   and `content_rng` parameters.
6. Fix the canonical orchestration stream order as latent state, correct answer, productivity,
   content, while keeping stream construction outside the generator.
7. Decide the minimal stable package-root exports and keep statistical test helpers private.

**Complete when:** a reviewer can determine each field's meaning, shape, dtype, time index, random
stream owner, and dependency from public signatures and docstrings.

## 2. Implement input validation and deterministic mappings

**Goal:** Make the distribution parameters and array alignment inspectable without randomness.

Tasks:

1. Validate that the configuration is executable and that the latent input is a `uint8` NumPy
   array of the exact configured shape.
2. Reject invalid latent values, ranks, shapes, dtypes, non-array inputs, and limit-only
   configurations before any stream advances.
3. Validate all three RNG objects before sampling and reject object reuse across stream names.
4. Implement the answer-sign mapping `B -> -1.0`, `A -> +1.0` with explicit invalid-code errors.
5. Implement the state-to-productivity mapping `LOW -> rho_L`, `HIGH -> rho_H` using the canonical
   `ModelParameters` fields.
6. Implement the broadcast content-mean mapping
   `z * signal_mean * answer_sign[:, None]`.
7. Test all scalar cases, array shapes, singleton axes, and invalid inputs without Monte Carlo.
8. Verify that no mapping reads leakage, conservatism, cost, volatility, or stationary probability.

**Complete when:** every conditional probability and mean in the theory is recovered exactly from
valid inputs, and malformed inputs fail before consuming randomness.

## 3. Generate the path-level correct answer

**Goal:** Draw one independent uniform answer per replication and keep it fixed for all steps.

Tasks:

1. Sample a vector of length `replications` from the dedicated answer generator.
2. Return `uint8` codes containing only `CorrectAnswer.A` and `CorrectAnswer.B`.
3. Do not draw a horizon-sized answer matrix; broadcast the path-level answer only when computing
   content means.
4. Prove with fresh equivalent streams that changing latent paths or non-runtime model parameters
   leaves the answer vector identical.
5. Test one and multiple replications, including `horizon = 1`.

**Complete when:** answers have the uniform-prior contract, the required shape and dtype, and no
dependency on the latent or observable parameters.

## 4. Generate productivity indicators conditional on latent state

**Goal:** Produce \(z_s\) from the correct state-dependent Bernoulli law at every path position.

Tasks:

1. Build the full probability array from the deterministic state mapping.
2. Draw one uniform innovation per array cell from the dedicated productivity generator.
3. Compare innovations with probabilities in one vectorized operation and return `uint8`.
4. Preserve exact position alignment: `productivity_indicators[r, t]` is conditional on
   `latent_states[r, t]`.
5. Test controlled all-low, all-high, mixed, singleton, and ordinary Phase 1 arrays.
6. Prove that changing the answer or content stream does not change productivity draws.
7. Confirm that configured open-domain probabilities are used without clipping, normalization, or
   epsilon replacement.

**Complete when:** the array contract and conditional Bernoulli mapping pass deterministic and
seeded checks without any per-path or per-time sampling loop.

## 5. Generate productive and null Gaussian content

**Goal:** Produce \(x_s\) with the signed productive mean, zero null mean, and common standard
deviation.

Tasks:

1. Calculate the complete `float64` mean array from answers and productivity indicators.
2. Draw a standard-normal array of the complete path shape from the dedicated content generator.
3. Return `mean + signal_std * innovation` without clipping, rounding, sign correction, or leakage.
4. Ensure a fixed shape consumes the same count of Gaussian innovations for every answer and
   productivity realization.
5. Test all four `(answer, z)` mean cases with controlled inputs.
6. Reconstruct a draw from a fresh equivalent content stream and prove the generated output agrees
   exactly with the deterministic mean-plus-noise formula.
7. Verify that null content remains random and that its generation does not depend on the answer.

**Complete when:** productive-A, productive-B, null-A, and null-B cells have the exact structural
mapping and the full operation is vectorized.

## 6. Integrate the typed batch and common-path behavior

**Goal:** Make one generated exogenous batch safe to reuse in every later agent comparison.

Tasks:

1. Implement `generate_observable_paths` by composing the validated mappings and three named
   streams.
2. Return an `ObservablePaths` instance with owned arrays and no latent, accumulator, belief,
   stopping, or summary fields.
3. Confirm the supplied latent array and configuration are unchanged after success and failure.
4. Prove equivalent fresh master-seed metadata and canonical spawn keys reproduce the complete
   batch under the reviewed NumPy version.
5. Prove advancing or reusing any generator changes only the expected owned layer and its
   downstream content consequence.
6. Prove changing leakage, conservatism, or cost leaves all three output arrays identical when
   observable parameters and fresh streams match.
7. Add a test that passes the same batch to simple read-only placeholder consumers and verifies
   identity or exact array equality after both consumers finish.
8. Guard against global NumPy randomness, Python `random`, hidden reseeding, and hidden generator
   construction.

**Complete when:** a single batch is reproducible, stream-isolated, unchanged by agent parameters,
and demonstrably reusable without regeneration.

## 7. Add analytically bounded stochastic validation

**Goal:** Show that generated frequencies and conditional Gaussian moments match the theoretical
targets within bounds declared independently of observed results.

Tasks:

1. Fix one familywise failure probability and the complete check family before inspecting canonical
   results, as specified in `validation.md`.
2. Test the share of `A` answers against one half using a familywise Hoeffding radius.
3. Use controlled all-low and all-high latent arrays to test productivity frequencies against
   \(\rho_L\) and \(\rho_H\).
4. In a seeded end-to-end run, evaluate the conditional productivity frequencies by latent state
   and report the realized independent cell counts.
5. Test content means for productive-A, productive-B, null-A, and null-B cells with exact normal
   mean intervals based on their actual sample counts.
6. Test the corresponding content variances with familywise chi-square intervals.
7. Predeclare and enforce a minimum usable cell count; insufficient conditional samples are a
   failed test construction, not a skip.
8. Include the master seed, stream names and spawn keys, sample counts, targets, estimates, allocated
   error probabilities, and bounds in diagnostics and merge evidence.
9. Rerun the same tests for `volatility_one_iid` to show that Phase 2 consumes, but does not alter,
   the endpoint latent paths.

**Complete when:** every seeded estimate lies inside its predeclared analytic acceptance interval
and rerunning with the reviewed environment reproduces the arrays and reported estimates.

## 8. Document and run the Phase 2 exit review

**Goal:** Leave a reviewable public API and complete evidence for the roadmap exit condition
without regressing earlier phases.

Tasks:

1. Update the package README with observable formulas, answer encoding, shapes, dtypes, named stream
   construction, and a common-path reuse example.
2. Export the stable observable API from `overthinking_sim.__init__`.
3. Add SciPy to the appropriate dependency set and lock only if the selected validation
   implementation imports it.
4. Run the focused observable tests and complete pytest suite.
5. Run Ruff lint and formatting checks and the notation audit.
6. Confirm the complete Phase 0/1 gate still passes.
7. Review `observables.py` for loops, global RNG use, clipping, hidden reseeding, input mutation,
   parameter leakage, and accidental Phase 3 logic.
8. Create `simulation/review/phase2-evidence.md` with versions, commands, test totals, stream
   metadata, conditional sample counts, frequency and moment results, and the exit decision.
9. Resolve every discrepancy without changing seeds, sample definitions, or bounds after observing
   a failure.

**Complete when:** every criterion in `validation.md` passes and the retained evidence supports the
Phase 2 roadmap exit condition.

## Delivery order and dependencies

- Group 1 fixes the public data and RNG contract used by all later groups.
- Group 2 provides deterministic mappings and rejection behavior required by every generator.
- Groups 3 and 4 can be implemented independently after Group 2.
- Group 5 depends on the answer encoding and productivity representation from Groups 3 and 4.
- Group 6 composes the three stochastic layers without changing their individual contracts.
- Group 7 validates both the isolated layers and the integrated batch.
- Group 8 is the merge gate and runs only after all implementation and test groups pass.

Phase 3 must consume the retained `ObservablePaths` arrays. It must not regenerate answers,
productivity indicators, or content signals when comparing leakage values or answer rules.
