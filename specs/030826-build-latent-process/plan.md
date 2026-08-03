# Phase 1 - Build the Latent Process: Implementation Plan

This plan is organized as numbered task groups. Complete them in order because the vectorized
sampler and stochastic checks depend on a settled deterministic transition contract.

## 1. Integrate NumPy and freeze the process API

**Goal:** Establish one package-level contract for state values, matrix order, path shape, and RNG
ownership before implementing sampling.

Tasks:

1. Add a compatible NumPy runtime range to `simulation/pyproject.toml` and pin the reviewed version
   in `requirements.lock`.
2. Create `src/overthinking_sim/process.py` with typed public declarations.
3. Define `LatentState.LOW = 0` and `LatentState.HIGH = 1` and the `uint8` path-array contract.
4. Document transition-matrix order `(LOW, HIGH)` and result shape `(replications, horizon)`.
5. Define `generate_latent_paths` to accept an `ExecutableConfiguration` and a keyword-only,
   caller-owned `numpy.random.Generator`.
6. Decide the minimal stable exports and avoid exposing test-only helpers.

**Complete when:** a reviewer can determine every state, axis, time index, configuration source,
and random-stream owner from the public signatures and docstrings.

## 2. Implement the deterministic transition reference

**Goal:** Encode the theory's two-state kernel once, in a form that sampling and tests can share.

Tasks:

1. Implement the scalar next-high-probability reference for `LOW` and `HIGH`.
2. Implement the `float64` transition matrix in `(LOW, HIGH)` order.
3. Read `low_to_high_probability` and `high_to_low_probability` from validated
   `ModelParameters`; do not add alternate raw-parameter entry points.
4. Reject invalid state codes explicitly.
5. Keep subtraction exact to ordinary floating-point behavior and never clip or renormalize.
6. Add docstrings linking code names to \(\phi_L\), \(\phi_H\), \(v\), \(\bar\nu\), and
   \(\lambda\).

**Complete when:** the kernel entries, row order, stationary distribution, and scalar reference all
agree on the reviewed Phase 0 fixtures.

## 3. Implement vectorized latent-path generation

**Goal:** Generate reproducible Markov paths efficiently across replications while preserving the
sequential time dependency.

Tasks:

1. Allocate a `uint8` result array of shape `(replications, horizon)`.
2. Sample `states[:, 0]` independently from `initial_high_probability`.
3. For each later time index, compute the next-high probability from the preceding state and draw
   all replications in one vectorized operation.
4. Handle `horizon = 1` without attempting a transition.
5. Honor stationary and explicit-override initialization, including probabilities zero and one.
6. Reject limit-only configurations at runtime even if a caller bypasses static typing.
7. Use only the supplied generator; do not seed, replace, or access global random state.
8. Return latent states only and keep the result reusable by later observable and agent-comparison
   phases.

**Complete when:** shape, dtype, values, indexing, initialization, endpoint, and RNG-ownership tests
pass for single and multiple replications.

## 4. Build deterministic correctness tests

**Goal:** Prove the process math and API behavior without relying on Monte Carlo evidence.

Tasks:

1. Test all four matrix entries and both scalar transition branches.
2. Test finite entries, `[0, 1]` bounds, and row sums.
3. Verify \((1-\bar\nu,\bar\nu)P=(1-\bar\nu,\bar\nu)\).
4. Verify the closed-form second eigenvalue \(\lambda=1-v\).
5. Verify the \(k\)-step distribution formula from stationary, all-low, all-high, and an interior
   initial probability.
6. Test the `v=1` matrix has identical rows and removes initial-state dependence after one
   transition.
7. Test path shape and `uint8` state values for horizons one and greater than one.
8. Test explicit initialization at zero and one and explicit rejection of invalid states and the
   `v=0` limit object.

**Complete when:** every algebraic or structural requirement has exact or explicitly tolerated
deterministic evidence.

## 5. Add reproducibility and RNG-isolation tests

**Goal:** Make seeded paths reproducible without coupling the process to hidden global state.

Tasks:

1. Construct canonical generators from `SeedSequence(configuration.runtime.seed)` in test or
   orchestration code.
2. Prove equivalent fresh seed-sequence metadata reproduces the same state array.
3. Prove advancing or reusing a generator consumes new draws.
4. Prove changing unrelated model parameters such as leakage or signal variance does not change
   paths when transition inputs, initialization, runtime dimensions, and fresh RNG streams match.
5. Guard against uses of module-level NumPy random functions and Python's `random` module.
6. Record the NumPy version and spawned stream keys used for canonical statistical cases.

**Complete when:** reproducibility depends only on the validated process inputs, dimensions, and
the explicit random stream.

## 6. Add seeded frequency and persistence checks

**Goal:** Demonstrate that generated paths match the analytic Markov law within predeclared Monte
Carlo error.

Tasks:

1. Define one familywise failure probability and derive per-check Hoeffding bounds as specified in
   `validation.md`.
2. Check the initial high-state frequency and selected fixed-time stationary frequencies across
   independent replications.
3. Use deterministic-high initialization and one-step paths to check \(H\to L\) frequencies.
4. Use deterministic-low initialization and one-step paths to check \(L\to H\) frequencies.
5. Check selected \(k\)-step high-state probabilities from deterministic initial states against
   \(\bar\nu+\lambda^k(p-\bar\nu)\).
6. Repeat the relevant checks for `volatility_one_iid`.
7. Include targets, estimates, sample counts, bounds, seed, and stream key in failure messages and
   merge evidence.

**Complete when:** every seeded estimate lies within its predeclared analytic bound and rerunning
the test suite reproduces the same result.

## 7. Document and run the Phase 1 exit review

**Goal:** Leave a reviewable package API and complete evidence that the roadmap exit condition is
met without regressing Phase 0.

Tasks:

1. Update the package README with a minimal explicit-RNG usage example and the state, axis, and
   time-index conventions.
2. Export the stable process API from `overthinking_sim.__init__`.
3. Run the focused process tests and the complete pytest suite.
4. Run Ruff lint and format checks and the notation audit.
5. Confirm the full Phase 0 gate still passes.
6. Review `process.py` for replication-level Python loops, global RNG use, clipping, hidden
   reseeding, and accidental observable generation.
7. Create `simulation/review/phase1-evidence.md` with versions, commands, test totals, statistical
   results, seed metadata, and the exit decision.
8. Resolve every discrepancy; do not widen a stochastic tolerance after seeing a failed result.

**Complete when:** every criterion in `validation.md` passes and the Phase 1 roadmap exit condition
is supported by retained evidence.

## Delivery order and dependencies

- Group 1 fixes the public contract used by every later group.
- Group 2 is the deterministic reference for Groups 3, 4, and 6.
- Group 3 must finish before RNG and statistical validation.
- Groups 4 and 5 may proceed independently after Group 3.
- Group 6 uses the completed sampler and the analytic targets from Group 2.
- Group 7 is the merge gate and runs only after all implementation and test groups pass.

Phase 2 must consume the generated latent-state arrays and supplied RNG-stream plan rather than
regenerating or redefining the Markov process.
