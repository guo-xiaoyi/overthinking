# Phase 1 exit review evidence

Review date: 2026-08-03 (Europe/Zurich)

## Reviewed environment

- Python: 3.13.14 (satisfies the Python 3.12-or-later contract)
- NumPy: 2.5.1
- PyYAML: 6.0.3
- pytest: 8.4.2
- Ruff: 0.16.1
- Parameter schema version: 1.0.0
- Installation check: `py -3.13 -m pip install -e ".[dev]"` completed successfully.
- The reviewed direct versions, including NumPy 2.5.1, are recorded in `requirements.lock`.

## Canonical gate

The historical one-command gate now includes all Phase 1 tests and was run from `simulation/`:

```powershell
py -3.13 -m overthinking_sim.phase0_check
```

It ran the complete pytest suite, Ruff lint, Ruff format check, and notation audit. Results:

- pytest: 188 passed, 0 failed, 0 skipped in 1.39 seconds;
- focused process suite: 32 passed, 0 failed, 0 skipped in 0.31 seconds;
- Ruff lint: all checks passed;
- Ruff format: all discovered files formatted; and
- notation audit: 34 registered quantities and 10 source-matched formal claims.

## Deterministic and structural review

- `LatentState.LOW = 0` and `LatentState.HIGH = 1`; matrix axes use `(LOW, HIGH)`.
- The interior matrix is `[[0.79, 0.21], [0.14, 0.86]]`, constructed from the canonical
  `phi_L = 0.21` and `phi_H = 0.14` fields without clipping or normalization.
- Row sums, stationarity, determinant/second eigenvalue, and the closed-form distribution after
  `k = 0, 1, 2, 5` transitions pass at the declared Phase 0 floating-point tolerances.
- The `v = 1` matrix has two identical rows `[0.4, 0.6]` and loses initial-state dependence after
  one transition.
- Scalar values other than integer state codes zero and one are rejected with
  `LatentStateValidationError`; this includes booleans, floats, strings, and out-of-range integers.
- Paths retain shape `(replications, horizon)` for singleton dimensions, use `numpy.uint8`, and
  contain only zero or one. Column zero is `theta_1`; `horizon = 1` consumes initialization only.
- Stationary, explicit-low, and explicit-high initialization cases were exercised.
- The analytic `v = 0` fixture remains accepted by `load_limit_case` and every process entry point
  rejects it with the executable-domain rule. No epsilon-volatility substitute is used.

## RNG, vectorization, and phase-boundary review

- The public generator requires a keyword-only, caller-owned `numpy.random.Generator`.
- Equivalent `SeedSequence` metadata and named spawned streams reproduce exactly; reusing an
  advanced generator consumes new draws.
- Tests show that changing leakage, conservatism, productivity probabilities, signal parameters,
  or cost leaves paths unchanged under the same fresh stream.
- The implementation contains no hidden generator, seed, legacy global RNG call, Python `random`
  import, clipping, or caching.
- Sampling is vectorized over replications. The sole sampling loop follows the dependent time
  axis, and no per-replication Python loop exists.
- `process.py` returns only the latent state array and imports no observable, filtering, stopping,
  plotting, notebook, pandas, or reporting layer.

## Seeded statistical evidence

Every family uses master entropy `20260803`, `n = 20,000` independent replications per estimate,
and familywise failure probability `1e-6`. Each check receives `delta_i = 1e-6 / K`; its displayed
radius is the two-sided Hoeffding value
`sqrt(log(2 / delta_i) / (2 * n))`. These bounds, sample counts, positions, and streams were
declared in the test module before generation.

| Stream | Spawn key | Check | Target | Estimate | Radius |
|---|---:|---|---:|---:|---:|
| stationary | `(0,)` | `theta_1_high` | 0.600000 | 0.604050 | 0.019753 |
| stationary | `(0,)` | `theta_51_high` | 0.600000 | 0.600600 | 0.019753 |
| stationary | `(0,)` | `theta_200_high` | 0.600000 | 0.598700 | 0.019753 |
| transitions | `(1,)` | `high_to_low` | 0.140000 | 0.137650 | 0.019495 |
| transitions | `(1,)` | `low_to_high` | 0.210000 | 0.209300 | 0.019495 |
| persistence | `(2,)` | `low_initial_k_1` | 0.210000 | 0.207750 | 0.020187 |
| persistence | `(2,)` | `low_initial_k_2` | 0.346500 | 0.346950 | 0.020187 |
| persistence | `(2,)` | `low_initial_k_5` | 0.530383 | 0.533250 | 0.020187 |
| persistence | `(2,)` | `high_initial_k_1` | 0.860000 | 0.861450 | 0.020187 |
| persistence | `(2,)` | `high_initial_k_2` | 0.769000 | 0.767950 | 0.020187 |
| persistence | `(2,)` | `high_initial_k_5` | 0.646412 | 0.648650 | 0.020187 |
| iid | `(3,)` | `low_initial_theta_2_high` | 0.600000 | 0.601350 | 0.020187 |
| iid | `(3,)` | `low_initial_theta_3_high` | 0.600000 | 0.607450 | 0.020187 |
| iid | `(3,)` | `low_initial_theta_6_high` | 0.600000 | 0.594950 | 0.020187 |
| iid | `(3,)` | `high_initial_theta_2_high` | 0.600000 | 0.598150 | 0.020187 |
| iid | `(3,)` | `high_initial_theta_3_high` | 0.600000 | 0.601000 | 0.020187 |
| iid | `(3,)` | `high_initial_theta_6_high` | 0.600000 | 0.603100 | 0.020187 |

All 17 estimates lie within their predeclared bounds. The largest bound is below the smallest
interior transition probability, so the transition checks are not vacuous. Repeating the focused
suite reproduced the same results under NumPy 2.5.1.

## Formal-claim status and exit decision

All ten `final_validation_status` fields remain null. Phase 1 validates the latent-process
primitive and does not mark a lemma, proposition, theorem, or corollary supported.

All Phase 1 validation and merge criteria pass: deterministic transition identities, explicit
time and state contracts, RNG isolation, reproducibility, seeded frequencies, persistence, and the
i.i.d. endpoint agree with their analytic targets, while the complete Phase 0 gate remains green.
Phase 2 may consume the retained state arrays and supplied RNG-stream plan.
