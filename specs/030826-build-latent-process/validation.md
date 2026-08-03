# Phase 1 - Build the Latent Process: Validation and Merge Criteria

## Success statement

The implementation succeeds when the package generates correctly indexed, reproducible,
vectorized paths from the canonical two-state Markov kernel; deterministic identities hold; seeded
frequencies agree with analytic targets within predeclared confidence bounds; and the complete
Phase 0 contract remains green.

## Validation principles

- Prefer exact structure and closed-form algebra before stochastic evidence.
- Treat the supplied `numpy.random.Generator` as part of the public dependency contract.
- Test fixed-time distributions across independent replications rather than treating correlated
  observations within one path as independent samples.
- Derive stochastic acceptance bounds before running the canonical seeds.
- Never respond to a failed seeded check by clipping values, changing the seed, or widening a
  tolerance after observing the result.
- Keep \(v=0\) as analytic-limit metadata and keep \((z_s,x_s)\) out of Phase 1.

## Familywise stochastic acceptance protocol

For each predeclared family of `K` Bernoulli-proportion checks, use a familywise failure
probability

\[
\delta_{\mathrm{family}}=10^{-6}.
\]

Allocate \(\delta_i=\delta_{\mathrm{family}}/K\) to every check and calculate its two-sided
Hoeffding radius from the actual independent replication count \(n_i\):

\[
\epsilon_i =
\sqrt{\frac{\log(2/\delta_i)}{2n_i}}.
\]

The check passes when

\[
|\widehat p_i-p_i|\le\epsilon_i,
\]

where \(p_i\) is the analytic target. `K`, \(n_i\), \(p_i\), \(\widehat p_i\),
\(\epsilon_i\), the master seed, and the spawned stream key must be fixed or computed without
reference to whether the test passed. Failure output must display all of them.

If multiple positions from the same paths are checked, each position's estimate uses independent
replications at that fixed position. A union bound controls the family even though estimates at
different positions are dependent. Transition-frequency checks must use one transition from
deterministically initialized, independent paths; they must not count all transitions from a long
path as though those origin selections were independent.

The implementation may use a stricter, equally predeclared exact binomial interval only if the
method and familywise correction are documented before canonical results are inspected. Fixed
absolute tolerances without a sample-size justification do not satisfy this specification.

## Required automated checks

### 1. Dependency, import, and public API checks

1. The project installs under Python 3.12 or later with NumPy as a declared runtime dependency.
2. The reviewed NumPy version is pinned in `requirements.lock`.
3. `overthinking_sim` imports without notebook state or environment-specific path changes.
4. The stable process API is importable from the package root.
5. Public functions and return values have type hints, including `numpy.typing.NDArray` for state
   arrays.
6. Importing the module must not create a generator, set a seed, or consume randomness.

### 2. State representation and output contract

Automated checks must establish that:

- `LatentState.LOW` has value zero and `LatentState.HIGH` has value one;
- the transition matrix uses `(LOW, HIGH)` for both axes;
- generated paths have exactly shape `(replications, horizon)`;
- generated path dtype is `numpy.uint8`;
- every generated value is either zero or one;
- `states[:, 0]` is the initialized \(\theta_1\); and
- `horizon = 1` consumes no transition step and still returns a two-dimensional array.

Test at least one replication and multiple replications. Singleton dimensions must not be
silently squeezed.

### 3. Transition-kernel algebra

For the reviewed interior fixture, assert:

| Entry | Target |
|---|---:|
| `P[LOW, LOW]` | \(1-\phi_L\) |
| `P[LOW, HIGH]` | \(\phi_L\) |
| `P[HIGH, LOW]` | \(\phi_H\) |
| `P[HIGH, HIGH]` | \(1-\phi_H\) |

Also assert:

1. The scalar reference agrees with the matrix's high-state column for both valid states.
2. Every entry is finite and in `[0, 1]`.
3. Each row sums to one within the Phase 0 derived-value tolerances.
4. \((1-\bar\nu,\bar\nu)P=(1-\bar\nu,\bar\nu)\).
5. The trace/determinant or direct two-state derivation yields eigenvalues one and
   \(\lambda=1-v\).
6. Matrix powers agree with
   \(\bar\nu+\lambda^k(p-\bar\nu)\) for predeclared values including \(k=0,1,2,5\) and
   initial probabilities \(p\in\{0,\bar\nu,1\}\).
7. Invalid scalar states such as `-1`, `2`, booleans, nonintegral floats, and arbitrary strings
   raise a specific state-validation error.

Use exact assertions when the value is structurally exact and an explicitly named tolerance for
floating-point matrix products.

### 4. Initialization and time semantics

Required cases are:

| Case | Assertions |
|---|---|
| Stationary | Column zero samples high with target \(\bar\nu\). |
| Explicit low | Initial high probability zero produces only `LOW` in column zero. |
| Explicit high | Initial high probability one produces only `HIGH` in column zero. |
| Horizon one | Only initialization occurs; result shape is `(replications, 1)`. |
| Horizon two | Column one is generated by exactly one transition from column zero. |

A deterministic fake or controlled generator may be used in focused unit tests to prove threshold
direction and off-by-one behavior, provided the production API still requires a real
`numpy.random.Generator`. Seeded frequency tests separately validate real NumPy sampling.

### 5. RNG ownership and reproducibility

Tests must prove that:

1. Two fresh generators constructed from equivalent `SeedSequence` metadata produce equal arrays.
2. Calling the generator twice with the same already-advanced object consumes new draws.
3. Named streams spawned from one master `SeedSequence` reproduce when the same spawn plan is
   reconstructed.
4. The process module does not call global `numpy.random` sampling or Python `random` functions.
5. Changing leakage, conservatism, \(\rho_L\), \(\rho_H\), \(\mu\), \(\sigma\), or \(c\), while
   holding the transition fields, initialization, dimensions, and fresh stream fixed, leaves the
   latent path exactly unchanged.
6. Changing \(v\), \(\bar\nu\), initialization, dimensions, or the random stream is allowed to
   change the path and is not hidden by caching.

Do not require equality between different NumPy versions. Record the reviewed version instead.

### 6. Seeded stationary-frequency checks

Using the reviewed interior transition parameters and stationary initialization:

1. Generate the predeclared independent replication count from a named spawned stream.
2. Check the high-state frequency at \(\theta_1\), one interior time index, and the final time
   index.
3. Use \(\bar\nu\) as the target at each position.
4. Apply the familywise protocol above to all positions.

The test must use fixed positions declared in code before generation. Selecting positions because
their realized estimates look favorable is prohibited.

### 7. Seeded transition-frequency checks

Create validated in-memory executable configurations or focused fixtures that differ from the
reviewed interior case only in initialization and the minimum needed runtime dimensions.

1. Initialize every independent path in `HIGH`, generate one transition, and estimate the share
   ending in `LOW`. The target is \(\phi_H\).
2. Initialize every independent path in `LOW`, generate one transition, and estimate the share
   ending in `HIGH`. The target is \(\phi_L\).
3. Apply the familywise protocol to both estimates.
4. Require a positive predeclared replication count large enough to produce a meaningful bound;
   an empty origin class is a test construction failure, not a skipped estimate.

This design isolates transition sampling from random origin counts and makes the Bernoulli
concentration argument explicit.

### 8. Seeded persistence checks

For deterministic-low and deterministic-high initializations, check the high-state frequency after
predeclared values such as one, two, and five transitions. The analytic targets are

\[
p_k^{(H)}=\bar\nu+\lambda^k(1-\bar\nu)
\]

and

\[
p_k^{(L)}=\bar\nu-\lambda^k\bar\nu.
\]

Each estimate is taken across independent paths at one fixed position and evaluated with the
familywise protocol. These stochastic checks supplement, but do not replace, the exact matrix-power
and eigenvalue tests.

### 9. The i.i.d. endpoint and excluded limit

For `volatility_one_iid`:

- \(\lambda=0\);
- the matrix rows both equal \((1-\bar\nu,\bar\nu)\);
- one transition removes dependence on any valid initial high probability;
- fixed-time high-state frequencies after the initial position match \(\bar\nu\) within the
  predeclared familywise bounds; and
- transition frequencies match the identical-row targets.

For `volatility_zero_limit`:

- the Phase 0 limit loader still accepts it as analytic metadata;
- the ordinary executable loader still rejects it; and
- every Phase 1 matrix or path entry point rejects a limit-only configuration with an actionable
  error mentioning the executable-domain rule.

No epsilon-volatility substitute is permitted.

### 10. Vectorization and phase-boundary checks

Automated checks plus code review must establish that:

- sampling is vectorized over replications;
- no per-path Python sampling loop exists;
- any Python loop is over the dependent time axis only;
- path generation is linear in the requested number of states and does not retain unnecessary
  per-step Python objects;
- the returned array contains no \(z_s\), \(x_s\), answer, belief, or stopping fields; and
- the module imports no plotting, notebook, pandas, filtering, stopping, or reporting layer.

A timing benchmark is not merge-blocking in this phase because timing thresholds are
environment-sensitive. Structural vectorization and a representative full-fixture run are
sufficient.

### 11. Regression and quality checks

1. All existing Phase 0 tests pass unchanged.
2. The notation audit still reports the same canonical registry and ten formal claims.
3. No claim receives a non-null final validation status.
4. Ruff lint and format checks pass.
5. Mypy passes only if it is promoted to a required project check; otherwise type hints receive
   manual review.
6. Repeating the full gate with the pinned environment produces the same seeded path tests and
   statistical estimates.

## Requirements traceability

| Requirement | Evidence |
|---|---|
| R1 | Install/import, dependency, file-layout, and export checks |
| R2 | Enum, matrix-order, dtype, and state-domain tests |
| R3 | Scalar reference and exact matrix-entry tests |
| R4 | Shape, vectorization, and public generator tests |
| R5 | Stationary/override initialization and horizon edge-case tests |
| R6 | SeedSequence reproducibility and global-RNG isolation tests |
| R7 | Interior, i.i.d. endpoint, irrelevant-parameter, and limit rejection tests |
| R8 | Stationarity, eigenvalue, and matrix-power checks |
| R9 | Hoeffding-bounded stationary, transition, and persistence estimates |
| R10 | README, review evidence, complete gate, and claim-status audit |

## Canonical verification commands

Run from `simulation/` in the pinned Python 3.12-or-later environment:

```powershell
python -m pytest tests/test_process.py
python -m pytest
python -m ruff check .
python -m ruff format --check .
python -m overthinking_sim.notation_audit --check
```

The existing one-command gate may also be used because it runs the complete pytest, Ruff, format,
and notation-audit sequence:

```powershell
python -m overthinking_sim.phase0_check
```

Its historical module name does not reduce the requirement that it run all Phase 1 tests. If the
implementation introduces a phase-independent replacement command, keep the old entry point
working or document an intentional migration.

## Manual review

A reviewer must confirm:

1. `(LOW, HIGH)` order is consistent in constants, matrix axes, scalar logic, documentation, and
   tests.
2. Column zero is \(\theta_1\), and horizon counts states rather than transitions.
3. The process consumes the Phase 0 configuration and does not define a competing parameter path.
4. There is no hidden seed, generator construction, global RNG call, or per-path sampling loop.
5. The canonical stochastic family, positions, seeds, spawn keys, and bounds were declared before
   results were inspected.
6. The evidence note reports estimates and uncertainty rather than only saying that tests passed.
7. The `v=0` fixture remains non-executable and no value is clipped or normalized.
8. No Phase 2 observable or later filtering/stopping behavior has entered the feature.

## Merge-blocking failures

Do not merge if any of the following is true:

- any canonical command fails;
- matrix order or state encoding is ambiguous or inconsistent;
- a kernel entry, stationary identity, eigenvalue, or matrix-power identity fails;
- path shape, dtype, allowed values, or time indexing differs from the contract;
- a stochastic estimate falls outside its predeclared bound;
- the implementation changes seeds, streams, samples, or bounds after observing a failure;
- any process function uses global random state or hides a replacement generator;
- paths are sampled with a Python loop over replications;
- unrelated answer/filtering parameters influence the latent path;
- a limit-only `v=0` configuration generates a path;
- Phase 0 tests, notation audit, or claim registry regress; or
- a formal claim is marked supported on the strength of Phase 1 alone.

## Evidence to retain with the merge

- Python and NumPy versions and the dependency-lock revision;
- the Phase 0 parameter schema version;
- focused and full pytest pass/fail/skip totals;
- Ruff, format, and notation-audit output;
- the master seed and spawned stream keys for each canonical stochastic family;
- for every proportion check: sample count, analytic target, estimate, family size, allocated
  failure probability, and Hoeffding radius;
- confirmation that stationary, explicit-low, explicit-high, horizon-one, interior, and i.i.d.
  endpoint cases were exercised;
- confirmation that the `v=0` analytic limit was rejected by the process API; and
- reviewer confirmation of RNG isolation, vectorization, indexing, and phase boundaries.

## Roadmap exit decision

The Phase 1 exit condition is satisfied only if deterministic transition checks and seeded
frequency tests pass, stationary probabilities and persistence agree with their analytic targets,
the i.i.d. endpoint behaves as specified, and all merge criteria above are met. Passing Phase 1
authorizes Phase 2 to generate observables conditional on the retained latent paths; it does not
validate any later formal claim by itself.
