# Phase 1 - Build the Latent Process: Requirements

## Feature summary

Implement the executable two-state Markov process for the latent productivity state
\(\theta_s\in\{H,L\}\). The feature consumes the validated Phase 0 parameter contract,
constructs the transition kernel implied by \((v,\bar\nu)\), and generates reproducible
vectorized paths for one or many replications.

This is the next phase in `Supporting materials/roadmap.md`. Phase 0 has passed its exit review,
so Phase 1 must extend that implementation rather than redefine its parameter, endpoint, or
initial-state conventions.

## Context from the mission and theory

The latent state determines the productivity regime for later observable generation. Its kernel is

\[
P =
\begin{pmatrix}
1-\phi_L & \phi_L \\
\phi_H & 1-\phi_H
\end{pmatrix},
\]

where rows and columns are ordered \((L,H)\). Therefore,

- \(\Pr(\theta_{s+1}=H\mid\theta_s=L)=\phi_L\);
- \(\Pr(\theta_{s+1}=L\mid\theta_s=H)=\phi_H\);
- \(\phi_L=\bar\nu v\);
- \(\phi_H=(1-\bar\nu)v\); and
- \(\lambda=1-v\) is the second eigenvalue and persistence parameter.

The simulation intentionally restricts executable volatility to \(0<v\le 1\). This is narrower
than the full theoretical kernel domain. The named \(v\downarrow0\) fixture remains analytic-limit
metadata and must not be turned into an executable Phase 1 process.

## Decisions confirmed for this feature

- Scope is the roadmap-complete Phase 1 feature: kernel construction, stationary or explicit
  initialization, vectorized path generation, and deterministic plus seeded frequency tests.
- The public path API is NumPy-first and vectorized over replications.
- Every sampling function receives an explicit `numpy.random.Generator`; no function uses or
  mutates NumPy's global random state.
- Seeded validation uses predeclared analytic concentration bounds rather than unexplained fixed
  tolerances.
- Phase 2 observables \((z_s,x_s)\) are not generated in this feature.

## In scope

### R1. Extend the existing package

1. Add NumPy as a direct runtime dependency in `simulation/pyproject.toml` and pin the reviewed
   version in `simulation/requirements.lock`.
2. Implement the latent process in `simulation/src/overthinking_sim/process.py`.
3. Add focused tests in `simulation/tests/test_process.py`. Equivalent test splits are allowed if
   process tests remain easy to discover.
4. Export only the stable public process types, constants, and functions from
   `overthinking_sim.__init__`.
5. Keep reusable process logic under `src/`; notebooks and test helpers may orchestrate it but may
   not own indispensable transition logic.

### R2. Canonical state representation

The process API must use one documented representation throughout:

- `LatentState.LOW = 0` represents \(L\);
- `LatentState.HIGH = 1` represents \(H\);
- generated arrays have `numpy.uint8` dtype and contain only `0` and `1`; and
- transition matrices use row and column order `(LOW, HIGH)`, or equivalently `(L, H)`.

The numeric representation is an implementation convenience, not a redefinition of the theory.
Code must not rely on a truthiness shortcut where an explicit state comparison would make the
transition rule clearer.

### R3. Deterministic transition primitives

Provide typed deterministic primitives that are usable independently of sampling:

1. A transition-matrix function accepting the validated Phase 0 `ModelParameters` and returning a
   new `float64` array of shape `(2, 2)`.
2. A scalar reference function returning the probability that the next state is high for one valid
   current state.
3. Clear rejection of invalid scalar state codes; values other than `LOW` and `HIGH` must never be
   silently coerced.

The matrix must be built from the canonical derived fields already present on `ModelParameters`.
The process module must not accept independent raw \(\phi_H\), \(\phi_L\), \(v\), or \(\bar\nu\)
arguments that could bypass Phase 0 validation.

The required matrix entries are exactly:

| From / to | `LOW` | `HIGH` |
|---|---:|---:|
| `LOW` | \(1-\phi_L\) | \(\phi_L\) |
| `HIGH` | \(\phi_H\) | \(1-\phi_H\) |

No entry may be clipped, renormalized, rounded, or replaced with an epsilon.

### R4. Vectorized path-generation API

The public generator must have the following semantic contract, even if final names differ
slightly for consistency with the package:

```python
def generate_latent_paths(
    configuration: ExecutableConfiguration,
    *,
    rng: numpy.random.Generator,
) -> numpy.typing.NDArray[numpy.uint8]: ...
```

It must:

- use `configuration.runtime.replications` and `configuration.runtime.horizon`;
- use `configuration.initial_high_probability` for \(\theta_1\);
- return shape `(replications, horizon)`;
- vectorize over replications, with no Python loop that samples paths one at a time;
- permit the unavoidable sequential loop over time because a Markov path depends on its previous
  state;
- use the deterministic transition primitives rather than duplicate a differently ordered
  kernel; and
- return only latent states, not productivity indicators, content, beliefs, stopping values, or
  summaries.

The implementation may allocate transition uniforms one time step at a time or in a documented
batch. Tests must enforce the distributional and reproducibility contract, not an incidental draw
layout that prevents later safe optimization.

### R5. Time-index and initialization semantics

Path indexing is normative:

- `states[path_index, 0]` is \(\theta_1\), not a pre-model \(\theta_0\);
- the first transition produces `states[:, 1]`, which is \(\theta_2\);
- a horizon of one samples only \(\theta_1\) and performs no transition; and
- a path contains exactly `horizon` model states.

For the canonical `stationary` convention, \(\theta_1\) is sampled independently across paths
with \(\Pr(\theta_1=H)=\bar\nu\). For a validated `explicit_override`, the generator uses the
declared `initial_high_probability`, including the valid deterministic values zero and one. It
must not substitute \(\bar\nu\) for an explicit override.

### R6. Random-number ownership and reproducibility

1. Sampling APIs require a caller-owned `numpy.random.Generator` as a keyword-only argument.
2. The implementation must not call `numpy.random.seed`, module-level `numpy.random` sampling
   functions, Python's `random` module, or construct a hidden replacement generator.
3. Canonical callers create a `SeedSequence` from `configuration.runtime.seed` and construct or
   spawn generators from it. Independent validation cases use named spawned streams rather than
   arithmetic modifications of the seed.
4. Two fresh generators created from equivalent seed-sequence metadata must produce identical
   paths for the same configuration and implementation version.
5. Reusing an already-advanced generator is expected to consume new draws and need not reproduce
   the earlier path.
6. The generator must consume only the supplied stream so later phases can reuse one realized
   latent-state array when comparing agents on common exogenous paths.

Exact path stability across different NumPy versions is not promised. The reviewed NumPy version
must therefore be recorded and pinned with merge evidence.

### R7. Executable and endpoint behavior

- The reviewed interior fixture must generate an ordinary persistent chain.
- `volatility_one_iid` must generate the \(v=1\) endpoint. Its two kernel rows are identical,
  each next state has high probability \(\bar\nu\), and \(\lambda=0\).
- `volatility_zero_limit` must remain loadable only through the Phase 0 limit interface and must be
  rejected if passed to any process-construction or path-generation entry point.
- Leakage, conservatism, productivity probabilities, signal parameters, and deliberation cost do
  not affect latent paths. They remain part of the shared configuration but must not enter the
  transition calculation.
- No Phase 1 code may weaken, duplicate, or bypass Phase 0 validation.

### R8. Analytic identities

The implementation and tests must establish the following for every tested executable case:

1. All kernel entries are finite and in `[0, 1]`.
2. Each kernel row sums to one within the named Phase 0 floating-point tolerances.
3. The stationary distribution \(\pi=(1-\bar\nu,\bar\nu)\) satisfies \(\pi P=\pi\).
4. The eigenvalues are one and \(\lambda=1-v\), within an explicit numerical tolerance.
5. For an initial high-state probability \(p\), the analytic probability after \(k\) transitions
   is

   \[
   \Pr(\theta_{s+k}=H)=\bar\nu+\lambda^k(p-\bar\nu).
   \]

6. At \(v=1\), the expression above equals \(\bar\nu\) after every positive number of
   transitions, regardless of the initial probability.

Use direct algebra for the two-state eigenvalue check where possible. A general numerical
eigensolver must not be the only evidence for an identity available in closed form.

### R9. Seeded statistical validation

Seeded tests must validate the sampler, not replace the deterministic checks. They must cover:

- the initial high-state frequency;
- stationary high-state frequencies at predeclared path positions;
- the \(H\to L\) frequency from paths initialized deterministically in `HIGH`;
- the \(L\to H\) frequency from paths initialized deterministically in `LOW`;
- selected \(k\)-step high-state probabilities from both deterministic initial states; and
- the \(v=1\) endpoint.

Each estimated Bernoulli proportion must be compared with its analytic target using the
familywise Hoeffding protocol defined in `validation.md`. Sample sizes, seeds, stream spawn keys,
targets, observed estimates, and allowed deviations must be visible in test diagnostics or saved
merge evidence. A test must fail as insufficiently powered if its required sample count is zero or
its predeclared bound cannot distinguish the intended check.

### R10. Documentation, evidence, and non-regression

1. Update the package README or equivalent API documentation with the state encoding, matrix
   order, path shape, time-index convention, and explicit-RNG example.
2. Add a Phase 1 evidence note under `simulation/review/` recording the reviewed environment,
   commands, tests, NumPy version, seed metadata, statistical estimates, and exit decision.
3. Retain the Phase 0 notation and claim audits unchanged and passing.
4. Do not change any formal claim's final validation status. Phase 1 validates a model primitive,
   not a lemma, proposition, theorem, or corollary as a whole.
5. Do not create generated simulation result tables or figures; those belong to later phases.

## Out of scope

- Generating \(z_s\), \(x_s\), or the correct answer \(\omega\) (Phase 2).
- Implementing the answer accumulator, action sign rule, or conditional accuracy (Phase 3).
- Bayesian or conservative belief filtering, even though the same kernel is used later (Phase 4).
- Continuation values, thresholds, stopping rules, dynamic programming, agent comparisons, or
  comparative statics (Phases 5 and later).
- Executing a transition process at \(v=0\).
- Negative-persistence cases with \(v>1\); they are outside the intentional executable simulation
  domain frozen in Phase 0.
- Plotting, notebooks, CSV or Parquet exports, and performance benchmarking.

## Phase 1 completion rule

Phase 1 is complete only when the package exposes the reviewed deterministic kernel and vectorized
path API, all analytic identities and seeded confidence-bound checks pass for the interior and
endpoint cases, Phase 0 remains green, and the retained evidence makes the seed, NumPy version,
sample sizes, estimates, and tolerances reproducible.
