# Phase 3 - Implement the Answer Layer: Validation and Merge Criteria

## Success statement

The implementation succeeds when one retained Phase 2 observable batch is converted
deterministically into leakage weights, weighted content, prefix accumulators, answer confidence,
productive counts, effective variance, sign-rule choices, realized correctness, and correctly
scoped analytic accuracy targets. Every equation must hold pathwise, both leakage endpoints and
the exact tie rule must be covered, the zero-information boundary must be visible, and seeded
conditional mean, variance, and choice-frequency checks must agree with the Gaussian theory within
predeclared familywise bounds.

The complete implemented earlier-phase suite and notation audit must remain green. Passing Phase 3
does not validate a stopping rule or establish any formal leakage comparative-static claim.

## Validation principles

- Prefer exact array, algebraic, and boundary checks before stochastic evidence.
- Exercise public primitives and the composed API rather than duplicating production equations in
  tests.
- Treat Phase 2 observations as immutable exogenous input and reuse the identical realized object
  in leakage comparisons.
- Keep answer confidence, analytic conditional accuracy, and realized correctness distinct.
- Test the strict sign rule directly; never rely on a random continuous draw to exercise an exact
  tie.
- Declare the domain of every formula. In particular, do not evaluate the Gaussian accuracy
  expression when `alpha = 0` and `N = 0`.
- Never insert epsilon, clip a probability, suppress all numerical warnings, discard an
  inconvenient conditional group, or change a canonical seed or bound after observing results.
- Use independent replications for Monte Carlo sample counts. Overlapping prefixes within one path
  are dependent and cannot be counted as independent observations.
- Keep filtering, continuation, stopping, comparative statics, and formal-claim conclusions out of
  the Phase 3 merge evidence.

## Familywise stochastic acceptance protocol

Use one familywise failure probability for the complete canonical Phase 3 stochastic family:

\[
\delta_{\mathrm{family}}=10^{-6}.
\]

Before generating or inspecting canonical estimates, enumerate all `K` conditional mean,
variance, and action-accuracy assertions. Allocate

\[
\delta_i=\frac{\delta_{\mathrm{family}}}{K}
\]

to each assertion unless a different allocation is predeclared. Any alternative allocation must
give every check positive mass, sum to no more than the familywise budget, and be recorded before
results are observed.

The canonical test definition must fix:

- master seed and Phase 1/2 stream names and spawn keys;
- reviewed NumPy and SciPy versions;
- executable fixture, replications, horizon, and one evaluated prefix per check;
- tested leakage values;
- every conditioned `(correct answer, productive count)` group;
- minimum accepted group count;
- all `K` assertions and their allocations; and
- the acceptance formula selected for each assertion type.

Every stochastic failure diagnostic and the retained evidence note must report `K`,
`delta_family`, `delta_i`, seed metadata, the group and prefix definition, actual independent
sample count, target, estimate, and acceptance interval.

### Conditional sample construction

At one fixed step \(s\), select paths by the predeclared pair \((\omega,N_s)\). Each replication
contributes at most one observation to a particular assertion. Group membership is determined by
the answer and productivity arrays and is independent of the dedicated Phase 2 Gaussian content
innovations.

Do not pool:

- multiple prefixes from one path as if independent;
- different values of \(N_s\), because their target means and variances differ;
- different leakage values unless the target is explicitly standardized and the dependence is
  accounted for; or
- the zero-information boundary with positive-variance observations.

Every predeclared group must meet its declared minimum count. An undersized group is a failed
canonical design, not a skipped assertion. The replication count may be redesigned only through a
documented pre-results change; it may not be increased selectively after seeing a failed estimate.

### Conditional accumulator means

For an applicable group with fixed \((\omega,N_s,\alpha,s)\), define

\[
m_i=\mu\chi(\omega)N_s,
\qquad
\tau_i^2=\sigma^2\left[N_s+\alpha^2(s-N_s)\right].
\]

For `n_i` independent paths, use the exact known-variance normal-theory radius

\[
r_i=\frac{\tau_i}{\sqrt{n_i}}
\Phi^{-1}\!\left(1-\frac{\delta_i}{2}\right).
\]

The check passes when

\[
|\bar y_i-m_i|\le r_i.
\]

The group must have \(\tau_i^2>0\). A sample standard error estimated from the same data must not
replace the known theoretical variance for this check.

### Conditional accumulator variances

For the same group with `n_i >= 2`, calculate the unbiased sample variance \(S_i^2\). Under the
target law,

\[
\frac{(n_i-1)S_i^2}{\tau_i^2}\sim\chi^2_{n_i-1}.
\]

The check passes when this statistic lies between the chi-square quantiles at
\(\delta_i/2\) and \(1-\delta_i/2\). Quantiles must come from the reviewed SciPy routine.
Population-variance calculations, rounded moments, and unexplained absolute tolerances do not
satisfy this criterion.

### Conditional choice accuracy

For the same positive-variance group, calculate

\[
p_i=\Phi\!\left(
\frac{\mu}{\sigma}
\frac{N_s}{\sqrt{N_s+\alpha^2(s-N_s)}}
\right).
\]

The exact tie has probability zero under this continuous law. With the realized correctness
indicator and independent count `n_i`, the default two-sided Hoeffding radius is

\[
\epsilon_i=
\sqrt{\frac{\log(2/\delta_i)}{2n_i}}.
\]

The check passes when

\[
|\widehat p_i-p_i|\le\epsilon_i.
\]

A two-sided exact-binomial inversion may replace Hoeffding only if selected and documented before
results are observed. Test both answer codes in the conditioned family so a reversed sign mapping
cannot pass through symmetry alone.

### Zero-information boundary

When `alpha = 0` and `N_s = 0`, validate exactly that:

- all leakage weights on the all-null prefix are zero;
- weighted content and the accumulator are exactly zero;
- the effective variance multiplier is zero;
- confidence is exactly one half;
- action is `B` under the tie rule;
- the applicability mask is false;
- SNR and analytic conditional accuracy are `NaN`; and
- realized correctness is false for fixed answer `A` and true for fixed answer `B`.

Do not include this group in the positive-variance stochastic family. If reporting the uniform-prior
marginal accuracy of one half, label it as a separate exact prior average rather than the
conditional Gaussian formula.

## Required automated checks

### 1. Dependency, import, and public API checks

1. `overthinking_sim` imports without notebook state or environment-specific path changes.
2. `AnswerPaths`, the primary composed function, the validation error, and selected equation
   primitives are importable from the package root.
3. Public functions and container fields have type hints, including
   `numpy.typing.NDArray` annotations.
4. `AnswerPaths` is frozen and slotted and has exactly the reviewed public fields.
5. Importing `answer_layer.py` consumes no random state and creates no generator.
6. The primary signature contains configuration and observables only; it has no RNG, seed, raw
   leakage override, latent path, filter, or stopping argument.
7. Stable logistic and Gaussian-CDF functions come from the reviewed dependency implementation;
   its declared and locked version agrees with the import environment.

### 2. Input contract and rejection behavior

For valid ordinary and singleton fixtures, the composed API accepts:

- one `ExecutableConfiguration`;
- correct answers of shape `(R,)`, dtype `uint8`, and codes zero or one;
- productivity of shape `(R, S)`, dtype `uint8`, and codes zero or one; and
- finite content of shape `(R, S)` and dtype `float64`.

Required rejected inputs include:

- a non-configuration object or analytic-only limit configuration;
- a non-`ObservablePaths` object;
- a wrong answer, productivity, or content rank or shape;
- a wrong dtype, including booleans, signed integers, floats for codes, and object arrays;
- invalid answer or productivity codes;
- `NaN`, positive infinity, or negative infinity in content;
- squeezed singleton dimensions; and
- invalid explicit leakage values passed to lower-level primitives, including booleans,
  non-numeric objects, non-finite numbers, and values outside `[0, 1]`.

Every rejection must identify the affected field and expected rule. Inputs must compare unchanged
before and after every successful and failing call.

### 3. Result shape, dtype, ownership, and immutability

For every result field, assert shape `(R, S)` under `(1, 1)`, `(1, S)`, `(R, 1)`, and ordinary
fixtures. Assert the normative dtypes:

| Fields | dtype |
|---|---|
| weights, weighted content, accumulators, confidence, effective variance, SNR, targets | `float64` |
| productive counts | `int64` |
| chosen actions | `uint8` |
| applicability and realized correctness | `bool` |

Also assert that:

1. no array has object dtype or is silently squeezed;
2. every result array is read-only;
3. no result array shares memory with an observable input;
4. result arrays do not unexpectedly alias one another;
5. `NaN` appears only in SNR and analytic targets, exactly where applicability is false; and
6. all other floating result values are finite.

### 4. Leakage-weight and weighted-content identities

With a controlled mixed productivity and content array, assert cell by cell that:

| productivity | weight | weighted content |
|---:|---:|---:|
| `1` | `1.0` | `x` |
| `0` | `alpha` | `alpha * x` |

Test negative, zero, and positive content. Changing leakage must not change a productive
contribution. No tolerance is needed for the endpoint weights. Confirm no input signal is changed,
dropped from the observable batch, resampled, clipped, rounded, or sign-corrected.

### 5. Accumulator prefix identities

For multiple paths and steps, compare every accumulator cell with an independent scalar prefix
reference. Assert:

1. column zero is the first weighted signal;
2. each replication starts from conceptual zero;
3. `y_s - y_(s-1)` agrees with weighted content to the named floating tolerance;
4. no sum crosses the replication axis;
5. changing a later signal cannot change an earlier prefix; and
6. an all-zero weighted path remains exact zero, including signed-zero inputs under the sign rule.

### 6. Productive-count identities and overflow safety

Assert at every cell:

- `N_s` equals the scalar sum of `z_1...z_s`;
- `N_s - N_(s-1) == z_s` with conceptual `N_0 = 0`;
- `0 <= N_s <= s`;
- counts are nondecreasing; and
- an all-productive horizon greater than 255 ends at the configured horizon rather than wrapping.

The tests must fail if the implementation cumulatively sums in `uint8`.

### 7. Effective-variance identities

For mixed, all-null, and all-productive paths, assert

\[
D_s=N_s+\alpha^2(s-N_s)
\]

and the per-step increment identity. Required endpoint assertions are:

| Case | Exact target |
|---|---|
| `alpha = 0` | `D == N` |
| `alpha = 1` | `D == one_based_step` |
| all productive | `D == N == one_based_step` |
| all null | `D == alpha**2 * one_based_step` |

Assert `0 <= D <= s` and confirm `D` is not multiplied by `signal_std**2` in storage.

### 8. Leakage endpoint path behavior

For `alpha_zero`:

- weights equal productivity indicators as `float64`;
- null content contributes exactly zero;
- `y` is the cumulative sum of `z * x`;
- `D == N`;
- a null step leaves accumulator, confidence, count, variance, and action unchanged; and
- a no-productive prefix follows the zero-information boundary contract.

For `alpha_one`:

- every weight is one;
- `y` is the cumulative sum of all content;
- `D_s == s`; and
- every valid prefix has a positive variance multiplier.

For every leakage value, productive increments remain identical on a common observable path.

### 9. Confidence formula and numerical stability

Automated checks must establish that:

1. confidence agrees with a reviewed scalar logistic reference on ordinary finite inputs;
2. zero accumulator maps exactly to `0.5`;
3. confidence is nondecreasing in the accumulator;
4. `q(-y)` agrees with `1 - q(y)` within the named tolerance away from endpoint saturation;
5. changing the signal scale changes confidence through `2 * mu / sigma**2` only;
6. extreme finite positive and negative accumulators produce valid finite probabilities without
   overflow warnings; and
7. source or mutation tests fail a manual-clipping or naive unstable exponential implementation.

### 10. Sign action and realized correctness

Direct controlled tests must prove:

- positive accumulators choose `A`;
- negative accumulators choose `B`;
- exact zero, positive zero, and negative zero choose `B`;
- actions retain path alignment and `uint8` encoding; and
- correctness compares each step with the one path-level correct answer, without transposition or
  a per-step answer draw.

Use both answer codes and multiple time steps so a reversed sign, incorrect tie, or broadcast-axis
bug fails deterministically.

### 11. SNR, accuracy target, and applicability

For every cell with `D > 0`, assert the exact or tolerance-named formulas for SNR and the Gaussian
CDF target. Also assert:

- applicability equals `D > 0` cell by cell;
- targets lie in `[0.5, 1.0]`;
- answer code does not enter the target;
- `N = 0, alpha > 0` is applicable with SNR zero and target one half;
- `N > 0, alpha = 0` is applicable with SNR `sqrt(N)`;
- `N = 0, alpha = 0` is not applicable and has `NaN` analytic fields; and
- the implementation emits no divide-by-zero or invalid-value warning during valid boundary
  evaluation.

### 12. Determinism, common-path reuse, and parameter separation

Tests must prove that:

1. equivalent repeated calls return equal result arrays and matching `NaN` masks;
2. calls do not change global NumPy state or a caller-owned generator created elsewhere;
3. the same observable object is accepted by multiple leakage configurations without mutation;
4. productive counts and observable arrays remain identical across those calls;
5. only documented downstream fields change with leakage;
6. conservatism and cost changes have no effect on fixed answer-layer inputs;
7. volatility and productivity-process parameters have no direct effect after `(omega, z, x)` is
   held fixed; and
8. the answer module has no import or runtime dependency on filtering or stopping code.

### 13. Conditional Gaussian law

For every predeclared positive-variance `(answer, N)` group at the fixed evaluated prefix:

1. the actual group count meets the minimum;
2. the accumulator sample mean lies within its exact normal-theory familywise interval;
3. the unbiased variance statistic lies within its familywise chi-square interval;
4. targets use the group's exact `N`, step, leakage, `mu`, and `sigma` values;
5. answer `A` and `B` mean targets have opposite signs and equal magnitude for equal `N`; and
6. failure messages contain all predeclared and realized audit metadata.

These tests validate the distribution inherited from Phase 2 content plus the Phase 3 linear
transform. They do not replace Phase 2's own conditional content checks.

### 14. Simulated conditional accuracy

For every predeclared positive-variance group:

1. calculate realized correctness from the public composed result;
2. calculate the analytic target from the public Phase 3 target field or an independent reviewed
   scalar reference;
3. verify the empirical share using the preselected familywise Bernoulli bound;
4. include both answers and at least one group with null-content exposure;
5. include exact `alpha = 0` with `N > 0` and exact `alpha = 1` where the group design provides
   sufficient observations; and
6. keep the zero-information group outside this stochastic comparison.

Do not select only favorable groups after observing estimates or pool groups with different
targets.

### 15. Vectorization and phase-boundary checks

Automated structure checks plus code review must establish that:

- path-shaped operations are vectorized over replications;
- cumulative operations run only along the time axis;
- no Python replication or time loop is used;
- no per-cell Python object or list-of-records path is built;
- no RNG, latent-process generation, observable generation, filter, continuation value, stopping
  rule, pandas table, plot, or notebook logic appears in `answer_layer.py`; and
- no formal claim status is updated by Phase 3 code or tests.

A timing benchmark is informative but not merge-blocking.

## Requirements traceability

| Requirement | Primary evidence |
|---|---|
| R1 | Module placement, dependency review, root exports, focused import tests |
| R2 | Positive input tests, parameterized rejection tests, no-mutation checks |
| R3 | Cellwise weight/increment identities and leakage endpoint tests |
| R4 | Scalar prefix references, axis tests, accumulator increment checks |
| R5 | Count/variance equations, endpoint identities, long-horizon overflow test |
| R6 | Logistic reference, zero/symmetry/monotonicity tests, extreme finite inputs |
| R7 | Direct sign/tie cases and answer-broadcast correctness checks |
| R8 | SNR/CDF reference tests, applicability mask, exact degenerate boundary |
| R9 | Field inventory, shape/dtype checks, ownership and read-only assertions |
| R10 | Signature inspection and primitive-versus-composed agreement tests |
| R11 | Repeated-call, common-path, parameter-separation, and no-RNG tests |
| R12 | Structural vectorization and import-boundary review |
| R13 | Exact mixed, singleton, all-null, all-productive, and endpoint suite |
| R14 | Predeclared normal, chi-square, and Bernoulli familywise checks |
| R15 | README, Phase 3 evidence note, full regression suite, notation audit |

## Canonical verification commands

Run from `simulation/` in the reviewed Python 3.12-or-later environment. Adjust a focused filename
only if statistical tests remain in the same module.

```bash
python -m pytest tests/test_answer_layer.py tests/test_answer_layer_statistics.py
python -m pytest
ruff check .
ruff format --check .
python -m overthinking_sim.notation_audit --check
```

If mypy is configured as a required project check, also run:

```bash
mypy src tests
```

The evidence note must record exact commands, environment versions, pass/fail/skip totals, and any
approved difference from these names. A skipped Phase 3 acceptance test requires a written reason
and blocks the roadmap exit unless the criterion is demonstrably covered elsewhere.

## Manual review

Automated checks are necessary but not sufficient. A reviewer must confirm:

1. Every public field has one theory quantity and one axis convention.
2. `q_s^alpha`, analytic conditional accuracy, and realized correctness are described as distinct
   objects.
3. The exact tie rule is visible in code, docs, and tests.
4. The zero-information boundary is flagged rather than regularized or silently averaged over the
   answer prior.
5. The same observable object is visibly reused for leakage comparisons.
6. Productive evidence always has unit weight and only null evidence is affected by leakage.
7. No hidden random state, regenerated exogenous data, clipping, epsilon, or broad warning
   suppression appears.
8. Monte Carlo groups and bounds were declared before estimates were inspected and use genuinely
   independent path observations.
9. Statistical evidence is reported as agreement on the tested domain, not as proof.
10. No filtering, stopping, finite-window threshold, notebook, plotting, or claim-status work has
    leaked into Phase 3.

## Merge-blocking failures

Do not merge if any of the following is true:

- a canonical verification command fails;
- an earlier implemented phase or notation-audit check regresses;
- an output field has the wrong shape, dtype, time alignment, or meaning;
- an observable input is mutated or regenerated;
- a result aliases mutable exogenous storage or is returned writeable;
- productive content receives a leakage weight other than one;
- `alpha = 0` or `alpha = 1` is approximated with an interior value;
- an exact tie chooses `A` or depends on a tolerance;
- counts can overflow the observable `uint8` encoding;
- the logistic calculation overflows on a valid finite input or manually clips probabilities;
- the zero-information formula is evaluated through epsilon, hidden with a global warning filter,
  or reported as ordinary conditional accuracy one half;
- an applicable SNR or analytic target differs from its theory formula;
- hidden randomness or a filtering/stopping dependency appears in the answer layer;
- the stochastic family, seed, groups, or bounds were selected after inspecting results;
- any predeclared conditional group is undersized, skipped, silently discarded, or outside its
  analytic bound; or
- a formal claim is marked supported on Phase 3 evidence alone.

## Evidence to retain with the merge

- Python, NumPy, SciPy, pytest, and Ruff versions;
- exact focused and full verification commands with pass/fail/skip totals;
- public `AnswerPaths` field inventory and signature audit;
- controlled-path algebra and leakage-endpoint results;
- direct sign and signed-zero tie results;
- zero-information applicability, `NaN`, action, and correctness results;
- confirmation of input immutability, output ownership/read-only state, and common-object reuse;
- the complete stochastic family definition and predeclaration date or commit;
- master seed, spawn keys, prefix, groups, minimum counts, actual counts, targets, estimates, bounds,
  and pass/fail results;
- structural review for vectorization, imports, hidden randomness, clipping, epsilon use, and warning
  handling; and
- reviewer confirmation that no formal-claim status was assigned.

## Roadmap exit decision

The Phase 3 exit condition is satisfied only if:

1. every public and composed answer-layer equation agrees with the theory at every controlled path
   prefix;
2. `alpha = 0`, `alpha = 1`, all-null, all-productive, singleton, long-horizon, sign, tie, and
   zero-information cases satisfy their explicit contracts;
3. every applicable predeclared conditional group passes its Gaussian mean, Gaussian variance, and
   action-accuracy checks under the familywise protocol;
4. the identical retained observable batch can be reused without mutation across leakage views;
5. no filtering or stopping concern enters the answer layer; and
6. the complete implemented Phase 0-2 regression and audit gate passes.

Passing this gate authorizes Phase 4 to implement productivity filtering against the same retained
observations. It provides tested computational evidence for the one-prefix leakage law and
conditional accuracy identity only; it does not establish `lem:leakage-rule`, a stopping-time
ordering, or another formal result.
