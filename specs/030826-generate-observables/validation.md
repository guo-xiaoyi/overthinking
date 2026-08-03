# Phase 2 - Generate Observables: Validation and Merge Criteria

## Success statement

The implementation succeeds when it generates one path-level uniform correct answer, a
state-conditional Bernoulli productivity indicator, and a conditionally Gaussian content signal
with the required shapes, dtypes, alignment, independence construction, and reproducibility.
Seeded frequencies and moments must match their analytic targets within predeclared familywise
bounds, the same realized batch must be reusable across later agents, and every Phase 0/1 check
must remain green.

## Validation principles

- Establish encodings, shapes, conditional probability arrays, and conditional mean arrays exactly
  before using Monte Carlo evidence.
- Validate the answer, productivity, and content layers separately as well as through the public
  batch generator.
- Treat the three supplied `numpy.random.Generator` objects as named public dependencies.
- Use independent replications or conditionally independent cells when calculating sample sizes;
  never count a repeated path-level answer once per time step.
- Derive the stochastic acceptance rule before running the canonical seeds.
- Never respond to a failure by changing a seed, selecting favorable cells, clipping draws, or
  widening a bound after inspecting the estimate.
- Keep Phase 3 accumulators and every filtering or stopping quantity out of Phase 2.

## Familywise stochastic acceptance protocol

Use one familywise failure probability for the complete canonical Phase 2 stochastic family:

\[
\delta_{\mathrm{family}}=10^{-6}.
\]

Before generating canonical results, enumerate all `K` stochastic assertions and allocate

\[
\delta_i=\frac{\delta_{\mathrm{family}}}{K}
\]

to every assertion. A different predeclared allocation is allowed only if every allocation is
positive, sums to no more than \(\delta_{\mathrm{family}}\), and is documented before results are
observed. Every failure message and the Phase 2 evidence note must identify `K`, the applicable
\(\delta_i\), the sample definition, actual independent sample count, target, estimate, and
acceptance interval.

### Bernoulli proportions

For a Bernoulli-proportion assertion with independent sample count \(n_i\), use the two-sided
Hoeffding radius

\[
\epsilon_i=\sqrt{\frac{\log(2/\delta_i)}{2n_i}}.
\]

The check passes when

\[
|\widehat p_i-p_i|\le\epsilon_i.
\]

This applies to the uniform answer share and conditional productivity frequencies. Answer samples
are counted once per replication. For controlled deterministic latent arrays, productivity cells
may all be counted because their Bernoulli innovations are independent. For an end-to-end latent
path, condition on the realized state array and count cells in each predeclared state group; do not
treat the latent states themselves as independent observations.

### Gaussian conditional means

For a content group with target mean \(m_i\), known standard deviation \(\sigma\), and actual
conditionally independent count \(n_i\), use the exact normal-theory interval

\[
|\bar x_i-m_i|
\le
\frac{\sigma}{\sqrt{n_i}}
\Phi^{-1}\!\left(1-\frac{\delta_i}{2}\right).
\]

Group membership must be fixed by the generated or controlled `(answer, z)` labels and must be
independent of the dedicated content stream. The four required target means are
\(+\mu,-\mu,0,0\) for productive-A, productive-B, null-A, and null-B respectively.

### Gaussian conditional variances

For the same group with \(n_i\ge2\), calculate the unbiased sample variance \(S_i^2\). Under the
specified Gaussian law,

\[
\frac{(n_i-1)S_i^2}{\sigma^2}\sim\chi^2_{n_i-1}.
\]

The check passes when this statistic lies between the chi-square quantiles at
\(\delta_i/2\) and \(1-\delta_i/2\). Quantiles must be computed by a documented checked routine,
such as `scipy.stats`, and its reviewed version must be pinned. Population-variance calculations
or fixed absolute variance tolerances do not satisfy this criterion.

### Conditional cell sufficiency

The canonical configuration, replication count, and a minimum accepted count for each required
conditional group must be declared before generation. Every realized count must meet that minimum
and be at least two for variance checks. An undersized group is a failed canonical test design, not
a skipped assertion. Sample sizes must not be increased only after observing whether an estimate
passed.

## Required automated checks

### 1. Dependency, import, and public API checks

1. `overthinking_sim` imports without notebook state or environment-specific path changes.
2. The stable observable API is importable from the package root.
3. Public functions and fields have type hints, including `numpy.typing.NDArray` annotations.
4. `ObservablePaths` is frozen and slotted and has exactly the documented Phase 2 data fields.
5. Importing `observables.py` creates no generator, sets no seed, and consumes no randomness.
6. If SciPy provides validation quantiles, it is declared in the appropriate dependency set and
   the reviewed direct version is present in `requirements.lock`.

### 2. Correct-answer encoding and sign mapping

Automated checks must establish that:

- `CorrectAnswer.B` has value zero and `CorrectAnswer.A` has value one;
- the sign mapping returns exactly `-1.0` for `B` and `+1.0` for `A`;
- booleans, negative integers, integers above one, floats, strings, and arbitrary objects raise the
  specific answer-validation error; and
- vectorized answer signs have `float64` dtype and preserve the input path order.

The numeric encoding is an implementation choice and must not reverse the theory's sign mapping.

### 3. Input and output contracts

For both singleton and ordinary fixtures, assert:

| Array | Required shape | Required dtype | Required values |
|---|---:|---|---|
| latent input | `(R, S)` | `numpy.uint8` | `0` or `1` |
| correct answers | `(R,)` | `numpy.uint8` | `0` or `1` |
| productivity | `(R, S)` | `numpy.uint8` | `0` or `1` |
| content | `(R, S)` | `numpy.float64` | finite real draws |

Also assert that:

1. `S = horizon` and column zero represents step one for both productivity and content.
2. `horizon = 1` retains two-dimensional productivity and content arrays.
3. `replications = 1` retains a one-dimensional answer vector and two-dimensional path arrays.
4. No array has object dtype or is silently squeezed.
5. Generated output arrays do not alias the supplied latent-state buffer.
6. The latent input and configuration are unchanged after generation.

### 4. Rejection and no-draw-on-error checks

Required rejected inputs include:

- a non-`ExecutableConfiguration` object and the analytic-only `v=0` configuration;
- a latent input with the wrong rank, either dimension, dtype, or state value;
- Python lists, boolean arrays, signed integer arrays, and float arrays in place of the canonical
  Phase 1 array;
- a missing or non-`numpy.random.Generator` stream;
- one generator object supplied under two or three stream names; and
- malformed inputs to deterministic answer, state, and mean helpers.

For every rejection reachable from the public batch API, compare the states of equivalent fresh
generators before and after the call or compare their next draws. Prove that validation failure
does not partially advance any stream.

### 5. Deterministic state-to-productivity mapping

With a controlled mixed latent array, assert cell by cell that:

| Latent state | Target probability |
|---|---:|
| `LOW` | \(\rho_L\) |
| `HIGH` | \(\rho_H\) |

The probability array must be `float64`, match the latent shape, contain finite values strictly
between zero and one, and leave the input unchanged. Changing leakage, conservatism, cost, signal
mean, or signal standard deviation must not change it. No clipping or normalization is permitted.

### 6. Deterministic content-mean mapping

Use controlled answer and productivity arrays containing every combination and assert exactly:

| Answer | Productivity | Target mean |
|---|---:|---:|
| `A` | `1` | \(+\mu\) |
| `B` | `1` | \(-\mu\) |
| `A` | `0` | \(0\) |
| `B` | `0` | \(0\) |

Test multiple paths and steps so a transposed or incorrectly broadcast answer vector fails. The
result must have path shape and `float64` dtype. Changing \(\rho_L\), \(\rho_H\), leakage,
conservatism, cost, or the latent array while holding `(answer, z, mu)` fixed must not change the
mean array.

### 7. Exact draw-construction checks

For each stochastic layer, construct fresh equivalent generators from recorded `SeedSequence`
metadata and independently calculate the expected NumPy primitive draw:

1. Answer generation agrees with one uniform binary draw per replication.
2. Productivity generation agrees with one uniform array compared against the deterministic
   state-conditioned probability array.
3. Content generation agrees with one standard-normal array transformed as
   `mean + signal_std * innovation`.

These checks establish the distributional construction and stream ownership exactly for the
reviewed implementation. Tests should not freeze generated values as a compatibility promise
across NumPy versions; record the reviewed version instead.

### 8. RNG ownership and stream isolation

Tests must prove that:

1. equivalent fresh master seeds, canonical child assignments, inputs, and reviewed NumPy versions
   reproduce all three output arrays;
2. reusing an already-advanced stream consumes new draws;
3. changing only the content stream leaves answers and productivity exactly equal;
4. changing only the productivity stream leaves answers exactly equal and is allowed to change
   productivity and the downstream content mean;
5. changing only the answer stream leaves productivity exactly equal and is allowed to change
   productive content means;
6. equivalent fresh content streams yield equal standardized Gaussian innovations after removing
   each run's deterministic mean, even when answer or productivity labels differ;
7. the module calls no global NumPy sampling, Python `random`, or hidden generator constructor; and
8. the master seed, stream names, spawn keys, and NumPy version are present in merge evidence.

### 9. Common-path and irrelevant-parameter invariance

Using the same latent array and equivalent fresh streams, vary only leakage, conservatism, and
deliberation cost. The entire `ObservablePaths` batch must remain exactly equal. These parameters
belong to later layers and may not affect Phase 2.

Pass one realized batch to two read-only test consumers representing later benchmark and biased
agents. Confirm that both observe identical array objects or exactly equal values and that the
batch is unchanged afterward. Do not call `generate_observable_paths` once per consumer.

Changing \(\rho_L\), \(\rho_H\), \(\mu\), or \(\sigma\) is allowed to change the corresponding
observable layer. Changing \(v\) or \(\bar\nu\) influences observables only through a separately
generated latent path; Phase 2 must not read them to alter an already supplied state array.

### 10. Seeded uniform-answer frequency

Using the predeclared canonical answer stream:

1. Generate one answer per independent replication.
2. Estimate the share equal to `CorrectAnswer.A`.
3. Use \(p=1/2\) as the analytic target.
4. Apply the familywise Bernoulli protocol using `replications` as the sample count.

The horizon must never multiply the answer sample count because an answer is fixed within a path.

### 11. Seeded conditional-productivity frequencies

Validate the Bernoulli layer in two complementary ways:

1. Supply a predeclared all-low array and compare the productive share with \(\rho_L\).
2. Supply a predeclared all-high array and compare the productive share with \(\rho_H\).
3. Supply a predeclared mixed array and check each state-conditioned group separately.
4. Run the integrated generator on the retained Phase 1 interior path and report both conditional
   group counts and estimates.

Each check uses only cells whose latent labels match its declared group and applies the familywise
Hoeffding radius. Controlled arrays make the first three sample sizes fixed; the integrated check
conditions on the realized latent array. The same productivity cell must not appear in more than
one state group.

### 12. Seeded conditional-content moments

In the canonical integrated batch, partition content into these disjoint groups:

- productive-A, target mean \(+\mu\) and variance \(\sigma^2\);
- productive-B, target mean \(-\mu\) and variance \(\sigma^2\);
- null-A, target mean zero and variance \(\sigma^2\); and
- null-B, target mean zero and variance \(\sigma^2\).

For each group:

1. enforce the predeclared minimum sample count;
2. apply the exact familywise normal interval to the sample mean;
3. apply the exact familywise chi-square interval to the unbiased sample variance; and
4. report count, target, estimate, interval, seed, and content stream key.

Because answer and productivity labels come from streams distinct from content, conditioning on
those labels does not select Gaussian shocks. Pooling the two null-answer groups is allowed only as
an additional diagnostic; it does not replace checking that null content is centered at zero for
both answers.

### 13. Endpoint and structural cases

Required cases are:

| Case | Assertions |
|---|---|
| Interior fixture | All encodings, mappings, distributions, and integrated moments pass. |
| `horizon = 1` | One observable column is generated with no squeezing or special semantics. |
| `replications = 1` | One answer and a two-dimensional path are returned. |
| All-low latent input | Productivity target is \(\rho_L\) at every cell. |
| All-high latent input | Productivity target is \(\rho_H\) at every cell. |
| Mixed latent input | Every probability and output remains position-aligned. |
| `volatility_one_iid` | Observable generation succeeds on the valid Phase 1 endpoint path. |
| `volatility_zero_limit` | The public API rejects the non-executable configuration before draws. |

The configured productivity probabilities remain open at zero and one, while controlled
productivity arrays may contain all-zero or all-one labels to test content conditionals. Do not
create invalid executable configurations merely to force Bernoulli endpoints.

### 14. Vectorization and phase-boundary checks

Automated checks plus code review must establish that:

- answer generation has no replication loop;
- productivity and content generation have no replication or time loop;
- path-shaped NumPy operations replace per-cell Python objects;
- no latent state is regenerated or mutated;
- null content is sampled and retained rather than dropped or multiplied by leakage;
- the output has no accumulator, answer-belief, action, filtering, continuation, or stopping field;
  and
- the module imports no pandas, plotting, notebook, filtering, stopping, or reporting layer.

A timing benchmark is not merge-blocking. A representative full-fixture generation and structural
review are sufficient.

### 15. Regression and quality checks

1. Every Phase 0 and Phase 1 test passes unchanged.
2. The notation audit reports the same canonical symbol registry and ten formal claims.
3. No formal claim receives a final supported status from Phase 2 evidence.
4. Ruff lint and format checks pass.
5. Mypy passes only if it has become a project requirement; otherwise public typing receives manual
   review.
6. Repeating the complete gate in the pinned environment reproduces seeded arrays, estimates, and
   statistical decisions.

## Requirements traceability

| Requirement | Evidence |
|---|---|
| R1 | File layout, import, export, dependency, and focused-test checks |
| R2 | Correct-answer enum, dtype, shape, sign, and invalid-code tests |
| R3 | Typed batch field, shape, dtype, ownership, and singleton tests |
| R4 | Latent-input validation, non-mutation, limit rejection, and no-draw-on-error tests |
| R5 | Exact state probability, answer sign, and content mean mapping tests |
| R6 | Uniform answer construction, invariance, and frequency checks |
| R7 | Position-aligned Bernoulli construction and conditional-frequency checks |
| R8 | Mean-plus-normal construction and conditional mean/variance checks |
| R9 | Integrated batch, distinct-stream, atomic-validation, and output-consistency tests |
| R10 | SeedSequence reproducibility, spawn metadata, isolation, and common-path tests |
| R11 | Structural vectorization review and representative full-fixture run |
| R12 | README, retained evidence, complete gate, and unchanged claim-status audit |

## Canonical verification commands

Run from `simulation/` in the pinned Python 3.12-or-later environment:

```powershell
python -m pytest tests/test_observables.py
python -m pytest
python -m ruff check .
python -m ruff format --check .
python -m overthinking_sim.notation_audit --check
```

The existing one-command gate may also be used if it continues to run the complete pytest, Ruff,
format, and notation-audit sequence:

```powershell
python -m overthinking_sim.phase0_check
```

Its historical name does not reduce the requirement that it include Phase 2 tests. If the
implementation introduces a phase-independent replacement, preserve the old entry point or
document an intentional migration.

## Manual review

A reviewer must confirm:

1. One answer is drawn per replication and its sign mapping is consistent in code, tests, and
   documentation.
2. Productivity and content columns use the same \(\theta_s,z_s,x_s\) time position, with column
   zero representing step one.
3. The observable module consumes the canonical configuration and Phase 1 array without defining
   competing parameter or latent-process paths.
4. All three RNGs are caller-owned, distinctly named, distinct objects, and free of global or
   hidden random state.
5. The canonical stochastic family, sample definitions, minimum counts, seeds, streams, and bounds
   were declared before results were inspected.
6. Correct-answer samples are counted per path, while conditional productivity and content samples
   are counted only where their independence assumptions justify it.
7. Null content remains mean-zero Gaussian data and is not erased, leakage-weighted, or treated as
   a missing value.
8. The batch can be reused unchanged across later agents and no Phase 3 or filtering behavior has
   entered the feature.

## Merge-blocking failures

Do not merge if any of the following is true:

- any canonical command fails;
- the answer encoding, sign mapping, path shape, dtype, or time alignment is ambiguous or wrong;
- a latent input is coerced, reshaped, regenerated, or mutated;
- an invalid call consumes any random stream;
- the same generator object can silently own multiple named layers;
- answer, productivity, or content generation uses global randomness or a hidden generator;
- correct answers are drawn per step rather than per path;
- \(z_s\) does not use the latent state at the identical array position;
- productive or null content has the wrong conditional mean or variance;
- null content is zeroed, omitted, clipped, or weighted by leakage;
- a seeded estimate falls outside its predeclared familywise interval or a required group has fewer
  than the predeclared minimum observations;
- seeds, streams, samples, groups, or bounds are changed after observing a failure;
- code samples with a Python loop over replications or time;
- leakage, conservatism, cost, or later agent identity changes the observable batch;
- a `v=0` limit configuration reaches observable sampling;
- Phase 0/1 tests or the notation audit regress; or
- a formal claim is marked supported on Phase 2 evidence alone.

## Evidence to retain with the merge

- Python, NumPy, PyYAML, pytest, Ruff, and, if used, SciPy versions;
- the parameter schema version and configuration name;
- focused and full pytest pass/fail/skip totals;
- Ruff, format, and notation-audit output;
- master seed plus the latent, correct-answer, productivity, and content stream names and spawn keys;
- shapes, dtypes, and valid-value checks for singleton and ordinary cases;
- for every Bernoulli check: independent sample count, target, estimate, family size, allocated
  failure probability, and Hoeffding radius;
- for every Gaussian group: count, target and estimated mean, normal interval, target and estimated
  variance, and chi-square interval;
- confirmation that interior, horizon-one, replication-one, all-low, all-high, mixed, and i.i.d.
  endpoint cases were exercised;
- confirmation that the analytic `v=0` limit was rejected before any draw;
- confirmation of exact stream reconstruction, stream isolation, latent-input non-mutation,
  structural vectorization, and common-path reuse; and
- the reviewed decision that no formal claim status changes in Phase 2.

## Roadmap exit decision

The Phase 2 exit condition is satisfied only if sample moments and conditional frequencies match
their analytic targets within the predeclared Monte Carlo error protocol, all deterministic
distribution and alignment checks pass, common exogenous paths are demonstrably reusable, and the
complete earlier-phase gate remains green. Passing Phase 2 authorizes Phase 3 to compute answer
statistics from the retained arrays; it does not itself validate the leakage law or conditional
accuracy formula.
