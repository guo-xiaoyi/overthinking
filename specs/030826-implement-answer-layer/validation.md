# Phase 3 - Implement the Answer Layer: Validation and Merge Criteria

## Success statement

The implementation succeeds when a validated Phase 2 `ObservablePaths` batch is transformed,
without randomness or mutation, into an immutable and correctly typed `AnswerPaths` batch whose
fields satisfy every answer-layer equation pathwise; the leakage-law moments and conditional
choice frequencies match their analytic targets under a predeclared familywise protocol; both
leakage endpoints and the perfect-filtering zero-count tie are explicit; and the complete Phase
0-2 gate remains green.

## Validation principles

1. Test deterministic identities before using Monte Carlo evidence.
2. Use the same public helpers in the batch implementation and analytic validation; do not keep a
   second hand-copied production formula.
3. Generate one Phase 2 batch and reuse it for leakage comparisons. Do not recreate exogenous
   paths per leakage or agent.
4. Declare stochastic cells, seeds, sample counts, family sizes, and bounds before inspecting
   canonical results.
5. Use independent path-level samples for choice-frequency assertions and condition only on labels
   that are independent of content shocks.
6. Treat cumulative floating-point identities with explicit reviewed tolerances and test exact
   endpoint identities exactly where arithmetic permits.
7. Treat `alpha = 0, N = 0` as a degenerate tied accumulator, not as an ordinary Gaussian cell and
   not as a skipped or silently clipped case.
8. Preserve failures and counterexamples in evidence. Do not adjust seeds, sample sizes, cells, or
   tolerances after observing a failure.

## Numerical tolerance policy

Exact array equality is required for:

- productive counts and chosen-action codes;
- endpoint weights at `alpha = 0` and `alpha = 1`;
- zero weighted null increments at `alpha = 0`;
- `D == N` at `alpha = 0` and `D == step` at `alpha = 1`;
- tie beliefs equal to `0.5` and tie actions equal to `CorrectAnswer.B`; and
- repeated pure computations on exactly equal inputs.

For cumulative sums, logistic symmetry, and algebraically equivalent floating expressions, tests
must declare `rtol` and `atol` beside the assertion. Default library tolerances and unexplained
round-number thresholds are not accepted. Tolerances must be scaled to the configured horizon and
floating dtype and recorded in Phase 3 evidence.

No production function may clip leakage, accumulators, effective variance, signal-to-noise values,
or beliefs to hide invalid inputs or numerical failures. Stable special functions may naturally
round a finite extreme logit to zero or one.

## Familywise stochastic acceptance protocol

Use separate predeclared assertion families for leakage-law moments and conditional-accuracy
frequencies. Set a familywise failure probability no larger than `0.01` for each family. Before
canonical generation, enumerate every nondegenerate cell in a hard-coded test table, set the
family size `K`, and allocate `delta_i = delta_family / K` unless another positive allocation is
documented in advance and sums to no more than the family limit.

Every failure message and `simulation/review/phase3-evidence.md` must identify:

- the assertion family and `K`;
- the cell's answer design, leakage, one-based step, and productive count;
- the independent sample definition and actual count;
- `delta_family` and the applicable `delta_i`;
- target, estimate, and acceptance interval or radius;
- master seed, relevant child stream name and spawn key; and
- reviewed Python, NumPy, and SciPy versions.

### Leakage-law means

For a declared cell with independent path count `n_i`, target
`m_i = signal_mean * answer_sign * productive_count`, and known accumulator standard deviation
`signal_std * sqrt(D_i)`, use the exact normal-theory interval

\[
|\bar y_i-m_i|
\le
\frac{\sigma\sqrt{D_i}}{\sqrt{n_i}}
\Phi^{-1}\!\left(1-\frac{\delta_i}{2}\right).
\]

The productivity pattern, answer sign, leakage, and evaluation step must be fixed independently of
the dedicated content shocks. Cells with `D_i = 0` are deterministic and must equal their target
exactly; they are not included in a normal-mean family as if they had positive variance.

### Leakage-law variances

For the same nondegenerate cell, compute the unbiased sample variance `S_i**2`. The check passes
when

\[
\frac{(n_i-1)S_i^2}{\sigma^2D_i}
\]

lies between chi-square quantiles at `delta_i / 2` and `1 - delta_i / 2` with `n_i - 1` degrees of
freedom. Quantiles must come from the pinned checked SciPy version. Require `n_i >= 2` and a
predeclared larger minimum appropriate to every selected cell.

### Conditional-accuracy frequencies

For a nondegenerate cell, let

\[
p_i=
\Phi\!\left(
\frac{\mu}{\sigma}
\frac{N_i}{\sqrt{N_i+\alpha_i^2(s_i-N_i)}}
\right).
\]

With `n_i` independent path outcomes, use the two-sided Hoeffding radius

\[
\epsilon_i=
\sqrt{\frac{\log(2/\delta_i)}{2n_i}}.
\]

The check passes when `abs(p_hat_i - p_i) <= epsilon_i`. A predeclared exact binomial interval may
replace Hoeffding only if it is used for every cell in the family and documented before results are
observed. Each path contributes at most one correctness outcome to a given cell; horizons do not
multiply the independent count for the same evaluated step.

### Degenerate perfect-filtering cell

For `alpha = 0, N = 0`, require deterministic checks instead of the stochastic formulas above:

- every weighted increment and accumulator through the selected all-null prefix equals zero;
- every action is `CorrectAnswer.B`;
- correctness is false for fixed answer `A` and true for fixed answer `B`; and
- a balanced answer design or exact uniform-prior average equals one half.

The analytic helper returns signal-to-noise zero and prior-averaged accuracy one half for this
cell. Evidence must label this as a boundary convention, not as a nondegenerate fixed-answer
Gaussian result.

## Required automated checks

### 1. Dependency, import, and public API checks

1. `overthinking_sim` imports without notebook state or environment-specific path changes.
2. `accumulator.py` imports no random, filtering, stopping, plotting, pandas, or notebook layer.
3. The stable `AnswerPaths` type, primary batch function, and selected analytic helpers are
   importable from the package root.
4. Public functions and fields have type hints using `numpy.typing.NDArray` where appropriate.
5. `AnswerPaths` is frozen and slotted and has exactly the documented fields.
6. Importing the module consumes no randomness and produces no arrays or configuration as a side
   effect.
7. SciPy is a direct project dependency and its reviewed direct version remains pinned in
   `requirements.lock`.

### 2. Input and output contracts

For ordinary and singleton fixtures, assert:

| Field | Shape | dtype | Additional contract |
|---|---:|---|---|
| weighted content | `(R, S)` | `numpy.float64` | finite |
| productive counts | `(R, S)` | `numpy.int64` | `0 <= N <= step` |
| effective variance | `(R, S)` | `numpy.float64` | finite, `0 <= D <= step` |
| accumulator | `(R, S)` | `numpy.float64` | finite |
| answer belief | `(R, S)` | `numpy.float64` | finite, in `[0, 1]` |
| chosen action | `(R, S)` | `numpy.uint8` | `0` or `1` |

Also prove that column zero means step one, no output is squeezed, no field has object dtype, every
output array is non-writeable, and no output aliases an observable input.

### 3. Rejection, provenance, and non-mutation checks

Reject:

- a non-`ExecutableConfiguration` object and analytic-only `v=0` configuration;
- a non-`ObservablePaths` input;
- any field with wrong rank, configured dimension, dtype, or code;
- Boolean, float, signed-integer, list, or object substitutes for canonical coded arrays;
- `NaN`, positive infinity, or negative infinity in content; and
- malformed direct-helper inputs, including inconsistent count/step pairs.

For every rejection and successful call, compare the configuration and observable arrays before
and after. There is no no-draw check because the module owns no RNG; structural inspection must
confirm it does not import or construct one.

The README and public docstring must state that callers pair observables with the configuration
that generated them because structural validation cannot reconstruct \(\mu,\sigma\) provenance.

### 4. Leakage weights and weighted-content checks

With controlled mixed productivity and content arrays, assert cell by cell that productive cells
have weight one and null cells have weight `alpha`. Check `alpha = 0`, `0.3`, and `1` without
clipping or epsilon replacement. Confirm the returned weighted content is `float64`, aligned, and
does not mutate or alias either input.

### 5. Accumulator recurrence and alignment checks

For multiple paths and steps, establish:

- `y[:, 0] == weighted_content[:, 0]`;
- `y[:, s] - y[:, s - 1]` equals the aligned weighted increment to the declared tolerance;
- cumulative summation is over time, never across paths;
- permuting paths permutes results without changing within-path values; and
- changing one content cell changes only its path at that and later steps.

Use asymmetric controlled arrays so a transpose, off-by-one index, cross-path sum, or stored
pre-sampling column fails.

### 6. Productive-count and effective-variance checks

Use all-null, all-productive, mixed, horizon-one, and multi-path arrays to verify exactly:

\[
N_s=\sum_{t\le s}z_t,
\qquad
D_s^\alpha=N_s+\alpha^2(s-N_s).
\]

Counts must use `int64`; effective variance uses `float64`. Check count monotonicity and increment
size, one-based step broadcasting, range bounds, and independence from content. At `alpha = 0`,
require exact `D == N`; at `alpha = 1`, require exact equality to the broadcast step vector.

### 7. Stable confidence checks

Calculate the expected logit scale directly from \(\mu,\sigma\) and compare the public helper with
the pinned checked `expit` for controlled negative, zero, and positive accumulators. Assert exact
`0.5` at both signed zeros, monotonicity, reviewed-tolerance symmetry, and finite `[0, 1]` outputs
for extreme finite logits. A naive overflow-prone `1 / (1 + exp(-x))` implementation is a
merge-blocking review failure even if ordinary fixtures pass.

### 8. Action, tie, and correctness checks

Assert that actions are `A` only for strictly positive accumulators and `B` for negative values,
`+0.0`, and `-0.0`. Verify canonical `uint8` encoding and `(R, S)` shape. Compare with path-level
answers using deliberately different answers across paths so incorrect broadcasting or path
reordering fails.

### 9. Leakage endpoint checks

For one retained mixed Phase 2 batch:

| Case | Required pathwise identity |
|---|---|
| `alpha = 0` | weighted content is `z * x`; null steps do not move `y`; `D == N` |
| `alpha = 1` | weighted content is `x`; `y == cumsum(x, axis=1)`; `D == step` |
| interior | productive weight is one and null weight is exactly configured leakage |

The same observable arrays must be passed to all three cases and remain unchanged afterward.

### 10. Analytic leakage-law helper checks

For controlled answer codes, counts, steps, and leakage values, verify exact or explicitly
toleranced equality to:

- mean `signal_mean * answer_sign * N`;
- variance `signal_std**2 * D`;
- signal-to-noise `N / sqrt(D)` for `D > 0`; and
- prior-averaged accuracy `ndtr((signal_mean / signal_std) * signal_to_noise)`.

Reject invalid counts and step positions. Verify the documented zero/one-half convention only at
the valid `alpha = 0, N = 0` zero-denominator boundary.

### 11. Seeded leakage-law moment checks

Use the predeclared controlled-path table and dedicated content streams to check accumulator means
and variances under both answer signs and leakage values zero, `0.3`, and one. Include productive
and null steps and at least two distinct positive productive counts. Apply the familywise normal
and chi-square protocols above. Degenerate cells must pass exact deterministic checks and must not
be padded with artificial noise.

### 12. Seeded conditional-accuracy checks

For the predeclared independent path groups, compare realized sign-choice correctness with the
Gaussian CDF target using the familywise Bernoulli protocol. Include:

- both correct answers in each nondegenerate cell or a predeclared uniform independent answer
  stream;
- `alpha = 0`, `0.3`, and `1`;
- a low positive productive count, an intermediate count, and an all-productive prefix; and
- the degenerate all-null perfect-filtering case under its separate exact rule.

Report actual path counts; do not count multiple time columns from one path as independent samples
for a single assertion.

### 13. Integrated Phase 1-3 and common-path checks

Generate a canonical Phase 1 latent batch and Phase 2 observable batch from named child streams,
then calculate Phase 3 once for each declared leakage configuration without regenerating Phase 2.
Confirm:

1. all shapes, dtypes, alignments, recurrence identities, and analytic fields pass;
2. repeating Phase 3 with identical inputs produces equal arrays without advancing any generator;
3. changing conservatism or deliberation cost changes no answer field;
4. changing leakage leaves productive counts and all Phase 2 arrays fixed; and
5. read-only stand-ins for later Bayesian and conservative agents observe the same answer paths at
   a fixed leakage.

The integrated run corroborates composition but does not replace controlled conditional-law tests.

### 14. Vectorization and phase-boundary checks

Automated checks plus code review must establish that:

- no Python loop iterates over replications or time for any path calculation;
- NumPy cumulative operations use axis one explicitly;
- no observable or latent path is generated, mutated, or copied per agent;
- there is no RNG argument, global sample, seed call, or hidden generator;
- leakage appears only in weighting, effective variance, accumulator-derived belief, and analytic
  answer targets;
- conservatism and deliberation cost do not enter calculations; and
- the module contains no filtering, continuation, stopping, dataframe, plotting, notebook, or
  reporting behavior.

A platform timing threshold is not merge-blocking. Structural vectorization and a representative
full-fixture run are sufficient.

### 15. Regression and quality checks

1. Every Phase 0, Phase 1, and Phase 2 test passes unchanged.
2. The notation audit still reports the canonical registry and ten formal claims.
3. No formal claim receives a new supported status from Phase 3 evidence alone.
4. Ruff lint and format checks pass.
5. Mypy passes only if it is an explicit project gate; otherwise public typing receives manual
   review.
6. Repeating the complete gate in the pinned environment reproduces deterministic outputs,
   seeded estimates, and statistical decisions.

## Requirements traceability

| Requirement | Evidence |
|---|---|
| R1 | Module layout, import, dependency, export, and focused-test checks |
| R2 | Configuration/observable rejection, provenance documentation, and non-mutation checks |
| R3 | Frozen/slotted batch, field shape/dtype, ownership, and write-protection checks |
| R4 | Weight, recurrence, alignment, endpoint, and vectorization checks |
| R5 | Productive-count, step-index, effective-variance, and range checks |
| R6 | Stable expit, tie, monotonicity, symmetry, and extreme-logit checks |
| R7 | Action encoding, signed-zero tie, broadcasting, and correctness checks |
| R8 | Leakage mean/variance, signal-to-noise, CDF, invalid-input, and degenerate-cell checks |
| R9 | Integrated batch consistency, purity, typing, and immutability checks |
| R10 | Common-path, irrelevant-parameter invariance, import, and phase-boundary review |
| R11 | Controlled moment, conditional-accuracy, endpoint, and integrated stochastic evidence |
| R12 | README, retained evidence, complete gate, and unchanged claim-status audit |

## Canonical verification commands

Run from `simulation/` in the pinned Python 3.12-or-later environment:

```powershell
python -m pytest tests/test_accumulator.py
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

Its historical name does not reduce the requirement that it include Phase 3 tests. If a
phase-independent replacement is introduced, preserve the old entry point or document an
intentional migration.

## Manual review

A reviewer must confirm:

1. `accumulator.py` implements the equations in `Supporting materials/text.txt` and uses the names
   and boundaries frozen in `simulation/docs/notation.md`.
2. Column zero consistently means step one, while \(y_0=N_0=0\) are conceptual initial values and
   not extra output columns.
3. Productive content always has unit weight and null content has exactly the configured leakage.
4. The action rule uses a strict positive comparison and both representations of zero choose `B`.
5. The stable logistic and Gaussian CDF behavior comes from the pinned direct dependency and no
   unreported clipping is present.
6. The `alpha = 0, N = 0` boundary distinguishes fixed-answer tie outcomes from prior-averaged
   accuracy.
7. One retained observable batch is reused across leakage and agent comparisons without mutation
   or regeneration.
8. Output arrays are non-writeable, do not alias inputs, and remain safe for later consumers.
9. Monte Carlo families, sample definitions, counts, seeds, and bounds were fixed before results
   were inspected.
10. No filtering, stopping, later formal-claim conclusion, or notebook-only model logic entered
    Phase 3.

## Merge-blocking failures

Do not merge if any of the following is true:

- any canonical command fails;
- the Phase 2 prerequisite or an earlier-phase regression remains unresolved;
- a malformed configuration or observable batch is coerced, partially processed, or mutated;
- output fields have the wrong shape, dtype, step alignment, ownership, or writeability;
- productive content receives any weight other than one or null content receives a value other
  than exact leakage;
- cumulative sums run across paths, use the wrong axis, or insert an undocumented step-zero column;
- productive counts or effective variance disagree with their pathwise definitions;
- `alpha = 0` or `alpha = 1` is implemented through an epsilon approximation;
- the confidence calculation overflows, produces `NaN`, or clips values without documentation;
- an exact accumulator tie selects `A` or uses random tie breaking;
- `alpha = 0, N = 0` yields an unexplained `NaN`, is skipped, or is misreported as one-half for
  each fixed answer;
- accumulator moment or accuracy estimates fall outside their predeclared familywise intervals;
- stochastic seeds, groups, counts, family allocations, or bounds change after a failure is seen;
- one path contributes multiple purportedly independent observations to the same accuracy cell;
- Phase 3 samples randomness or regenerates Phase 1/2 data;
- conservatism, cost, or later agent identity changes the answer batch at fixed observables and
  leakage;
- code loops over replications or time for path calculations;
- SciPy is imported by reusable package code but remains undeclared or unpinned as a direct
  dependency; or
- a later formal claim is marked supported by Phase 3 evidence alone.

## Evidence to retain with the merge

- Python, NumPy, SciPy, PyYAML, pytest, and Ruff versions;
- package version, parameter schema version, configuration names, and code revision;
- focused and full pytest pass/fail/skip totals;
- Ruff, format, and notation-audit output;
- field shapes, dtypes, finite/value ranges, non-aliasing, and write-protection results;
- exact recurrence, count, effective-variance, tie, and leakage-endpoint results;
- the reviewed floating tolerances and their horizon/dtype justification;
- proof that Phase 3 consumes no RNG and leaves Phase 2 observables unchanged;
- the controlled stochastic cell table declared before generation;
- for every leakage-law check: answer, leakage, step, productive count, independent sample count,
  target and estimated mean, normal interval, target and estimated variance, and chi-square
  interval;
- for every accuracy check: answer design, leakage, step, productive count, independent path
  count, target, estimate, family size, allocated failure probability, and acceptance radius;
- master seed, relevant content/answer stream names and spawn keys for generated evidence;
- explicit fixed-answer and prior-averaged results for `alpha = 0, N = 0`;
- confirmation that singleton, all-null, all-productive, mixed, interior, alpha-zero, and alpha-one
  cases were exercised;
- common-path and irrelevant-parameter invariance results; and
- the reviewed decision that no formal claim status changes in Phase 3.

## Roadmap exit decision

The Phase 3 exit condition is satisfied only if all answer-layer algebraic identities pass exactly
or to their declared tolerances, the leakage law's mean and variance and the conditional-accuracy
formula pass their predeclared statistical protocols, the degenerate perfect-filtering tie is
reported correctly, one immutable batch can be reused by later agents, and the complete earlier
phase gate remains green. Passing Phase 3 authorizes Phase 4 to implement productivity filters; it
does not validate stopping behavior or any later formal comparative-static claim.
