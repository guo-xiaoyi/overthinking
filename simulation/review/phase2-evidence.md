# Phase 2 exit review evidence

Review date: 2026-08-03 (Europe/Zurich)

## Reviewed environment

- Python: 3.13.14 (satisfies the Python 3.12-or-later contract)
- NumPy: 2.5.1
- SciPy: 1.16.1
- PyYAML: 6.0.3
- pytest: 8.4.2
- Ruff: 0.16.1
- Parameter schema version: 1.0.0
- Canonical configurations: `interior` and `volatility_one_iid`
- Installation check: `py -3.13 -m pip install -e ".[dev]"` completed successfully.
- Reviewed direct versions, including the test-only SciPy quantile dependency, are pinned in
  `requirements.lock`.

## Canonical gate

The historical one-command gate includes all Phase 0–2 checks and was run from `simulation/`:

```powershell
py -3.13 -m overthinking_sim.phase0_check
```

Results:

- complete pytest suite: 242 passed, 0 failed, 0 skipped in 2.26 seconds;
- focused observable suite: 54 passed, 0 failed, 0 skipped in 1.05 seconds;
- Ruff lint: all checks passed;
- Ruff format: all 18 discovered files formatted; and
- notation audit: 34 registered quantities and 10 source-matched formal claims.

## Public contract and deterministic review

- `CorrectAnswer.B = 0` maps exactly to `-1.0`; `CorrectAnswer.A = 1` maps exactly to `+1.0`.
- `ObservablePaths` is frozen and slotted and contains exactly `correct_answers`,
  `productivity_indicators`, and `content_signals`.
- Answers have shape `(R,)` and `uint8` dtype. Productivity and content have shape `(R, S)`,
  retain singleton axes, and use `uint8` and `float64` respectively.
- Column zero is step one and every productivity cell uses the latent state at the identical
  `(replication, time)` position.
- Controlled scalar and mixed-array checks recover `LOW -> rho_L`, `HIGH -> rho_H`, productive-A
  mean `+mu`, productive-B mean `-mu`, and both null means zero exactly.
- All output arrays own their storage and do not alias the supplied latent buffer. Tests retain and
  compare copies of both the latent input and configuration after success and failure.
- Non-array, rank, dimension, dtype, state-code, configuration, generator-type, and duplicate-stream
  failures occur before any of the three observable streams advances. The analytic `v=0` fixture
  raises `LimitOnlyConfigurationError` under the executable-domain rule.
- Exact reconstruction from fresh generators matches one integer answer vector, one full uniform
  productivity array, and one full standard-normal content array transformed by the deterministic
  mean and configured standard deviation.
- Interior, horizon-one, replication-one, all-low, all-high, mixed, and `v=1` cases are exercised.

## RNG, isolation, common paths, and vectorization

Master entropy is `20260803`. The fixed stream plan is:

| Stream | Spawn key |
|---|---:|
| latent state | `(0,)` |
| correct answer | `(1,)` |
| productivity | `(2,)` |
| content | `(3,)` |

- Equivalent fresh master-seed metadata reproduces all arrays exactly under NumPy 2.5.1; reusing
  advanced generators consumes new draws.
- Changing only content leaves answers and productivity unchanged. Changing only productivity
  leaves answers unchanged. Changing only answers leaves productivity unchanged. With equivalent
  content streams, removing each run's deterministic mean recovers the same Gaussian innovations
  to floating-point roundoff.
- Answer draws are invariant to latent values, horizon, and all non-runtime model parameters when
  replication count and a fresh equivalent answer stream match.
- Leakage, conservatism, and deliberation cost do not change any observable array under the same
  latent input and equivalent fresh streams.
- Two read-only placeholder consumers receive the same realized array objects, and snapshots prove
  the common batch remains unchanged after both consumers finish.
- Structural review finds no global NumPy sampling, Python `random`, hidden seed or generator,
  clipping, normalization, latent regeneration, input mutation, or sampling loop. Answer,
  productivity, and content draws are vectorized over their full relevant shapes.
- The batch has no accumulator, belief, action, filter, continuation, stopping, summary, or plot
  fields. Null content is sampled and retained as Gaussian data.

## Predeclared stochastic protocol

The complete family contains `K = 26` assertions: 10 Bernoulli-frequency checks and 16 Gaussian
checks (a mean and variance for each of eight conditional groups). Familywise failure probability
is `1e-6`; each assertion receives `delta_i = 1e-6 / 26 = 3.846153846153846e-8`.

Bernoulli checks use the two-sided Hoeffding radius
`sqrt(log(2 / delta_i) / (2n))`. Gaussian means use the exact known-standard-deviation normal
interval with quantile `5.497774013480138`. Gaussian variances use SciPy's exact chi-square
quantiles for `(n - 1) S^2 / sigma^2`. The minimum conditional content count was fixed at 1,000
before generation; the smallest realized count was 228,335. Controlled cases reset equivalent
fresh canonical streams; the union bound does not require independence between assertions.

### Bernoulli frequencies

| Check | Independent `n` | Target | Estimate | Radius |
|---|---:|---:|---:|---:|
| all-low `z=1 | LOW` | 1,000,000 | 0.200000 | 0.199461 | 0.002980 |
| all-high `z=1 | HIGH` | 1,000,000 | 0.750000 | 0.749569 | 0.002980 |
| mixed `z=1 | LOW` | 500,000 | 0.200000 | 0.199208 | 0.004215 |
| mixed `z=1 | HIGH` | 500,000 | 0.750000 | 0.749650 | 0.004215 |
| interior answer A | 5,000 | 0.500000 | 0.514600 | 0.042151 |
| interior `z=1 | LOW` | 400,136 | 0.200000 | 0.199155 | 0.004712 |
| interior `z=1 | HIGH` | 599,864 | 0.750000 | 0.750035 | 0.003848 |
| `v=1` answer A | 5,000 | 0.500000 | 0.514600 | 0.042151 |
| `v=1`, `z=1 | LOW` | 400,608 | 0.200000 | 0.199157 | 0.004709 |
| `v=1`, `z=1 | HIGH` | 599,392 | 0.750000 | 0.750207 | 0.003850 |

Answer sample counts are paths, not path cells. Integrated productivity counts condition on the
realized latent array and use each cell in exactly one state group. All estimates lie within their
target-centered intervals, and each radius is smaller than the distance from its target to the
nearest Bernoulli endpoint.

### Conditional Gaussian moments

The target variance is `sigma^2 = 2.25` for every group. Mean intervals are centered on the target;
variance intervals are the equivalent sample-variance form of the allocated chi-square test.

| Configuration/group | `n` | Target mean | Mean estimate | Mean interval | Variance estimate | Variance interval |
|---|---:|---:|---:|---:|---:|---:|
| interior productive-A | 272,601 | 1.000000 | 1.001112 | [0.984205, 1.015795] | 2.251146 | [2.216655, 2.283667] |
| interior productive-B | 257,007 | -1.000000 | -1.006957 | [-1.016267, -0.983733] | 2.260972 | [2.215663, 2.284678] |
| interior null-A | 241,999 | 0.000000 | -0.002764 | [-0.016764, 0.016764] | 2.240397 | [2.214620, 2.285743] |
| interior null-B | 228,393 | 0.000000 | 0.001408 | [-0.017256, 0.017256] | 2.254791 | [2.213586, 2.286797] |
| `v=1` productive-A | 272,387 | 1.000000 | 1.001405 | [0.984199, 1.015801] | 2.254720 | [2.216642, 2.283680] |
| `v=1` productive-B | 257,065 | -1.000000 | -1.005523 | [-1.016265, -0.983735] | 2.256514 | [2.215667, 2.284674] |
| `v=1` null-A | 242,213 | 0.000000 | -0.003090 | [-0.016756, 0.016756] | 2.236384 | [2.214635, 2.285727] |
| `v=1` null-B | 228,335 | 0.000000 | -0.000204 | [-0.017258, 0.017258] | 2.259830 | [2.213582, 2.286802] |

All eight mean estimates and all eight unbiased variance estimates lie within their independently
predeclared familywise intervals. Group labels depend only on the answer and productivity streams,
which are independent of the content stream.

## Formal-claim status and exit decision

All ten `final_validation_status` fields remain null. Phase 2 validates only the observable data
generation primitive and does not support a paper lemma, proposition, theorem, or corollary.

Every Phase 2 merge criterion passes: encodings, shapes, dtypes, alignment, deterministic mappings,
pre-draw rejection, exact construction, stream isolation, reproducibility, conditional frequencies,
Gaussian moments, endpoint behavior, vectorization, and common-path reuse agree with the declared
contract. The complete Phase 0/1 gate remains green. Phase 3 may consume the retained
`ObservablePaths` arrays without regenerating them.
