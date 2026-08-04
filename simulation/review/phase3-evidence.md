# Phase 3 exit review evidence

Review date: 2026-08-04 (Europe/Zurich)

## Reviewed environment and gate

- Python 3.13.14, NumPy 2.5.1, SciPy 1.16.1, PyYAML 6.0.3, pytest 8.4.2, Ruff
  0.16.1.
- `python -m pytest tests/test_answer_layer.py tests/test_answer_layer_statistics.py`: 26 passed,
  0 failed, 0 skipped in 1.09 s.
- `python -m overthinking_sim.phase0_check`: 233 passed, 0 failed, 0 skipped in 3.73 s;
  Ruff lint and format passed; the notation audit found 34 quantities and 10 source-matched
  formal claims.

## Public contract and deterministic evidence

- `AnswerPaths` is frozen and slotted and has the eleven reviewed path-shaped fields. Counts are
  `int64`, actions `uint8`, applicability/correctness Boolean, and all mathematical values
  `float64`. Every returned array owns its data and is read-only.
- A controlled mixed two-path batch agrees with independent cellwise weight, weighted-content,
  prefix-sum, count, variance, confidence, action, correctness, SNR, and Gaussian-CDF references.
- Productive weights are exactly one; null weights are exactly alpha. At alpha zero, null content
  contributes zero and `D=N`; at alpha one, every weight is one and `D=s`.
- Exact, positive-zero, and negative-zero accumulator ties choose B. Stable SciPy `expit` handles
  extreme finite accumulators without overflow; `ndtr` supplies the Gaussian CDF.
- At alpha zero with `N=0`, weight, weighted content, accumulator, and `D` are zero; confidence is
  one half; action is B; applicability is false; SNR and analytic accuracy are `NaN`. Realized
  correctness is false for answer A and true for answer B.
- Counts at horizon 300 end at 300 without `uint8` overflow. Singleton axes retain path shape.
- Repeated calls are deterministic. The identical `ObservablePaths` instance was passed to both
  alpha-zero and alpha-one configurations and remained byte-for-byte unchanged. No result aliases
  exogenous storage.
- Source review found no randomness, loop over paths or time, clipping, epsilon denominator,
  filtering, continuation, stopping, plotting, or reporting dependency.

## Seeded conditional family

The family was declared in `test_answer_layer_statistics.py` before generation: master entropy
318602, canonical child spawn keys `(0,), (1,), (2,), (3,)`, 50,000 independent paths, horizon and
evaluated step four, conditioned group `N=1`, both answer codes, alpha in `{0,1}`, minimum group
count 5,000, familywise error `1e-6`, `K=12`, and equal `delta_i=1e-6/12`.

Each row reports the mean and unbiased variance of the conditional accumulator plus realized and
analytic action accuracy. Mean acceptance uses the exact known-variance normal radius; variance
uses the displayed familywise chi-square interval; accuracy uses the displayed Hoeffding radius.

| alpha | Answer | n | Mean target | Mean estimate +/- radius | Variance target | Variance estimate / interval | Accuracy estimate / target +/- radius |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | A | 10,222 | 1.0 | 0.994770 +/- 0.079519 | 2.25 | 2.278061 / [2.085356, 2.422781] | 0.742907 / 0.747507 +/- 0.028831 |
| 0 | B | 10,251 | -1.0 | -0.999845 +/- 0.079406 | 2.25 | 2.302813 / [2.085584, 2.422531] | 0.743927 / 0.747507 +/- 0.028790 |
| 1 | A | 10,222 | 1.0 | 0.974153 +/- 0.159037 | 9.00 | 8.912119 / [8.341425, 9.691125] | 0.630796 / 0.630559 +/- 0.028831 |
| 1 | B | 10,251 | -1.0 | -0.996404 +/- 0.158812 | 9.00 | 8.941955 / [8.342335, 9.690124] | 0.632231 / 0.630559 +/- 0.028790 |

Every group exceeds its predeclared minimum, and all 12 assertions pass. Each replication
contributes only its fixed step-four prefix; no overlapping prefixes are pooled. The exact
zero-information case is validated separately rather than included in this Gaussian family.

## Exit decision

Every Phase 3 equation, dtype, axis, endpoint, tie, degeneracy, common-path, parameter-separation,
conditional-law, and regression criterion passes. This evidence supports the one-prefix answer
law on the tested domain only. It does not validate `lem:leakage-rule`, a stopping-time ordering,
or any other formal claim; all ten formal-claim statuses remain null.
