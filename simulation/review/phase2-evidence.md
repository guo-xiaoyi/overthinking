# Phase 2 exit review evidence

Review date: 2026-08-04 (Europe/Zurich)

## Reviewed environment and gate

- Python 3.13.14, NumPy 2.5.1, SciPy 1.16.1, PyYAML 6.0.3, pytest 8.4.2, Ruff
  0.16.1.
- Parameter schema 1.0.0 and executable fixture `interior`.
- All direct versions are pinned in `requirements.lock`; editable installation with
  `pip install --no-deps -e .` succeeded.
- `python -m pytest tests/test_observables.py`: 19 passed, 0 failed, 0 skipped in 0.96 s.
- `python -m overthinking_sim.phase0_check`: 233 passed, 0 failed, 0 skipped in 3.73 s;
  Ruff lint and format passed; the notation audit found 34 quantities and 10 source-matched
  formal claims.

## Contract and structural review

- `CorrectAnswer.B = 0`, `CorrectAnswer.A = 1`, with signs `-1.0` and `+1.0`.
- `ObservablePaths` is frozen and slotted and contains only answers `(R,)`, productivity `(R,S)`,
  and content `(R,S)`. Generated arrays use the reviewed dtypes, own their data, and are read-only.
- The public generator validates the complete boundary and three distinct generator objects before
  any draw. Rejection tests preserve all stream states and the supplied latent array.
- Exact reconstruction from equivalent named streams confirms one integer answer draw per path,
  one vectorized Bernoulli comparison per cell, and one standard-normal innovation per content
  cell.
- State/productivity and answer/content mappings were checked cellwise, including singleton axes,
  mixed paths, and the executable `v=1` endpoint. The analytic `v=0` object is rejected.
- Source review found no sampling loop, global RNG, hidden generator, clipping, null-content
  erasure, latent regeneration, Phase 3 quantity, filtering, or stopping dependency.
- Changing leakage, conservatism, or cost cannot enter the observable mappings. One realized,
  read-only batch can be passed by identity to multiple later consumers.

## Seeded stochastic family

The family was declared in `test_observables.py` with master entropy 910247, child order
`(latent, answer, productivity, content)`, spawn keys `(0,), (1,), (2,), (3,)`, familywise error
`1e-6`, `K=11`, and equal `delta_i=1e-6/11`. The mixed controlled latent batch has 30,000 paths
and six steps. Hoeffding radii are 0.016786 for answers (`n=30,000`) and 0.009692 for each
state-conditioned productivity check (`n=90,000`).

| Check | n | Target | Estimate | Result |
|---|---:|---:|---:|---|
| answer A | 30,000 | 0.500000 | 0.501933 | pass |
| productive given LOW | 90,000 | 0.200000 | 0.200189 | pass |
| productive given HIGH | 90,000 | 0.750000 | 0.748378 | pass |

Content groups use known-standard-deviation normal intervals for means and chi-square intervals
for unbiased variances. The target variance is 2.25 in every group.

| Group | n | Mean target | Mean estimate | Mean radius | Variance estimate | Accepted variance interval |
|---|---:|---:|---:|---:|---:|---:|
| productive-A | 42,823 | 1.0 | 0.995234 | 0.038737 | 2.251720 | [2.168790, 2.333141] |
| productive-B | 42,548 | -1.0 | -0.998891 | 0.038861 | 2.233968 | [2.168531, 2.333413] |
| null-A | 47,525 | 0.0 | 0.006454 | 0.036770 | 2.247870 | [2.172865, 2.328874] |
| null-B | 47,104 | 0.0 | -0.007294 | 0.036934 | 2.231553 | [2.172525, 2.329230] |

All predeclared groups exceed the 10,000-cell minimum and all 11 assertions pass. Fresh equivalent
seed metadata reproduces the arrays under NumPy 2.5.1; advancing a stream and changing one stream
exercise only its owned layer and documented downstream content effect.

## Exit decision

Every Phase 2 deterministic, boundary, RNG-isolation, distributional, vectorization, documentation,
and regression criterion passes. All ten formal-claim statuses remain null. This phase validates
observable generation only and assigns no formal result a supported status.
