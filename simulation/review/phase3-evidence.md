# Phase 3 exit evidence

## Decision

**Pass.** The retained Phase 2 observables deterministically produce an aligned, immutable
`AnswerPaths` batch. Exact path equations, both leakage endpoints, stable beliefs, the sign/tie
rule, controlled Gaussian moments, conditional accuracy, and the complete Phase 0-2 regression
gate all pass. Phase 4 may consume these paths without rebuilding answer statistics.

This decision validates Phase 3 definitions and distributional identities only. None of the ten
registered later filtering, stopping, leakage-comparative-static, or reversal claims changed
status.

## Reviewed environment and commands

- Base revision: `766f921` on `030826-implement-answer-layer`, plus the reviewed Phase 3 working
  changes.
- Package/schema: `overthinking-sim 0.1.0`, parameter schema `1.0.0`.
- OS/runtime: Windows, Python `3.13.14`.
- Direct numerical dependencies: NumPy `2.5.1`, SciPy `1.16.1`, PyYAML `6.0.3`.
- Development tools: pytest `8.4.2`, Ruff `0.16.1`.
- Canonical configuration: `interior`; endpoint and singleton cases use structural replacements
  of the same validated fixture or the reviewed Phase 0 endpoint fixtures.

Commands run from `simulation/`:

```powershell
py -3.13 -m pytest tests/test_accumulator.py -q
py -3.13 -m pytest -q
py -3.13 -m ruff check .
py -3.13 -m ruff format --check .
py -3.13 -m overthinking_sim.notation_audit --check
py -3.13 -m overthinking_sim.phase0_check
```

The focused result is `38 passed`. The complete result is `280 passed`, with no failures, skips,
or xfails. Ruff lint and formatting pass. The notation audit reports 34 registered quantities and
10 source-matched formal claims.

## Deterministic contract results

The focused suite verifies these retained facts:

- Every field keeps `(replications, horizon)` axes, including `(1, 1)`. Floating fields are finite
  `float64`; counts are `int64`; actions are canonical `uint8` codes.
- `AnswerPaths` is frozen and slotted. Its constructor defensively copies every array, every stored
  array is non-writeable, and no field aliases an observable input.
- Validation rejects wrong objects, ranks, configured dimensions, dtypes, codes, and `NaN` or
  either infinity. Both accepted and rejected calls leave all observable arrays unchanged.
- Productive weights are exactly one. Null weights are exactly `0`, `0.3`, or `1` in the declared
  endpoint/interior cases, with no clipping or epsilon substitution.
- Column zero equals the first weighted increment. Later accumulator differences reproduce their
  aligned increment, cumulative summation is on axis one, and path permutations remain pathwise.
- Counts start with `z[:, 0]`, are nondecreasing by zero or one, and never exceed the one-based
  step. At `alpha=0`, `D == N` exactly; at `alpha=1`, `D == step` exactly.
- Beliefs match SciPy `expit`, are finite in `[0, 1]`, equal `0.5` at either signed zero, remain
  monotone, satisfy reviewed floating-point symmetry, and handle logits from finite accumulators
  of magnitude `1e308` without an overflow warning or `NaN`.
- Actions choose `A` only for a strictly positive accumulator. Negative values and both signed
  zeros choose `B`. Correctness broadcasts the path-level answer over time only.
- Repeated calls are bitwise equal and consume no random state. Changing leakage on the same
  observable object leaves counts and all Phase 2 arrays fixed. Changing volatility, stationary
  probability, productivity probabilities, conservatism, or deliberation cost after paths are
  fixed changes no answer field. Changing signal mean or standard deviation changes beliefs and
  analytic accuracy, but not weights, counts, effective steps at fixed leakage, accumulators, or
  actions.
- An integrated named-stream Phase 1 -> Phase 2 -> Phase 3 run passes at `(100, 8)`. Read-only
  stand-ins for later rational and conservative agents receive the same immutable arrays.

The cumulative comparison tolerance is scaled to the tested path: with binary64 epsilon
`2.220446049250313e-16`, the relative tolerance is `8 * epsilon * horizon`, and the absolute
tolerance additionally multiplies by `max(1, max(abs(weighted_increment)))`. Exact integer,
encoding, endpoint, tie, and repeatability checks use zero tolerance.

## Controlled leakage-law family

The cell table, sample count, seed, and bounds were declared before canonical generation. Each row
uses 25,000 independent content paths with the displayed fixed productivity prefix. Correct-answer
signs are checked separately. The content family uses master seed `20260803`; row `i` uses NumPy
`SeedSequence.spawn(8)` child key `(i,)`.

Means and variances are separate families with `K=8` and familywise failure probability `0.01`
each, so `delta_i=0.00125`. Mean acceptance uses the exact known-normal two-sided interval.
Variance acceptance uses the two-sided chi-square statistic with 24,999 degrees of freedom. The
last column in each pair is the predeclared acceptance interval for the estimate.

| answer | alpha | step | N | mean target | mean estimate | mean interval | variance target | variance estimate | variance interval |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B | 0.0 | 4 | 2 | -2.0000 | -1.9986 | [-2.0433, -1.9567] | 4.5000 | 4.5848 | [4.3712, 4.6310] |
| B | 0.3 | 4 | 2 | -2.0000 | -2.0190 | [-2.0452, -1.9548] | 4.9050 | 4.8851 | [4.7646, 5.0478] |
| B | 0.3 | 5 | 3 | -3.0000 | -3.0164 | [-3.0546, -2.9454] | 7.1550 | 7.2142 | [6.9503, 7.3633] |
| B | 1.0 | 4 | 2 | -2.0000 | -2.0243 | [-2.0612, -1.9388] | 9.0000 | 8.9731 | [8.7425, 9.2621] |
| A | 0.0 | 4 | 2 | 2.0000 | 2.0027 | [1.9567, 2.0433] | 4.5000 | 4.4671 | [4.3712, 4.6310] |
| A | 0.3 | 4 | 2 | 2.0000 | 1.9738 | [1.9548, 2.0452] | 4.9050 | 4.8705 | [4.7646, 5.0478] |
| A | 0.3 | 5 | 3 | 3.0000 | 3.0220 | [2.9454, 3.0546] | 7.1550 | 7.1638 | [6.9503, 7.3633] |
| A | 1.0 | 4 | 2 | 2.0000 | 1.9832 | [1.9388, 2.0612] | 9.0000 | 8.9753 | [8.7425, 9.2621] |

Every estimate is inside its declared interval. The separate degenerate `alpha=0, N=0` check uses
no chi-square statistic: all weighted increments and accumulators are exactly zero.

## Controlled conditional-accuracy family

The accuracy cells use 25,000 independent paths each, a balanced alternating `B/A` answer design,
master seed `20260804`, and `SeedSequence.spawn(9)` child key `(i,)`. The family has `K=9`,
familywise failure probability `0.01`, and `delta_i=0.0011111111111111111`. Its two-sided
familywise Hoeffding radius is `0.012244`. Each interval below is target plus or minus that radius.

| alpha | step | N | target | estimate | acceptance interval |
|---:|---:|---:|---:|---:|---:|
| 0.0 | 4 | 1 | 0.747507 | 0.746000 | [0.735263, 0.759751] |
| 0.0 | 4 | 2 | 0.827111 | 0.821040 | [0.814867, 0.839355] |
| 0.0 | 4 | 4 | 0.908789 | 0.909520 | [0.896545, 0.921033] |
| 0.3 | 4 | 1 | 0.722931 | 0.721920 | [0.710687, 0.735175] |
| 0.3 | 4 | 2 | 0.816750 | 0.819760 | [0.804506, 0.828994] |
| 0.3 | 4 | 4 | 0.908789 | 0.908880 | [0.896545, 0.921033] |
| 1.0 | 4 | 1 | 0.630559 | 0.622360 | [0.618315, 0.642803] |
| 1.0 | 4 | 2 | 0.747507 | 0.746240 | [0.735263, 0.759751] |
| 1.0 | 4 | 4 | 0.908789 | 0.909120 | [0.896545, 0.921033] |

Every estimate is inside its declared interval. Direct algebraic checks also show that productive
steps increase the signal-to-noise index and null steps weakly reduce it in the tested mixed path.

## Perfect-filtering boundary

For the separate all-null `alpha=0, N=0` case, all weighted increments and accumulators equal zero
exactly and every action is `CorrectAnswer.B`. Correctness is therefore false for fixed answer `A`
and true for fixed answer `B`. The exact balanced/uniform-prior average is one half. The public
signal-to-noise helper returns zero and `prior_averaged_conditional_accuracy` returns `0.5` without
a warning or `NaN`; neither helper describes each fixed-answer case as one half.

## Phase boundary review

`accumulator.py` imports only NumPy, SciPy special functions, and Phase 0/2 parameter and observable
types. It accepts no RNG, performs no sampling, and has no path loop, filtering, stopping,
dataframe, plotting, notebook, or reporting dependency. SciPy is now a direct runtime dependency
in `pyproject.toml` and version `1.16.1` remains pinned in `requirements.lock`.
