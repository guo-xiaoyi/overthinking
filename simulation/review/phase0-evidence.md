# Phase 0 exit review evidence

Review date: 2026-08-03 (Europe/Zurich)

## Reviewed environment

- Python: 3.13.14 (satisfies the Python 3.12-or-later contract)
- PyYAML: 6.0.3
- pytest: 8.4.2
- Ruff: 0.16.1
- Parameter schema version: 1.0.0
- Claim schema version: 1.0.0
- Installation check: editable installation succeeded in a newly created virtual environment using
  `requirements.lock` and `pip install --no-deps -e .`.

## Canonical gate

The one-command gate was run from `simulation/`:

```powershell
python -m overthinking_sim.phase0_check
```

It ran these commands successfully:

```text
python -m pytest
python -m ruff check .
python -m ruff format --check .
python -m overthinking_sim.notation_audit --check
```

Results:

- pytest: 156 passed, 0 failed, 0 skipped in 1.15 seconds in the clean review environment.
- Ruff lint: all checks passed.
- Ruff format: all tracked Python files already formatted.
- Notation audit: 34 registered quantities and 10 source-matched formal claims.

## Fixture review

The executable family uses `stationary_high_probability = 0.6`,
`productive_probability_low = 0.2`, and `productive_probability_high = 0.75`. The interior case
uses `volatility = 0.35`, `leakage = 0.3`, and `conservatism = 0.65`, so it is not accidentally an
endpoint. Its derived values are `phi_L = 0.21`, `phi_H = 0.14`, and `persistence = 0.65`.

Reviewed positive cases:

- `interior`: ordinary non-boundary executable baseline.
- `alpha_zero`: exact zero null-content weight; no epsilon substitution.
- `alpha_one`: full null-content retention.
- `gamma_one`: rational Bayesian productivity filtering.
- `volatility_one_iid`: `persistence = 0` and transition probabilities sum to one.
- `volatility_zero_limit`: analytic `v downarrow 0` metadata, retaining the stationary mix and
  explicitly declaring that no Phase 1 transition process exists.

The negative fixture contains 40 focused cases. The suite also applies NaN, positive infinity,
and negative infinity independently to every model, derived, runtime, and initial-state numeric
field. Every case failed with its declared diagnostic category and field.

## Registry and documentation review

- The generated glossary visibly separates input, derived, runtime, state, aggregate, and
  benchmark quantities and includes the index, prime, prior, action tie, layer-separation, and
  initial-state conventions.
- The three stopping objects have unique identifiers and meanings:
  `rational_stop_at_leakage`, `conservative_stop_at_leakage`, and `fully_bayesian_stop`.
- Default excess reasoning is the conservative stop minus the rational stop at the same leakage;
  the fully Bayesian stop is used only when a claim names it.
- Parameter source anchors were checked against the intended primitive, accumulator, filtering,
  stopping, and claim passages in `Supporting materials/text.txt` and the simulation mission.
- Generated output exactly matches `docs/notation.md`; mutation coverage proves stale output is a
  merge-blocking failure.

## Formal-claim review

- The parser found exactly four lemmas, three propositions, one theorem, and two corollaries.
- Every `(type, label)` pair matches the source in both directions, including formal labels placed
  on the line following an environment declaration.
- Mutation tests cover missing and extra source claims, duplicate source and registry labels, type
  mismatches, split-line labels, empty planned tests, removed conditioning metadata, and invalid or
  premature final statuses.
- The pathwise belief-ordering, regularity/absorption, all-null versus arbitrary-history,
  continuity/threshold, late-stopping, and low-volatility-limit qualifications were reviewed and
  retained.
- All ten `final_validation_status` values are null. No substantive formal claim is marked
  supported in Phase 0.

## Exit decision

All automated and manual Phase 0 merge criteria pass. Phase 1 may consume the parameter API and
reviewed fixtures. This decision establishes the notation contract only and is not computational
evidence for a substantive claim.
