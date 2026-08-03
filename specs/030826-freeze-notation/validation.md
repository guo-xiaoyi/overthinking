# Phase 0 — Freeze Notation: Validation and Merge Criteria

## Success statement

The implementation succeeds when the repository has one deterministic, typed, machine-readable notation contract that faithfully represents the theory source, distinguishes all benchmarks and endpoints, validates an interior configuration plus every required boundary, and registers all ten formal claims without assigning unsupported conclusions.

## Validation principles

- Prefer exact structural or algebraic checks; Phase 0 does not need Monte Carlo evidence.
- Exercise the public loader and audit interfaces rather than duplicating validation logic in tests.
- Test each boundary as a semantic case, not merely as a numeric value.
- Fail loudly on source drift, invalid inputs, missing metadata, and stale generated documentation.
- Never clip probabilities, insert an epsilon for a defined endpoint, or silently turn a limit case into an executable process.

## Required automated checks

### 1. Project and API checks

1. The project installs under Python 3.12 or later.
2. `overthinking_sim` imports without notebook state or environment-specific path changes.
3. The parameter loader exposes typed, documented results.
4. YAML parsing, validation, derivation, and serialization are deterministic.
5. Ruff lint and format checks pass; mypy passes if configured as a required project check.

### 2. Valid interior case

Given the reviewed interior fixture:

- every input satisfies its open or closed domain;
- $0<\rho_L<\rho_H<1$;
- $\phi_L=\bar\nu v$;
- $\phi_H=(1-\bar\nu)v$;
- $\phi_L+\phi_H=v$;
- $\lambda=1-v$;
- transition probabilities remain in their declared domains;
- the initial high-state probability equals $\bar\nu$ unless an explicit override is present; and
- canonical serialize/reload preserves meaning and produces stable output.

### 3. Executable boundary cases

Each named fixture must load successfully and assert its meaning:

| Fixture | Required assertions |
|---|---|
| `alpha_zero` | $\alpha=0$ is accepted and documented as complete exclusion of null content; no epsilon substitution appears. |
| `alpha_one` | $\alpha=1$ is accepted and documented as full retention of null content. |
| `gamma_one` | $\gamma=1$ is accepted and selects the Bayesian productivity-filter convention. |
| `volatility_one_iid` | $v=1$ is accepted, $\lambda=0$, and $\phi_H+\phi_L=1$. |

Combinations of compatible endpoints must also validate, including the fully Bayesian benchmark $(\gamma,\alpha)=(1,0)$.

### 4. Low-volatility limit case

The `volatility_zero_limit` fixture must:

- load through the limit-case interface;
- retain $\bar\nu$ as the fixed limiting stationary mix;
- identify $v\downarrow0$ as an analytic limit;
- not calculate $\bar\nu$ by dividing $\phi_L/v$ at zero;
- be rejected by ordinary executable-configuration validation with a specific error; and
- avoid claiming a Phase 1 transition process exists at $v=0$.

### 5. Invalid parameter cases

Parameterized tests must reject:

- $v<0$, $v>1$, and ordinary executable $v=0$;
- $\bar\nu\le0$ or $\bar\nu\ge1$;
- $\rho_L\le0$, $\rho_H\ge1$, $\rho_L=\rho_H$, and $\rho_L>\rho_H$;
- $\mu\le0$, $\sigma\le0$, or $c\le0$;
- $\alpha<0$ or $\alpha>1$;
- $\gamma\le0$ or $\gamma>1$;
- zero, negative, fractional, or boolean values for positive integer runtime fields;
- negative or otherwise unsupported seed values;
- NaN and positive or negative infinity in every numeric field; and
- serialized derived values inconsistent with $(v,\bar\nu)$ beyond the named tolerance.

Every rejection must name the field and expected rule. Tests must assert the diagnostic category rather than accepting any generic exception.

### 6. Glossary and benchmark checks

Automated checks must prove that:

- every canonical registry entry expected in the glossary appears exactly once;
- the committed glossary matches generator output or the field-for-field audit;
- symbol, code name, role, domain, and endpoint content agree with the YAML source;
- $s_\alpha^{**}$ maps only to `rational_stop_at_leakage`;
- $\widehat s_\alpha$ maps only to `conservative_stop_at_leakage`;
- $s^B$ maps only to `fully_bayesian_stop`;
- the definition of excess reasoning uses $\widehat s_\alpha-s_\alpha^{**}$ by default; and
- the action tie rule and layer separation are present.

### 7. Formal-claim source audit

The parser must discover exactly these ten `(type, label)` pairs from `Supporting materials/text.txt`:

1. lemma — `lem:dominance`
2. lemma — `lem:threshold`
3. proposition — `prop:late`
4. proposition — `prop:leaknaive`
5. lemma — `lem:leakage-rule`
6. lemma — `lem:rplus`
7. proposition — `prop:iid`
8. theorem — `thm:reversal`
9. corollary — `cor:alpha0`
10. corollary — `cor:alphacrit`

The registry comparison must pass in both directions. Mutation tests or temporary-copy tests must demonstrate failures for a missing source claim, extra registry claim, duplicate label, wrong formal type, split-line label parsing failure, and empty planned-test mapping.

Each registry entry must have assumptions or conditioning text appropriate to the claim. In particular:

- `prop:late` must retain the pathwise belief-ordering premise;
- `lem:threshold` must retain its regularity and absorbing-stopping-set premises;
- `prop:leaknaive` must preserve the distinction between all-null and arbitrary histories;
- `thm:reversal` must retain its continuity and threshold conditions;
- `cor:alpha0` must retain the applicable late-stopping premise; and
- `cor:alphacrit` must identify the low-volatility limit rather than executable $v=0$.

No claim may have a supported final status in Phase 0.

## Requirements traceability

| Requirement | Evidence |
|---|---|
| R1 | Installation/import checks and configured quality commands |
| R2 | Registry schema tests and manual registry review |
| R3 | Positive and negative typed-loader tests |
| R4 | Endpoint and limit-case tests |
| R5 | Deterministic glossary generation/check plus content assertions |
| R6 | Benchmark uniqueness and excess-reasoning definition tests |
| R7 | Claim registry schema and completeness tests |
| R8 | Source parser, bidirectional comparison, and mutation tests |
| R9 | Fixture inventory and purpose-specific assertions |
| R10 | Repeat-run serialization and no-random-state checks |

## Canonical verification commands

The implementation may expose equivalent project commands, but the merge evidence must include commands covering:

```powershell
python -m pytest
ruff check .
ruff format --check .
python -m overthinking_sim.notation_audit --check
```

Run these from `simulation/` in a clean Python 3.12-or-later environment. If mypy becomes required in `pyproject.toml`, include `mypy src tests` in the merge gate.

## Manual review

Automated checks are necessary but not sufficient. A reviewer must confirm:

1. The interior fixture is scientifically plausible and is not accidentally a boundary case.
2. Each boundary fixture states why it exists and whether it is executable or limit-only.
3. The glossary is readable and visibly distinguishes primitive, derived, state, and benchmark quantities.
4. Source anchors point to the intended definitions or formal environments.
5. Claim summaries do not turn conditional results into unconditional conclusions.
6. No default, tolerance, clipping behavior, or endpoint convention is undocumented.

## Merge-blocking failures

Do not merge if any of the following is true:

- any canonical command fails;
- the source and claim registry differ;
- a formal claim has no planned test mapping;
- a claim is prematurely marked supported;
- a required fixture is absent or has the wrong validation class;
- `v=0` passes as an ordinary run without separately approved degenerate-process semantics;
- generated notation documentation is stale;
- two stopping benchmarks share an identifier or meaning;
- an invalid value is clipped or otherwise accepted silently; or
- a source conflict remains hidden or unresolved.

## Evidence to retain with the merge

- Python and dependency versions;
- the parameter and claim schema versions;
- pytest pass/fail/skip totals;
- Ruff and optional mypy results;
- notation audit output showing the ten matched claims;
- a list of positive and negative fixtures exercised; and
- reviewer confirmation of the manual checks above.

## Roadmap exit decision

The Phase 0 exit condition is satisfied only if:

1. the reviewed fixture family represents one interior case plus $\alpha=0$, $\alpha=1$, $\gamma=1$, $v=1$, and the explicit $v\downarrow0$ limit case;
2. all ten formal claims have unique, source-matched registry entries with planned tests; and
3. every automated and manual merge criterion in this document passes.

Passing Phase 0 authorizes Phase 1 to implement the latent process against this contract. It does not provide evidence for any substantive formal claim.
