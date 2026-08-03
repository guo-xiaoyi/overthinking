# Phase 0 — Freeze Notation: Implementation Plan

This plan is organized as numbered task groups. Complete the groups in order because later work depends on the canonical registries established earlier.

## 1. Establish the Phase 0 package skeleton

**Goal:** Create the smallest installable Python project that can own and test the notation contract.

Tasks:

1. Create `simulation/pyproject.toml` for Python 3.12 or later.
2. Add the `src/overthinking_sim` package and the configuration, documentation, and test directories named in `requirements.md`.
3. Configure pytest and Ruff; add mypy only if it remains low-friction for the small public API.
4. Declare the YAML parsing dependency and keep direct dependency versions ready for later lock-file pinning.
5. Add a single command for the canonical Phase 0 test suite.

**Complete when:** the empty package installs, imports, and runs its configured test and lint commands.

## 2. Build the canonical parameter registry

**Goal:** Give every Phase 0 parameter and state symbol one authoritative machine-readable definition.

Tasks:

1. Define the YAML record shape for names, symbols, roles, types, domains, endpoints, derivations, coupled constraints, descriptions, and source anchors.
2. Register all required model inputs, runtime inputs, derived transition values, and state/observable symbols.
3. Encode the simulation restriction $0<v\le1$ separately from any broader theoretical Markov-chain domain.
4. Encode the $v=0$ case as analytic-limit metadata rather than an ordinary executable configuration.
5. Record the stationary initial-state convention and the sign-rule tie convention.
6. Add a schema-version field so later phases can migrate registry data deliberately.

**Complete when:** a reviewer can determine every canonical code name, domain, endpoint, and derivation without consulting implementation code.

## 3. Implement typed loading and validation

**Goal:** Turn the parameter contract into one reusable validation path for future simulation APIs.

Tasks:

1. Implement typed immutable parameter and metadata models in `parameters.py`.
2. Validate scalar types, finiteness, open/closed bounds, coupled $\rho$ ordering, and positive integer runtime fields.
3. Derive $\phi_L$, $\phi_H$, and $\lambda$ from $(v,\bar\nu)$.
4. Compare any serialized derived values using a named floating-point tolerance and reject disagreement.
5. Separate executable configurations from limit-only cases in the API and error types.
6. Produce field-specific, actionable validation errors without clipping or silent normalization.

**Complete when:** all valid fixtures load into typed objects, all negative fixtures fail for the intended reason, and later phases can import one canonical parameter API.

## 4. Generate and audit the notation glossary

**Goal:** Make the human-readable notation view a faithful projection of the canonical registries.

Tasks:

1. Add every required model symbol, index/prime convention, layer assignment, and source anchor.
2. Give $s_\alpha^{**}$, $\widehat s_\alpha$, and $s^B$ distinct identifiers and definitions.
3. Document the boundary meanings for $\alpha=0$, $\alpha=1$, $\gamma=1$, $v=1$, and $v\downarrow0$.
4. Generate `docs/notation.md` deterministically, or implement an equivalent field-for-field checker.
5. Add a check mode that fails when the committed glossary differs from canonical registry content.

**Complete when:** the glossary can be reproduced without hand-copying definitions and no benchmark or endpoint is ambiguous.

## 5. Build the formal-claim registry and source parser

**Goal:** Make complete formal-claim coverage mechanically auditable from the start.

Tasks:

1. Add the ten required claim entries and their exact types, labels, titles, assumptions, conditioning restrictions, planned tests, evidence types, and source anchors.
2. Leave final claim status null until later computational evidence exists.
3. Implement a parser for formal environments and labels in `Supporting materials/text.txt`, allowing the label to appear after a line break.
4. Compare parsed `(type, label)` pairs with `configs/claims.yaml` in both directions.
5. Reject duplicates, missing or extra claims, type mismatches, empty planned-test mappings, and invalid final statuses.
6. Add explicit checks that conditional claims such as `prop:late` retain their conditioning restrictions.

**Complete when:** editing, removing, duplicating, or adding a formal claim in the theory source causes a clear failing audit until the registry is reconciled.

## 6. Create fixtures and deterministic tests

**Goal:** Prove that the Phase 0 contract represents every required case and rejects invalid inputs.

Tasks:

1. Create the interior and five boundary fixtures specified in `requirements.md`.
2. Create focused negative fixtures for every scalar, endpoint, coupled, type, finiteness, and derived-value failure mode.
3. Test round-trip or canonical serialization stability.
4. Test all transition derivation identities exactly where possible and otherwise to the named tolerance.
5. Test the ordinary/limit-only distinction for $v=0$.
6. Test source-to-registry parity, glossary freshness, benchmark uniqueness, and nonempty claim metadata.
7. Name formal-claim-related tests with paper labels converted to valid Python identifiers so later coverage can be found automatically.

**Complete when:** each acceptance case in `validation.md` has a deterministic test and failures identify the violated contract.

## 7. Run the Phase 0 exit review

**Goal:** Produce reviewable evidence that the feature is ready to merge and Phase 1 can rely on it.

Tasks:

1. Run the canonical pytest, Ruff, formatting, and optional mypy checks from a clean environment.
2. Run the notation generator/auditor in check mode.
3. Inspect `docs/notation.md` for readable formulas, complete source anchors, and visibly distinct benchmarks.
4. Review each positive fixture's purpose and derived values; verify each negative fixture fails for its stated reason.
5. Confirm all ten claims are registered and none is marked supported prematurely.
6. Record commands, tool versions, test totals, and the reviewed schema version in the merge evidence.
7. Resolve every discrepancy; do not waive or hide source conflicts with clipping, epsilon substitution, or undocumented defaults.

**Complete when:** every merge criterion in `validation.md` passes and the roadmap Phase 0 exit condition is met.

## Delivery order and dependencies

- Group 1 precedes all code and test work.
- Group 2 is the source contract for Groups 3, 4, and 6.
- Group 5 can proceed after Group 1 but must finish before the final fixture and audit suite is accepted.
- Group 6 integrates the outputs of Groups 2–5.
- Group 7 is the only merge gate and must run after all other groups.

Phase 1 must consume the Phase 0 parameter API and fixtures rather than defining transition parameters independently.
