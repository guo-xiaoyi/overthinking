# Phase 0 — Freeze Notation: Requirements

## Feature summary

This feature implements Phase 0 of the simulation roadmap. It establishes a single, machine-readable vocabulary for the model before process, filtering, stopping, or Monte Carlo code is written.

The completed feature must provide:

- a parameter schema with domains, coupled constraints, derived values, and endpoint semantics;
- a symbol-to-code glossary;
- unambiguous definitions of the three stopping benchmarks;
- a machine-readable registry for every formal claim in the theory source;
- reviewed fixtures covering an ordinary interior case and every required boundary case; and
- automated audits that detect drift between the theory source, registries, glossary, and fixtures.

## Roadmap position

This is the next phase because the repository contains the supporting theory documents but no earlier feature specifications or implementation. Phase 0 must be complete before Phase 1 begins.

The roadmap exit condition is binding: one reviewed fixture family must represent an interior case and every required boundary case, and every formal claim must have a registry entry.

## Guiding sources and precedence

The implementation must use these repository sources:

1. `Supporting materials/text.txt` is the source of the paper's notation, definitions, formal environments, labels, and assumptions.
2. `Supporting materials/mission.md` defines the computational scope, required benchmark distinctions, claim inventory, validation expectations, and boundary cases.
3. `Supporting materials/roadmap.md` defines the Phase 0 deliverables and exit condition.
4. `Supporting materials/tech-stack.md` defines the Python package layout, YAML registry direction, type, test, and reproducibility conventions.

Where the theory admits a broader domain than the simulation mission, the simulation convention must be encoded explicitly rather than silently presented as the full theoretical domain. Any other conflict must fail the audit with a diagnostic identifying both sources; it must not be resolved by an undocumented code default.

## Decisions confirmed for this feature

- Scope is the complete Phase 0 feature, including both parameters and the formal-claim registry.
- Canonical registries are YAML, with typed Python loaders and validators.
- Human-readable notation documentation is generated from, or mechanically checked against, the same canonical registry data.
- Validation includes a strict audit of `Supporting materials/text.txt`, not only a hard-coded inventory check.
- The implementation lives under the proposed `simulation/` project directory and uses the `overthinking_sim` package namespace.
- Phase 0 tests are deterministic. Monte Carlo validation belongs to later phases.

## In scope

### R1. Minimal project foundation

Create only the project foundation needed to load, validate, audit, test, and document notation:

```text
simulation/
├── pyproject.toml
├── src/overthinking_sim/
│   ├── __init__.py
│   ├── parameters.py
│   └── notation_audit.py
├── configs/
│   ├── parameters.yaml
│   └── claims.yaml
├── docs/
│   └── notation.md
└── tests/
    ├── fixtures/parameters/
    ├── test_parameter_schema.py
    ├── test_notation_audit.py
    └── test_claim_registry.py
```

Equivalent file splits are allowed when they preserve the same responsibilities and keep reusable logic under `src/`.

### R2. Canonical parameter registry

`configs/parameters.yaml` must describe each parameter using stable code names and include, where applicable:

- LaTeX symbol;
- plain-language meaning;
- role (`input`, `derived`, `runtime`, or `state`);
- scalar type;
- theoretical domain;
- simulation domain;
- unit or scale;
- endpoint treatment;
- derivation;
- coupled constraints; and
- source anchors.

At minimum, the schema and glossary must cover the following model and runtime inputs:

| Code name | Symbol | Simulation rule |
|---|---|---|
| `volatility` | $v$ | Ordinary runs use $0<v\le1$; $v=1$ is the i.i.d. endpoint; $v=0$ is limit/degenerate metadata only unless a separate explicit degenerate process is selected. |
| `stationary_high_probability` | $\bar\nu$ | $0<\bar\nu<1$. |
| `high_to_low_probability` | $\phi_H$ | Derived as $(1-\bar\nu)v$. |
| `low_to_high_probability` | $\phi_L$ | Derived as $\bar\nu v$. |
| `persistence` | $\lambda$ | Derived as $1-v$. |
| `productive_probability_high` | $\rho_H$ | Coupled constraint $0<\rho_L<\rho_H<1$. |
| `productive_probability_low` | $\rho_L$ | Coupled constraint $0<\rho_L<\rho_H<1$. |
| `signal_mean` | $\mu$ | Strictly positive. |
| `signal_std` | $\sigma$ | Strictly positive; represented as a standard deviation, not a variance. |
| `deliberation_cost` | $c$ | Strictly positive. |
| `leakage` | $\alpha$ | Closed interval $[0,1]$. |
| `conservatism` | $\gamma$ | Interval $(0,1]$; $\gamma=1$ is Bayesian and $\gamma=0$ is invalid. |
| `horizon` | — | Positive integer. |
| `replications` | — | Positive integer. |
| `seed` | — | Non-negative integer accepted by the documented `SeedSequence` convention. |

The registry must also document state and observable notation needed to keep later APIs consistent, including $\omega$, $\theta_s$, $z_s$, $x_s$, $h_s$, $N_s$, $D_s^\alpha$, $y_s^\alpha$, $q_s^\alpha$, $p_s$, $p'_s$, $\widehat p_s$, and $\widehat p'_s$.

### R3. Typed parameter model

The Python parameter model must:

- use explicit type hints;
- accept canonical code names rather than LaTeX symbols;
- derive $\phi_L=\bar\nu v$, $\phi_H=(1-\bar\nu)v$, and $\lambda=1-v$ from $(v,\bar\nu)$;
- reject supplied derived values that disagree outside a documented floating-point tolerance;
- reject non-finite numeric inputs;
- enforce all scalar and coupled constraints in one validation path;
- return actionable errors naming the field, received value, and expected domain; and
- keep ordinary executable configurations distinct from limit-only cases.

The initial latent-state convention must be recorded in the registry and fixtures. Until a later phase introduces a nonstationary initialization feature, the canonical interior and executable boundary fixtures initialize the high state with probability $\bar\nu$. A different initial belief may be represented only as an explicitly named override, never as an implicit default.

### R4. Endpoint conventions

The following conventions are normative:

- `leakage = 0` is valid and means null content receives zero accumulator weight. Later formulas with $\alpha$ in a denominator must use their stated $\alpha=0$ definition, not an epsilon substitution.
- `leakage = 1` is valid and means null content is fully retained.
- `conservatism = 1` is valid and selects the rational Bayesian productivity filter.
- `volatility = 1` is valid, implies $\lambda=0$, and is the i.i.d. filtering endpoint.
- `volatility = 0` must be representable as a named low-volatility-limit fixture but must not pass ordinary runtime validation. The fixture must state whether it is analytic-limit metadata or an explicitly defined degenerate process. Phase 0 chooses analytic-limit metadata; no transition simulation at $v=0$ is introduced here.
- Open probability endpoints for $\bar\nu$, $\rho_L$, and $\rho_H$ are invalid.
- No validator may clip a value into its domain.

### R5. Symbol-to-code glossary

`docs/notation.md` must map every registered symbol to its canonical code name and definition. It must additionally record:

- index and prime conventions;
- primitive versus derived quantities;
- state, path, aggregate, and stopping-time quantities;
- the action sign rule and the tie rule $y_s^\alpha=0\Rightarrow\mathsf B$;
- the uniform prior over $\omega\in\{\mathsf A,\mathsf B\}$;
- the separation between the sampling/answer layer and filtering/stopping layer; and
- source anchors back to `text.txt` or `mission.md`.

The glossary must be generated from canonical YAML or checked field-for-field against it so parallel hand-maintained definitions cannot drift silently.

### R6. Benchmark distinctions

The registry and glossary must reserve distinct code identifiers for:

| Mathematical object | Required code identifier | Meaning |
|---|---|---|
| $s_\alpha^{**}$ | `rational_stop_at_leakage` | Rational productivity filtering with $\gamma=1$ at a fixed $\alpha$. |
| $\widehat s_\alpha$ | `conservative_stop_at_leakage` | Conservative filtering with $\gamma<1$ at that same $\alpha$. |
| $s^B$ | `fully_bayesian_stop` | Fully Bayesian benchmark with $(\gamma,\alpha)=(1,0)$. |

The feature must encode the rule that excess reasoning means $\widehat s_\alpha-s_\alpha^{**}$ unless a claim explicitly names $s^B$. Aliasing or collapsing these objects is prohibited.

### R7. Formal-claim registry

`configs/claims.yaml` must contain exactly one entry for each formal result in the current theory source:

| Type | Label | Title |
|---|---|---|
| Lemma | `lem:dominance` | Productivity dominance on the continuation region |
| Lemma | `lem:threshold` | Monotone stopping |
| Proposition | `prop:late` | Late stopping |
| Proposition | `prop:leaknaive` | Leakage and the perceived value of thinking |
| Lemma | `lem:leakage-rule` | Rule of accuracy |
| Lemma | `lem:rplus` | Excess-window productivity |
| Proposition | `prop:iid` | The i.i.d. endpoint |
| Theorem | `thm:reversal` | Volatility-driven accuracy reversal |
| Corollary | `cor:alpha0` | Perfect filtering |
| Corollary | `cor:alphacrit` | Critical leakage at low volatility |

Every entry must include:

- formal type, exact source label, and title;
- assumptions and conditioning restrictions;
- analytic target or claim summary;
- applicable parameter and boundary cases;
- planned test module and stable test identifiers;
- expected evidence artifact types;
- source anchors; and
- a nullable final validation status.

When populated later, final status must be one of: `supported on the tested domain`, `partially supported`, `not supported`, or `not computationally testable as stated`. Phase 0 must not predeclare any claim supported. A skipped claim test may never map to a supported status.

### R8. Strict source audit

The audit must parse `Supporting materials/text.txt` and discover labels associated with `lemma`, `proposition`, `theorem`, and `corollary` environments, including labels placed on a following line. It must fail on:

- a source claim missing from the registry;
- a registry claim absent from the source;
- a type/label mismatch;
- duplicate source or registry labels;
- an entry with no assumptions, planned test identifier, or source anchor;
- omission or conflation of the three stopping benchmarks;
- an invalid or undocumented endpoint convention; or
- drift between canonical registry content and `docs/notation.md`.

Diagnostics must list the specific missing, unexpected, duplicated, or inconsistent items.

### R9. Parameter fixture family

Create named, reviewed YAML fixtures for:

1. a valid interior case;
2. `alpha_zero`;
3. `alpha_one`;
4. `gamma_one`;
5. `volatility_one_iid`; and
6. `volatility_zero_limit`.

Executable boundary fixtures may be separate files or composable overlays on the interior case. The $v=0$ fixture must be loadable as limit metadata and rejected as an ordinary executable configuration. Each fixture must state its purpose and expected validation class.

Negative fixtures must cover each open endpoint, reversed or equal $\rho$ ordering, nonpositive $\mu$, $\sigma$, or $c$, invalid integer runtime fields, non-finite numbers, inconsistent derived values, and an ordinary run requesting $v=0$.

### R10. Determinism and serialization

- Registry and fixture loading must be independent of mapping order.
- Canonical serialization must be stable so generated-file checks do not produce spurious diffs.
- Floating-point tolerances must be named and documented.
- No global random state is needed or permitted in Phase 0 tests.

## Out of scope

- Markov transition sampling and frequency tests (Phase 1).
- Observable generation (Phase 2).
- Accumulator, filter, continuation-value, stopping, or dynamic-programming implementations (Phases 3–6).
- Monte Carlo runs, comparative statics, plots, notebooks, and final reporting.
- Participant-facing experiment logic and T1's misleading-signal treatment.
- Changing a theoretical definition to make a later claim pass.

## Phase 0 completion rule

Phase 0 is complete only when the checks in `validation.md` pass, the generated or checked glossary is current, every expected source claim is registered, the fixture family covers the interior and required boundaries, and no unresolved notation conflict is hidden by a default or numerical correction.
