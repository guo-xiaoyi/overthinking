# Simulation Mission

## Purpose

Build a reproducible computational simulation of the paper's theoretical model of overthinking. The simulation will validate the model's mathematical mechanisms and principal comparative-static claims; it will not implement the laboratory experiment.

## Core question

How do task volatility, null-content leakage, and conservative productivity inference jointly determine stopping time and final decision accuracy?

The project must make the paper's two channels separately visible:

1. **Sampling/answer channel:** productive content enters the accumulator fully, while null content enters with weight $\alpha$.
2. **Filtering/stopping channel:** the agent infers the latent productivity state from $z_s$ and attenuates likelihood-ratio updates with $\gamma$.

## Model to simulate

For each simulated path:

- Draw the correct answer $\omega\in\{\mathsf A,\mathsf B\}$ from its uniform prior.
- Generate the latent state $\theta_s\in\{H,L\}$ from the two-state Markov process with transition parameters $(\phi_H,\phi_L)$.
- Generate productivity $z_s$ using $\rho_H$ or $\rho_L$ according to $\theta_s$.
- Generate content $x_s$ from the productive or null Gaussian distribution.
- Update the leaky accumulator
  $$y_s^\alpha=y_{s-1}^\alpha+[z_s+\alpha(1-z_s)]x_s$$
  and choose $\mathsf A$ exactly when the accumulator is positive.
- Update the Bayesian productivity belief and the conservative belief obtained from $\Lambda_z^\gamma$.
- Apply the stated continuation-value/threshold rule and record both benchmark and biased stopping times on the same exogenous path.

Volatility is varied as $v=\phi_H+\phi_L$ while the stationary high-state probability $\bar\nu=\phi_L/v$ is held fixed, so $\phi_L=\bar\nu v$, $\phi_H=(1-\bar\nu)v$, and $\lambda=1-v$.

## Validation targets

The completed simulation must address all of the following:

1. Recover the conditional Gaussian law and signal-to-noise accuracy formula for $y_s^\alpha$.
2. Verify the Bayesian and conservative filtering recursions against direct probability calculations.
3. Confirm productive-draw dominance and monotonicity of continuation value in predicted productivity wherever the paper's regularity conditions apply.
4. Compare the one-step look-ahead rule with a finite-horizon dynamic-programming benchmark and identify parameter regions in which the assumed absorbing stopping set is supported.
5. Demonstrate late stopping under conservatism on paths satisfying the proposition's belief-ordering condition; do not present it as an unconditional pathwise result.
6. Reproduce the leakage comparative statics for perceived continuation value, including all-null histories and counterexamples showing no general stopping-time ordering on arbitrary histories.
7. Verify the exact and short-window productivity thresholds for whether excess reasoning raises or lowers accuracy.
8. Show how excess-window productivity changes with volatility and test for the predicted accuracy reversal.
9. Verify boundary cases: $\alpha=0$, $\alpha=1$, $\gamma=1$, and the i.i.d. endpoint $v=1$.
10. Evaluate the low-volatility critical-leakage condition, treating $v=0$ as a limiting or explicitly defined degenerate case rather than silently applying formulas that require positive transition probabilities.

## Complete formal-claim coverage

Every formal result in the current theory text must have a named test group and a row in the final validation report. The required inventory is:

| Type | Label | Result | Minimum computational evidence |
|---|---|---|---|
| Lemma | `lem:dominance` | Productivity dominance on the continuation region | Deterministic inequalities over valid states plus boundary and counterexample searches |
| Lemma | `lem:threshold` | Monotone stopping | Monotonicity grid, threshold-root checks, and explicit tests of the absorbing-set premise |
| Proposition | `prop:late` | Late stopping | Coupled-path tests conditional on the stated belief-ordering premise |
| Proposition | `prop:leaknaive` | Leakage and perceived value of thinking | Tests for all three parts, including all-null paths and opposing path examples |
| Lemma | `lem:leakage-rule` | Rule of accuracy | Algebraic/property tests for the exact threshold and convergence to the short-window approximation |
| Lemma | `lem:rplus` | Excess-window productivity | Analytic-versus-simulated high-state shares, monotonicity in $v$, and endpoint limits |
| Proposition | `prop:iid` | The i.i.d. endpoint | Pathwise invariance to $\gamma$ at $v=1$, equal stopping times, and zero accuracy gap |
| Theorem | `thm:reversal` | Volatility-driven accuracy reversal | Conditional parameter search, sign tests at low/high volatility, and an estimated crossing $v^\star(\alpha)$ |
| Corollary | `cor:alpha0` | Perfect filtering | Pathwise and aggregate checks that excess reasoning cannot reduce accuracy at $\alpha=0$ under the stated premise |
| Corollary | `cor:alphacrit` | Critical leakage at low volatility | Direct equivalence checks and numerical boundary tests around the critical $\alpha$ |

Definitions, recursions, distributional identities, and assumptions used by these results must also have lower-level unit tests. A simulation can corroborate or challenge a formal result over tested domains, but it does not replace a proof; the final report must use that distinction explicitly.

## Required comparisons

The analysis must keep these benchmarks distinct:

- $s_\alpha^{**}$: rational productivity filtering ($\gamma=1$) with a fixed leakage level $\alpha$.
- $\widehat s_\alpha$: conservative filtering ($\gamma<1$) at that same $\alpha$.
- $s^B$: fully Bayesian benchmark with $(\gamma,\alpha)=(1,0)$, used later in the experimental predictions.

Claims about excess reasoning use $\widehat s_\alpha-s_\alpha^{**}$ unless a result explicitly names $s^B$.

## Outputs

- Tested, reusable simulation functions rather than notebook-only logic.
- Seeded Monte Carlo result tables with uncertainty measures and simulation counts.
- Diagnostic plots for filtering, stopping, productivity, accuracy, and boundary cases.
- Paper-ready figures for the main comparative statics and volatility-driven accuracy reversal.
- An interactive comparative-statics notebook with sliders and linked figures.
- A machine-readable parameter manifest and result data sufficient to reproduce every reported figure.
- A complete claim-validation matrix mapping every lemma, proposition, theorem, and corollary to its assumptions, tests, numerical evidence, and status.
- A final simulation report describing the model, implementation, explored parameter ranges, main results, robustness, limitations, and output locations.

## Interactive comparative statics

The interactive notebook must let the user vary at least:

- volatility $v$ and stationary high-state probability $\bar\nu$;
- leakage $\alpha$ and conservatism $\gamma$;
- productivity probabilities $\rho_L$ and $\rho_H$, while enforcing $0<\rho_L<\rho_H<1$;
- signal-to-noise parameters $\mu$ and $\sigma$;
- deliberation cost $c$, horizon, replication count, and random seed.

Linked views should show a representative latent/signal path, Bayesian and conservative productivity beliefs, accumulator paths, continuation values and thresholds, stopping-time differences, excess-window productivity, accuracy gaps, and volatility/leakage response surfaces. Invalid parameter combinations must be prevented or visibly rejected. Fast deterministic calculations and cached/low-replication previews should update interactively; expensive Monte Carlo runs should use an explicit run control and display uncertainty and sample size.

## Final simulation report

The final deliverable `simulation-report.md` must be generated only after the canonical tests and simulation runs complete. It must contain:

1. An executive summary of the major computational findings.
2. The simulated model, benchmark definitions, numerical method, horizon, stopping implementation, and reproducibility information.
3. A parameter table containing theoretical domains, baseline values, actual sweep ranges, grid resolution, excluded regions, and the reason for each restriction.
4. A feature inventory covering the process generator, answer layer, filters, stopping rules, comparative statics, interactive interface, and exported data/figures.
5. One subsection for every formal claim in the coverage table, stating its assumptions, test method, tested domain, result, uncertainty, and status.
6. Results for boundary cases and robustness across seeds, replication counts, horizons, grid refinement, and numerical tolerances.
7. Major figures and tables, with links to the underlying machine-readable outputs.
8. Deviations, failed tests, counterexamples, unresolved ambiguities, and implications for revisions to the theory.

Permitted claim statuses are **supported on the tested domain**, **partially supported**, **not supported**, and **not computationally testable as stated**. The report must never convert a conditional result into an unconditional conclusion.

## Quality standard

A theoretical claim counts as computationally supported only when:

- its parameter restrictions and conditioning events are enforced;
- an analytic or deterministic check passes where one is available;
- Monte Carlo uncertainty is reported for stochastic comparisons;
- the result is robust to multiple seeds, larger simulation counts, and a documented local parameter grid; and
- failures or counterexamples are retained and explained rather than discarded.

## Out of scope

- Programming the participant-facing experiment.
- Recruitment, randomization, payments, or binarized scoring-rule administration.
- Estimation from human-subject data or power calculations.
- T1's misleading-signal treatment, except as a possible later extension.
- Altering the paper's model to force a desired result. Any ambiguity or failed numerical claim should instead be documented for theoretical review.
