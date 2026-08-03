# Simulation Roadmap

Each phase is intentionally small. A phase is complete only when its code, tests, and brief validation note agree.

## Phase 0 — Freeze notation

- Create the parameter schema and symbol-to-code glossary.
- Record admissible domains and endpoint conventions.
- Distinguish $s_\alpha^{**}$, $\widehat s_\alpha$, and $s^B$.
- Create a claim registry containing all four lemmas, three propositions, one theorem, and two corollaries in the current text.

**Exit:** one reviewed parameter fixture can represent an interior case and every required boundary case, and every formal claim has a registry entry.

## Phase 1 — Build the latent process

- Implement the two-state Markov transition.
- Parameterize it by $(v,\bar\nu)$ and derive $(\phi_H,\phi_L)$.
- Test stationary probabilities, persistence, and transition frequencies.

**Exit:** deterministic transition checks and seeded frequency tests pass.

## Phase 2 — Generate observables

- Generate $z_s$ conditional on $\theta_s$.
- Generate productive and null Gaussian content $x_s$.
- Preserve common exogenous paths for agent comparisons.

**Exit:** sample moments and conditional frequencies match their analytic targets within stated Monte Carlo error.

## Phase 3 — Implement the answer layer

- Implement $y_s^\alpha$, $q_s^\alpha$, $N_s$, $D_s^\alpha$, and the sign choice.
- Check $\alpha=0$ and $\alpha=1$ pathwise.
- Validate the leakage law and conditional accuracy formula.

**Exit:** algebraic identities pass exactly or to tolerance, and simulated conditional accuracy matches the Gaussian formula.

## Phase 4 — Implement the productivity filters

- Implement prediction under the Markov transition.
- Implement Bayesian likelihood-ratio updating.
- Implement conservative updating with $\Lambda_z^\gamma$.

**Exit:** odds and probability implementations agree, and direct Bayes checks pass for both $z=0$ and $z=1$.

## Phase 5 — Implement one-step continuation value

- Implement $U$, $G_1$, $G_0$, $m(H)$, $m(L)$, and $M$.
- Solve for the productivity threshold where it exists.
- Test dominance and monotonicity on an interior grid.

**Exit:** numerical results satisfy the stated identities and flag—not hide—states outside the proposition's regularity conditions.

## Phase 6 — Check optimal stopping

- Implement the one-step look-ahead stopping rule.
- Implement a finite-horizon dynamic-programming reference.
- Test absorption of the stopping set and horizon convergence.

**Exit:** the parameter region used for the main simulations has a documented justification for using the threshold rule.

## Phase 7 — Compare benchmark and conservative stopping

- Run $\gamma=1$ and $\gamma<1$ agents on identical paths at fixed $\alpha$.
- Verify late stopping on paths satisfying the belief-ordering premise.
- Measure excess-window length and identify premise failures separately.

**Exit:** the late-stopping result is reproduced with its conditioning restriction visible in the output.

## Phase 8 — Validate leakage effects

- Sweep $\alpha$ at fixed states to test continuation-value monotonicity.
- Simulate all-null histories.
- Construct reinforcing and opposing null-content paths to show the lack of a general stopping-time order.

**Exit:** all three parts of the leakage proposition have a deterministic or seeded numerical exhibit.

## Phase 9 — Validate accuracy thresholds

- Compute pre-stop and excess-window productivity rates.
- Test the exact finite-window threshold.
- Compare it with the short-window approximation.

**Exit:** predicted and realized signs of the signal-to-noise change agree across a documented parameter grid.

## Phase 10 — Sweep volatility

- Hold $\bar\nu$ fixed and sweep $v$ over interior values.
- Estimate stopping, excess-window productivity, and accuracy gaps.
- Evaluate low-volatility limits and the $v=1$ i.i.d. endpoint separately.

**Exit:** results reproduce the excess-window productivity pattern and the i.i.d. filtering benchmark.

## Phase 11 — Test the reversal and leakage boundary

- Locate candidate $v^\star(\alpha)$ values with uncertainty bands.
- Sweep $\alpha$ to evaluate the critical-leakage formula.
- Verify the perfect-filtering corollary at $\alpha=0$.

**Exit:** the reversal and boundary are either supported under explicit conditions or reported as unresolved with the failing conditions identified.

## Phase 12 — Build the interactive explorer

- Add validated sliders for $v$, $\bar\nu$, $\alpha$, $\gamma$, $\rho_L$, $\rho_H$, $\mu$, $\sigma$, $c$, horizon, replications, and seed.
- Link path, belief, accumulator, stopping, productivity, and accuracy views.
- Use cached previews for responsiveness and an explicit control for expensive fresh runs.

**Exit:** every control affects the tested package model, invalid combinations are blocked, and canonical views have static snapshots.

## Phase 13 — Robustness

- Increase replications and vary seeds.
- Refine the parameter grid around thresholds.
- Check sensitivity to horizon and numerical tolerances.

**Exit:** substantive conclusions are stable, and remaining numerical uncertainty is quantified.

## Phase 14 — Audit every formal claim

- Match source labels, claim-registry entries, tests, and saved evidence.
- Run the complete canonical test suite and record pass, fail, and skip counts.
- Assign a qualified status to every lemma, proposition, theorem, and corollary.

**Exit:** no formal claim is missing, no skipped claim is marked supported, and all failures or counterexamples are documented.

## Phase 15 — Final outputs and report

- Produce final tables and figures from saved summaries.
- Generate `simulation-report.md`, including model features, actual parameter ranges, and a result subsection for every formal claim.
- Link the report to the interactive notebook, static snapshots, data, test summary, and claim registry.
- Record exact reproduction commands and environment versions.

**Exit:** a clean environment can reproduce every reported simulation artifact and the complete final report without manual notebook edits.
