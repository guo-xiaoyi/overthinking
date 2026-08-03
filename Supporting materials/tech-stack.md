# Technical Stack

## Language and architecture

- **Python 3.12 or later** for the simulation code.
- A small installable package under `src/` for model primitives, filtering, stopping, simulation, summaries, and plotting.
- Jupyter notebooks only for orchestration, diagnostics, and paper-ready presentation; no indispensable model logic should live only in a notebook.
- `pyproject.toml` as the single project and dependency configuration file.

## Numerical and data libraries

- **NumPy** for vectorized path generation, seeded random-number streams, and array operations.
- **SciPy** for Gaussian CDFs, numerical integration/root finding, and other checked numerical routines.
- **pandas** for tidy path-level, step-level, and aggregate result tables.
- **Matplotlib** for stable publication output and **Seaborn** for concise diagnostic graphics.
- **Plotly** for linked, interactive comparative-static figures.
- **ipywidgets** for sliders, constrained controls, run buttons, and live notebook output.

Use floating-point tolerances explicitly. Clip probabilities only at documented numerical boundaries, never as an unreported correction to the model.

## Testing and quality tools

- **pytest** for unit, property-style, regression, and seeded stochastic tests.
- **Ruff** for linting and formatting.
- Type hints throughout the reusable package; use **mypy** if static checking remains low-friction once the core API stabilizes.

Tests should cover transition probabilities, signal distributions, belief updates, accumulator identities, stopping rules, endpoint behavior, analytic thresholds, and reproducibility under fixed seeds. Test modules and test names must include the paper label they validate (for example, `test_lem_dominance.py`) so coverage can be audited automatically.

## Notebook and reporting tools

- **JupyterLab** and an IPython kernel for interactive analysis.
- Notebooks should import the package, load saved result tables, and generate figures without reimplementing equations.
- A dedicated `interactive_comparative_statics.ipynb` notebook should use `ipywidgets` controls and Plotly figures backed by the same tested package API as batch runs.
- Widget callbacks must validate coupled constraints such as $\rho_L<\rho_H$, debounce inexpensive changes, and require a button press for costly Monte Carlo reruns.
- The interface must display the active parameters, seed, replication count, and uncertainty beside simulated results; it must clearly distinguish cached results from newly computed results.
- Save figures in both vector (`.pdf` or `.svg`) and review-friendly raster (`.png`) formats.
- Export a static snapshot of each canonical interactive view so the final report remains readable without a live notebook kernel.
- Save tabular outputs as `.csv`; use Parquet additionally if step-level outputs become large.

## Claim reporting

- Maintain a machine-readable claim registry containing every lemma, proposition, theorem, and corollary label from the source text.
- Each entry should record assumptions, associated test identifiers, parameter cases, analytic target, numerical estimates, tolerances or uncertainty, artifact paths, and final status.
- Add a test that compares the registry with labels parsed from `text.txt`; the test must fail if a formal claim is missing from the registry or has no associated test.
- Generate the claim-validation section of `simulation-report.md` from this registry and the saved canonical results to avoid hand-copied values.
- Record `pytest` totals and pass/fail/skip counts in the report. A skipped formal-claim test requires a written reason and cannot receive a supported status.

## Reproducibility conventions

- Use `numpy.random.Generator` with `SeedSequence`; never rely on global random state.
- Store the master seed, spawned stream identifiers, parameter grid, code version, run timestamp, and replication count with every result set.
- Generate common random paths when comparing agents or parameter values whenever the comparison permits it.
- Separate raw simulated paths, derived summaries, and final figures.
- Make one command run the tests and one command reproduce the canonical simulation outputs.
- Pin direct dependency versions in a lock file once implementation begins.

## Proposed project layout

```text
simulation/
├── pyproject.toml
├── README.md
├── src/
│   └── overthinking_sim/
│       ├── parameters.py
│       ├── process.py
│       ├── accumulator.py
│       ├── filtering.py
│       ├── stopping.py
│       ├── simulation.py
│       ├── metrics.py
│       ├── plotting.py
│       ├── interactive.py
│       └── reporting.py
├── tests/
├── notebooks/
│   └── interactive_comparative_statics.ipynb
├── configs/
│   └── claims.yaml
├── results/
│   ├── raw/
│   ├── summaries/
│   └── figures/
├── reports/
│   └── simulation-report.md
└── scripts/
```

The exact directory may be adjusted when implementation starts, but the separation between reusable code, tests, notebooks, configurations, and generated artifacts is required.

## Computational strategy

- Begin with scalar reference implementations that mirror the equations.
- Add vectorized Monte Carlo paths only after reference tests pass.
- Use finite horizons with terminal conditions for dynamic-programming checks; document convergence as the horizon grows.
- Calculate analytic quantities directly where possible and use simulation as a validation, not a substitute.
- Report Monte Carlo standard errors or confidence intervals and effective sample counts for conditional/path-selected results.
- Use precomputed grids and memoization for responsive widgets, while keeping a visible explicit control for fresh simulation runs.

## Deliberate exclusions

- No web application, database, participant interface, or experiment server.
- No distributed-computing framework at the outset. Add parallel execution only if profiling shows it is necessary.
- No opaque automatic-differentiation or probabilistic-programming layer unless a later estimation task requires it.
