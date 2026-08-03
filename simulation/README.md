# Overthinking simulation: Phase 0

This package freezes the notation and parameter contract used by later simulation phases. It
contains no process sampling or Monte Carlo implementation.

Python 3.12 or later is required. From this directory, install the development environment and
run the complete Phase 0 gate with:

```powershell
python -m pip install -e ".[dev]"
overthinking-phase0
```

For the exact reviewed direct dependency versions, use `requirements.lock` before the editable
install. The compatible ranges in `pyproject.toml` remain the package metadata for future updates.

The individual canonical checks are:

```powershell
python -m pytest
ruff check .
ruff format --check .
python -m overthinking_sim.notation_audit --check
```

Regenerate the notation glossary after an intentional registry change with:

```powershell
python -m overthinking_sim.notation_audit --write
```

Ordinary configurations load through `load_executable_configuration`. The named
`volatility_zero_limit` fixture is intentionally accepted only by `load_limit_case`; it does not
define a Phase 1 transition process.
