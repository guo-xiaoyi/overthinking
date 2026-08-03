"""Run every canonical Phase 0 gate with one command."""

from __future__ import annotations

import subprocess
import sys


def main() -> int:
    commands = (
        (sys.executable, "-m", "pytest"),
        (sys.executable, "-m", "ruff", "check", "."),
        (sys.executable, "-m", "ruff", "format", "--check", "."),
        (sys.executable, "-m", "overthinking_sim.notation_audit", "--check"),
    )
    for command in commands:
        print(f"+ {' '.join(command)}", flush=True)
        completed = subprocess.run(command, check=False)
        if completed.returncode:
            return completed.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
