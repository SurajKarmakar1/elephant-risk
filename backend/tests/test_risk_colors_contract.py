"""Contract test: frontend threshold mirror must match ml/src/config.py.

Agent.md §4/§7 — ``frontend_hec/lib/riskColors.ts`` is generated from the
config thresholds by ``ml/src/gen_risk_colors.py``; this test fails if the two
have drifted (someone edited the .ts by hand, or changed config.py without
regenerating).

The ml package is NOT imported here (boundary rule: backend never imports ml) —
the check shells out to the generator's ``--check`` mode instead.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
GENERATOR = REPO_ROOT / "ml" / "src" / "gen_risk_colors.py"


def test_risk_colors_matches_config_thresholds() -> None:
    """riskColors.ts must be byte-identical to the config-generated output."""
    result = subprocess.run(
        [sys.executable, str(GENERATOR), "--check"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, (
        f"riskColors.ts has drifted from ml/src/config.py\n"
        f"stdout: {result.stdout}\n"
        f"stderr: {result.stderr}\n"
        "Fix: python ml/src/gen_risk_colors.py"
    )


def test_risk_colors_file_exists() -> None:
    """The mirror file must exist (Phase 0 scaffold)."""
    assert (REPO_ROOT / "frontend_hec" / "lib" / "riskColors.ts").is_file()
