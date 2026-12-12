"""Generate ``frontend_hec/lib/riskColors.ts`` from ``ml/src/config.py``.

Agent.md §4/§7 requires the frontend threshold mirror to be generated from the
config (or guarded by a contract test) so the two can never drift. This script
does BOTH:

* default mode  — (re)writes the TypeScript file from the config thresholds;
* ``--check``   — exits 1 if the file on disk differs from what the config
  would produce (used by ``backend/tests/test_risk_colors_contract.py`` and
  safe to run in CI / pre-commit).

Usage (from the repo root)::

    python ml/src/gen_risk_colors.py           # regenerate
    python ml/src/gen_risk_colors.py --check   # drift check only

The risk COLOUR palette lives here (a frontend presentation choice); the
THRESHOLDS always come from config.py (the source of truth).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import config  # same directory: ml/src/ is sys.path[0] when run as a script

OUTPUT_PATH = config.REPO_ROOT / "frontend_hec" / "lib" / "riskColors.ts"

# Frontend presentation palette (colourblind-safe, low→critical).
# Tune here, not in the .ts file — regeneration overwrites riskColors.ts.
RISK_COLORS: dict[str, str] = {
    "low": "#22c55e",      # green
    "moderate": "#eab308",  # yellow
    "high": "#f97316",      # orange
    "critical": "#dc2626",  # red
}
DEFAULT_COLOR = "#94a3b8"  # fallback for unknown levels (MapLibre match needs one)


def _ts_source() -> str:
    """Render the full TypeScript source deterministically (no timestamps)."""
    levels = ", ".join(f'"{lvl}"' for lvl in config.RISK_LEVELS)
    color_entries = "\n".join(
        f'  {lvl}: "{RISK_COLORS[lvl]}",' for lvl in config.RISK_LEVELS
    )
    # MapLibre fill-color expression: match on feature.properties.risk_level
    match_parts = ", ".join(
        f'"{lvl}", "{RISK_COLORS[lvl]}"' for lvl in config.RISK_LEVELS
    )
    return f"""// GENERATED FILE — do not edit by hand.
// Source of truth: ml/src/config.py (risk thresholds, risk levels)
// Regenerate: python ml/src/gen_risk_colors.py
// Drift check: python ml/src/gen_risk_colors.py --check
//
// Scores are RELATIVE risk ranking values — never calibrated attack
// probabilities (Agent.md §1 framing rule).

/** Risk levels, ordered low → critical (mirrors config.RISK_LEVELS). */
export const RISK_LEVELS = [{levels}] as const;

export type RiskLevel = (typeof RISK_LEVELS)[number];

/**
 * Score thresholds — mirrors ml/src/config.py:
 * low < {config.RISK_THRESHOLD_MODERATE} <= moderate < {config.RISK_THRESHOLD_HIGH} <= high < {config.RISK_THRESHOLD_CRITICAL} <= critical
 */
export const RISK_THRESHOLDS = {{
  moderate: {config.RISK_THRESHOLD_MODERATE},
  high: {config.RISK_THRESHOLD_HIGH},
  critical: {config.RISK_THRESHOLD_CRITICAL},
}} as const;

/** Hex colours per level — used by charts, badges and the map fill layer. */
export const RISK_COLORS: Record<RiskLevel, string> = {{
{color_entries}
}};

/** Score → level; identical logic to config.risk_level(). */
export function scoreToLevel(score: number): RiskLevel {{
  if (score >= RISK_THRESHOLDS.critical) return "critical";
  if (score >= RISK_THRESHOLDS.high) return "high";
  if (score >= RISK_THRESHOLDS.moderate) return "moderate";
  return "low";
}}

/**
 * MapLibre paint expression for `'fill-color'`: matches
 * `feature.properties.risk_level` (from GET /risk-map) to the palette.
 */
export const RISK_FILL_MATCH = [
  "match",
  ["get", "risk_level"],
  {match_parts},
  "{DEFAULT_COLOR}",
] as const;
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify riskColors.ts matches config.py; exit 1 on drift",
    )
    args = parser.parse_args(argv)

    expected = _ts_source()

    if args.check:
        if not OUTPUT_PATH.exists():
            print(f"DRIFT: {OUTPUT_PATH} does not exist", file=sys.stderr)
            return 1
        actual = OUTPUT_PATH.read_text(encoding="utf-8")
        if actual != expected:
            print(
                f"DRIFT: {OUTPUT_PATH} is out of date with ml/src/config.py.\n"
                "Run: python ml/src/gen_risk_colors.py",
                file=sys.stderr,
            )
            return 1
        print(f"OK: {OUTPUT_PATH} matches config.py thresholds")
        return 0

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(expected, encoding="utf-8", newline="\n")
    print(f"Wrote {OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
