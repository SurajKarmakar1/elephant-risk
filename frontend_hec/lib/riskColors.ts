// GENERATED FILE — do not edit by hand.
// Source of truth: ml/src/config.py (risk thresholds, risk levels)
// Regenerate: python ml/src/gen_risk_colors.py
// Drift check: python ml/src/gen_risk_colors.py --check
//
// Scores are RELATIVE risk ranking values — never calibrated attack
// probabilities (Agent.md §1 framing rule).

/** Risk levels, ordered low → critical (mirrors config.RISK_LEVELS). */
export const RISK_LEVELS = ["low", "moderate", "high", "critical"] as const;

export type RiskLevel = (typeof RISK_LEVELS)[number];

/**
 * Score thresholds — mirrors ml/src/config.py:
 * low < 0.25 <= moderate < 0.5 <= high < 0.75 <= critical
 */
export const RISK_THRESHOLDS = {
  moderate: 0.25,
  high: 0.5,
  critical: 0.75,
} as const;

/** Hex colours per level — used by charts, badges and the map fill layer. */
export const RISK_COLORS: Record<RiskLevel, string> = {
  low: "#22c55e",
  moderate: "#eab308",
  high: "#f97316",
  critical: "#dc2626",
};

/** Score → level; identical logic to config.risk_level(). */
export function scoreToLevel(score: number): RiskLevel {
  if (score >= RISK_THRESHOLDS.critical) return "critical";
  if (score >= RISK_THRESHOLDS.high) return "high";
  if (score >= RISK_THRESHOLDS.moderate) return "moderate";
  return "low";
}

/**
 * MapLibre paint expression for `'fill-color'`: matches
 * `feature.properties.risk_level` (from GET /risk-map) to the palette.
 */
export const RISK_FILL_MATCH = [
  "match",
  ["get", "risk_level"],
  "low", "#22c55e", "moderate", "#eab308", "high", "#f97316", "critical", "#dc2626",
  "#94a3b8",
] as const;
