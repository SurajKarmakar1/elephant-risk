import type { RiskLevel } from "./riskColors";

/** UI badge palette, ordered by risk level. */
export const RISK_BADGE_CLASSES: Record<RiskLevel, string> = {
  low: "bg-green-100 text-green-800",
  moderate: "bg-yellow-100 text-yellow-800",
  high: "bg-orange-100 text-orange-800",
  critical: "bg-red-100 text-red-800",
};
