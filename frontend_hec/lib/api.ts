export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000").replace(/\/$/, "");

export type RiskLevel = "low" | "moderate" | "high" | "critical";
export type MapModel = "lgbm" | "logistic_regression" | "random_forest";
export type RiskProperties = { cell_id: string; year: number; risk_score: number; risk_level: RiskLevel; boundary?: string; top_factors: string[] };
export type FeatureCollection<G extends GeoJSON.Geometry | null = GeoJSON.Geometry, P = Record<string, unknown>> = GeoJSON.FeatureCollection<G, P>;
export type RiskCollection = FeatureCollection<GeoJSON.Polygon, RiskProperties>;
export type ConflictCollection = FeatureCollection<GeoJSON.Point, { year: number }>;
export type Hotspot = { cell_id: string; risk_score: number; risk_level: RiskLevel; top_factors: string[] };
export type ShapEntry = { feature: string; value: number; contribution: number };
export type RankingMetrics = { pr_auc: number; roc_auc: number; recall_at_top10pct: number; top10_effective_share: number };
export type BenchmarkYear = { split: string; n_pos: number; n_bg: number; lgbm: RankingMetrics; logistic_regression?: RankingMetrics; random_forest?: RankingMetrics; naive: RankingMetrics };
export type BenchmarkEvaluation = {
  held_out_by_year: Record<string, BenchmarkYear>;
  bootstrap_95ci: Record<string, {
    models: Record<string, Record<string, [number, number]>>;
    diff_vs_naive?: Record<string, Record<string, [number, number]>>;
  }>;
  baseline_definition: string;
  test_policy: string;
};
export type Insights = {
  comparison: BenchmarkEvaluation | null;
  feature_summary: { method: string; n_cell_years: number; values: Record<string, number> };
  caveat: string;
};

export async function api<T>(path: string, signal?: AbortSignal): Promise<T> {
  const response = await fetch(`${API_URL}${path}`, { signal, cache: "no-store" });
  if (!response.ok) {
    let detail = `API request failed (${response.status})`;
    try {
      const body = await response.json();
      detail = body.detail ?? detail;
    } catch { /* use status message */ }
    throw new Error(detail);
  }
  return response.json() as Promise<T>;
}

export function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : "Could not load data from the API.";
}
