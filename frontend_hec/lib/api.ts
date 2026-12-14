export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000").replace(/\/$/, "");

export type RiskLevel = "low" | "moderate" | "high" | "critical";
export type RiskProperties = { cell_id: string; year: number; risk_score: number; risk_level: RiskLevel; boundary?: string; top_factors: string[] };
export type FeatureCollection<G extends GeoJSON.Geometry | null = GeoJSON.Geometry, P = Record<string, unknown>> = GeoJSON.FeatureCollection<G, P>;
export type RiskCollection = FeatureCollection<GeoJSON.Polygon, RiskProperties>;
export type ConflictCollection = FeatureCollection<GeoJSON.Point, { year: number }>;
export type Hotspot = { cell_id: string; risk_score: number; risk_level: RiskLevel; top_factors: string[] };
export type ShapEntry = { feature: string; value: number; contribution: number };
export type Insights = {
  comparison: null | Record<string, unknown>;
  shap_summary: { scope: string; n_cell_years: number; mean_abs_shap: Record<string, number> };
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
