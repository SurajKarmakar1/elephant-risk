"use client";

import { useEffect, useState } from "react";
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api, errorMessage, type Insights } from "../../lib/api";
import { Disclaimer, ErrorBlock, LoadingBlock, PageHeading } from "../components/AppShell";

export default function InsightsPage() {
  const [data, setData] = useState<Insights | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    const controller = new AbortController();
    api<Insights>("/insights", controller.signal).then(setData).catch((e: unknown) => { if (!controller.signal.aborted) setError(errorMessage(e)); });
    return () => controller.abort();
  }, []);
  const chartData = data ? Object.entries(data.shap_summary.mean_abs_shap).sort((a, b) => b[1] - a[1]).map(([feature, value]) => ({ feature: feature.replaceAll("_", " "), value })) : [];
  return <main className="page-content">
    <PageHeading eyebrow="MODEL TRANSPARENCY · { EXPLAINABILITY }" title="Understand the ranking." description="See which input features most shaped the model’s relative landscape scores." />
    <Disclaimer />
    {error ? <ErrorBlock message={error} /> : !data ? <LoadingBlock label="Loading model diagnostics" /> : <>
      <section className="insight-cards"><article className="stat-card"><div className="stat-top"><span>EXPLAINED CELL-YEARS</span><span className="stat-glyph green">✳</span></div><div className="stat-value">{data.shap_summary.n_cell_years.toLocaleString()}</div><div className="stat-foot">{data.shap_summary.scope}</div></article><article className="stat-card"><div className="stat-top"><span>TOP CONTRIBUTING FEATURE</span><span className="mini-badge orange">GLOBAL SUMMARY</span></div><div className="stat-value stat-feature">{chartData[0]?.feature ?? "—"}</div><div className="stat-foot">Mean absolute SHAP · {chartData[0]?.value.toFixed(3)}</div></article><article className="stat-card"><div className="stat-top"><span>MODEL COMPARISON</span><span className="mini-badge neutral">PHASE 6 DATA PENDING</span></div><div className="stat-value">—</div><div className="stat-foot">Baseline comparison is not yet served by the API.</div></article></section>
      <section className="panel chart-panel"><div className="panel-head"><div><div className="eyebrow">GLOBAL FEATURE INFLUENCE</div><h2>Mean absolute SHAP contribution</h2><p className="muted">Average magnitude of each feature’s contribution across all scored cell-years.</p></div><span className="chart-unit">RAW LOG-ODDS MARGIN</span></div><div className="chart-wrap"><ResponsiveContainer width="100%" height="100%"><BarChart data={chartData} layout="vertical" margin={{ top: 6, right: 30, left: 16, bottom: 6 }}><CartesianGrid horizontal={false} stroke="#e7e8e2" /><XAxis type="number" axisLine={false} tickLine={false} tick={{ fill: "#84877f", fontSize: 11 }} /><YAxis type="category" dataKey="feature" width={190} axisLine={false} tickLine={false} tick={{ fill: "#4b514a", fontSize: 12 }} /><Tooltip cursor={{ fill: "#f3f4ef" }} formatter={(value) => [Number(value).toFixed(4), "Mean |SHAP|"]} contentStyle={{ borderRadius: 8, borderColor: "#e4e6de", fontSize: 12 }} /><Bar dataKey="value" radius={[0, 4, 4, 0]} barSize={20}>{chartData.map((entry, i) => <Cell key={entry.feature} fill={i === 0 ? "#2d6651" : i < 3 ? "#559174" : "#91b39d"} />)}</Bar></BarChart></ResponsiveContainer></div><p className="chart-caption">Higher bars mean stronger influence on ranking. Direction and cell-specific effect can differ; inspect a hexagon’s SHAP values on the map.</p></section>
      <div className="method-note"><div className="method-mark">i</div><div><strong>Reading the explanation</strong><p>{data.caveat}. SHAP values describe how features shape the model’s ranking output. They do not establish causal relationships, and background cells are sampled pseudo-absences rather than verified conflict-free locations.</p></div></div>
    </>}
  </main>;
}
