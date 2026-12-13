"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { api, errorMessage, type Insights, type RiskCollection } from "../lib/api";
import { Disclaimer, ErrorBlock, LoadingBlock, PageHeading } from "./components/AppShell";
import { RISK_COLORS, RISK_LEVELS } from "../lib/riskColors";

export default function Home() {
  const [data, setData] = useState<RiskCollection | null>(null);
  const [insights, setInsights] = useState<Insights | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    const controller = new AbortController();
    Promise.all([api<RiskCollection>("/risk-map", controller.signal), api<Insights>("/insights", controller.signal)])
      .then(([map, summary]) => { setData(map); setInsights(summary); })
      .catch((e: unknown) => { if (!controller.signal.aborted) setError(errorMessage(e)); });
    return () => controller.abort();
  }, []);
  const features = data?.features ?? [];
  const counts = RISK_LEVELS.map((level) => ({ level, count: features.filter((f) => f.properties?.risk_level === level).length }));
  const year = features[0]?.properties?.year ?? 2023;
  const total = features.length;
  const priority = counts.find((x) => x.level === "high")!.count + counts.find((x) => x.level === "critical")!.count;

  return <main className="page-content overview-page">
    <PageHeading eyebrow="LANDSCAPE OVERVIEW · { KAZIRANGA REGION }" title="Conflict priority, made visible." description="Explore the places where historical conflict patterns and landscape conditions point to higher field verification priority." action={<span className="year-pill"><span /> LATEST SCORED YEAR&nbsp; <strong>{year}</strong></span>} />
    <Disclaimer />
    {error ? <ErrorBlock message={error} /> : !data ? <LoadingBlock /> : <>
      <section className="stats-grid" aria-label="Risk map summary">
        <article className="stat-card stat-card-strong"><div className="stat-top"><span>CELLS ASSESSED</span><span className="stat-glyph">⌗</span></div><div className="stat-value">{total.toLocaleString()}</div><div className="stat-foot">H3 landscape cells · resolution 8</div><div className="stat-spark"><i style={{ width: "72%" }} /><i style={{ width: "91%" }} /><i style={{ width: "64%" }} /><i style={{ width: "84%" }} /><i style={{ width: "100%" }} /><i style={{ width: "75%" }} /></div></article>
        <article className="stat-card"><div className="stat-top"><span>HIGHER PRIORITY</span><span className="mini-badge orange">HIGH + CRITICAL</span></div><div className="stat-value">{priority.toLocaleString()}</div><div className="stat-foot">{total ? `${((priority / total) * 100).toFixed(1)}% of assessed cells` : "Relative ranking bands"}</div><div className="progress-track"><i style={{ width: `${total ? (priority / total) * 100 : 0}%` }} /></div></article>
        <article className="stat-card"><div className="stat-top"><span>EXPLAINABILITY</span><span className="stat-glyph green">✳</span></div><div className="stat-value">SHAP</div><div className="stat-foot">Cell-level contributing factors available</div><div className="factor-tags"><span>Landscape</span><span>History</span><span>Model</span></div></article>
      </section>
      <section className="overview-grid">
        <article className="panel map-preview-panel"><div className="panel-head"><div><div className="eyebrow">SPATIAL PRIORITY</div><h2>Risk landscape</h2></div><Link className="text-link" href="/map">Explore map <span>↗</span></Link></div><Link href="/map" className="map-preview" aria-label="Open interactive risk map"><div className="preview-wash" /><div className="preview-river" /><div className="preview-grid">{Array.from({ length: 48 }, (_, i) => <i key={i} style={{ background: RISK_COLORS[["low", "moderate", "high", "critical"][(i * 13 + Math.floor(i / 6) * 3) % 4] as keyof typeof RISK_COLORS], opacity: [0.27, 0.34, 0.42, 0.61][(i * 7) % 4] }} />)}</div><div className="map-location"><span className="pin-dot" /><div><strong>ASSAM</strong><small>KAZIRANGA LANDSCAPE</small></div></div><div className="preview-scale">92°42′E&nbsp; — &nbsp;93°22′E</div></Link><div className="legend-row">{counts.map(({ level, count }) => <div className="legend-item" key={level}><i style={{ background: RISK_COLORS[level] }} /><span>{level}</span><strong>{count.toLocaleString()}</strong></div>)}</div></article>
        <article className="panel summary-panel"><div className="eyebrow">MODEL SNAPSHOT</div><h2>What shapes priority</h2><p className="muted">Global mean absolute SHAP contribution across scored cell-years.</p>{insights ? <div className="factor-list">{Object.entries(insights.shap_summary.mean_abs_shap).slice(0, 5).map(([name, value], i) => { const max = Object.values(insights.shap_summary.mean_abs_shap)[0] || 1; return <div className="factor-row" key={name}><span className="factor-rank">0{i + 1}</span><div className="factor-main"><div><span>{name.replaceAll("_", " ")}</span><strong>{value.toFixed(3)}</strong></div><div className="factor-bar"><i style={{ width: `${(value / max) * 100}%` }} /></div></div></div>; })}</div> : <LoadingBlock label="Loading model summary" />}<Link className="panel-bottom-link" href="/insights">View model insights <span>→</span></Link></article>
      </section>
      <section className="bottom-cta"><div><span className="cta-index">01</span><div><strong>Start with the map</strong><small>Inspect scored hexagons and cell explanations</small></div></div><Link href="/map" className="button-primary">Open risk map <span>↗</span></Link></section>
    </>}
  </main>;
}
