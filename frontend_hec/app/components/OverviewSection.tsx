"use client";

import { useEffect, useState } from "react";
import { api, errorMessage, type Insights, type RiskCollection } from "../../lib/api";
import { ErrorBlock, LoadingBlock } from "./AppShell";
import { RISK_LEVELS } from "../../lib/riskColors";

export default function OverviewSection() {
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
  const total = features.length;
  const priority = counts.find((x) => x.level === "high")!.count + counts.find((x) => x.level === "critical")!.count;

  return <div className="overview-section">
    {error ? <ErrorBlock message={error} /> : !data ? <LoadingBlock /> : <>
      <section className="stats-grid" aria-label="Risk map summary">
        <article className="stat-card stat-card-strong"><div className="stat-top"><span>CELLS ASSESSED</span></div><div className="stat-value">{total.toLocaleString()}</div><div className="stat-foot">H3 landscape cells · resolution 8</div></article>
        <article className="stat-card"><div className="stat-top"><span>HIGHER PRIORITY</span><span className="mini-badge orange">HIGH + CRITICAL</span></div><div className="stat-value">{priority.toLocaleString()}</div><div className="stat-foot">{total ? `${((priority / total) * 100).toFixed(1)}% of assessed cells` : "Relative ranking bands"}</div><div className="progress-track"><i style={{ width: `${total ? (priority / total) * 100 : 0}%` }} /></div></article>
      </section>
      <section>
        <article className="panel summary-panel"><div className="eyebrow">MODEL SNAPSHOT</div><h2>What shapes priority</h2><p className="muted">Global mean absolute SHAP contribution across scored cell-years.</p>{insights ? <div className="factor-list">{Object.entries(insights.shap_summary.mean_abs_shap).slice(0, 5).map(([name, value], i) => { const max = Object.values(insights.shap_summary.mean_abs_shap)[0] || 1; return <div className="factor-row" key={name}><span className="factor-rank">0{i + 1}</span><div className="factor-main"><div><span>{name.replaceAll("_", " ")}</span><strong>{value.toFixed(3)}</strong></div><div className="factor-bar"><i style={{ width: `${(value / max) * 100}%` }} /></div></div></div>; })}</div> : <LoadingBlock label="Loading model summary" />}<a className="panel-bottom-link" href="#insights">View model insights <span>→</span></a></article>
      </section>
    </>}
  </div>;
}
