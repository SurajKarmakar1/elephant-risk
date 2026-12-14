"use client";

import { useEffect, useState } from "react";
import { api, errorMessage, type Insights, type MapModel, type RiskCollection } from "../../lib/api";
import { ErrorBlock, LoadingBlock } from "./AppShell";
import { RISK_LEVELS } from "../../lib/riskColors";

export default function OverviewSection({ model }: { model: MapModel }) {
  const [data, setData] = useState<RiskCollection | null>(null);
  const [insights, setInsights] = useState<Insights | null>(null);
  const [error, setError] = useState("");
  const [loadedModel, setLoadedModel] = useState<MapModel | null>(null);
  const [errorModel, setErrorModel] = useState<MapModel | null>(null);
  useEffect(() => {
    const controller = new AbortController();
    Promise.all([api<RiskCollection>(`/risk-map?model=${model}`, controller.signal), api<Insights>(`/insights?model=${model}`, controller.signal)])
      .then(([map, summary]) => { setData(map); setInsights(summary); setLoadedModel(model); })
      .catch((e: unknown) => { if (!controller.signal.aborted) { setError(errorMessage(e)); setErrorModel(model); } });
    return () => controller.abort();
  }, [model]);
  const features = data?.features ?? [];
  const counts = RISK_LEVELS.map((level) => ({ level, count: features.filter((f) => f.properties?.risk_level === level).length }));
  const total = features.length;
  const priority = counts.find((x) => x.level === "high")!.count + counts.find((x) => x.level === "critical")!.count;

  return <div>
    {error && errorModel === model ? <ErrorBlock message={error} /> : !data || loadedModel !== model ? <LoadingBlock /> : <>
      <section className="mb-4 grid grid-cols-1 gap-3.5 sm:grid-cols-2" aria-label="Risk map summary">
        <article className="relative min-h-36 overflow-hidden rounded-lg border border-neutral-900 bg-neutral-900 p-4 text-white shadow-sm"><div className="flex items-center justify-between text-xs font-bold tracking-widest text-neutral-300"><span>CELLS ASSESSED</span></div><div className="mt-4 text-3xl leading-none tracking-tight">{total.toLocaleString()}</div><div className="mt-2 text-xs text-neutral-300">H3 resolution 8</div></article>
        <article className="relative min-h-36 rounded-lg border border-neutral-200 bg-white p-4 shadow-sm"><div className="flex items-center justify-between text-xs font-bold tracking-widest text-neutral-500"><span>HIGHER PRIORITY</span><span className="rounded bg-orange-50 px-1.5 py-1 text-xs text-orange-700">HIGH + CRITICAL</span></div><div className="mt-4 text-3xl leading-none tracking-tight text-neutral-800">{priority.toLocaleString()}</div><div className="mt-2 text-sm text-neutral-500">{total ? `${((priority / total) * 100).toFixed(1)}% of assessed cells` : "Relative ranking bands"}</div><div className="mt-3 h-[3px] rounded bg-neutral-100"><i className="block h-full rounded bg-amber-600" style={{ width: `${total ? (priority / total) * 100 : 0}%` }} /></div></article>
      </section>
      <section>
        <article className="flex min-h-0 flex-col rounded-lg border border-neutral-200 bg-white p-4 shadow-sm">
          <div className="text-xs font-bold tracking-[1.5px] text-neutral-500">SELECTED MODEL FEATURE INFLUENCE</div>
          <h2 className="mt-1 text-xl font-normal text-neutral-800">{model === "random_forest" ? "Top global features" : "Top contributing factors"}</h2>
          {insights ? <div className="grid gap-3">
            {Object.entries(insights.feature_summary.values).sort((a, b) => b[1] - a[1]).slice(0, 5).map(([name, value], i, top) => { const max = top[0]?.[1] || 1; return <div className="flex items-center gap-2.5" key={name}><span className="text-xs text-neutral-400">0{i + 1}</span><div className="min-w-0 flex-1"><div className="flex justify-between gap-2 text-sm capitalize text-neutral-600"><span>{name.replaceAll("_", " ")}</span><strong className="font-normal text-neutral-500">{value.toFixed(3)}</strong></div><div className="mt-1 h-[3px] rounded bg-neutral-100"><i className="block h-[3px] rounded bg-neutral-500" style={{ width: `${(value / max) * 100}%` }} /></div></div></div>; })}
            <p className="text-xs leading-5 text-neutral-500">{insights.feature_summary.method}</p>
          </div> : <LoadingBlock label="Loading model summary" />}
          <a className="mt-auto pt-4 text-sm font-semibold text-neutral-600 hover:text-neutral-900" href="#insights">Model insights</a>
        </article>
      </section>
    </>}
  </div>;
}
