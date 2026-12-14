"use client";

import { useEffect, useState } from "react";
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api, errorMessage, type Insights, type MapModel } from "../../lib/api";
import { ErrorBlock, LoadingBlock, PageHeading } from "./AppShell";

export default function InsightsSection({ model }: { model: MapModel }) {
  const [data, setData] = useState<Insights | null>(null);
  const [error, setError] = useState("");
  const [loadedModel, setLoadedModel] = useState<MapModel | null>(null);
  const [errorModel, setErrorModel] = useState<MapModel | null>(null);
  useEffect(() => {
    const controller = new AbortController();
    api<Insights>(`/insights?model=${model}`, controller.signal).then((nextData) => { setData(nextData); setLoadedModel(model); }).catch((e: unknown) => { if (!controller.signal.aborted) { setError(errorMessage(e)); setErrorModel(model); } });
    return () => controller.abort();
  }, [model]);
  const chartData = data ? Object.entries(data.feature_summary.values).sort((a, b) => b[1] - a[1]).map(([feature, value]) => ({ feature: feature.replaceAll("_", " "), value })) : [];
  const comparison = data?.comparison;
  const benchmarkLabels: Record<string, string> = { lgbm: "LightGBM", logistic_regression: "Logistic Regression", random_forest: "Random Forest", naive: "Past-conflict baseline" };
  return <div className="">
    <PageHeading eyebrow="MODEL INSIGHTS" title="Feature influence" />
    {error && errorModel === model ? <ErrorBlock message={error} /> : !data || loadedModel !== model ? <LoadingBlock label="Loading model diagnostics" /> : <>
      <section className="mb-4 grid grid-cols-1 gap-3 sm:grid-cols-2">
        <article className="min-h-36 rounded-lg border border-neutral-200 bg-white p-4 shadow-sm"><div className="text-xs font-bold tracking-widest text-neutral-500">SCORED CELL-YEARS</div><div className="mt-4 text-3xl text-neutral-800">{data.feature_summary.n_cell_years.toLocaleString()}</div><div className="mt-2 text-sm text-neutral-500">{data.feature_summary.method}</div></article>
        <article className="min-h-36 rounded-lg border border-neutral-200 bg-white p-4 shadow-sm"><div className="flex items-center justify-between text-xs font-bold tracking-widest text-neutral-500"><span>TOP INFLUENTIAL FEATURE</span><span className="rounded bg-neutral-100 px-1.5 py-1">{model.toUpperCase()}</span></div><div className="mt-4 text-3xl capitalize text-neutral-800">{chartData[0]?.feature ?? "-"}</div><div className="mt-2 text-sm text-neutral-500">Influence score: {chartData[0]?.value.toFixed(3)}</div></article>
      </section>
      <section className="rounded-lg border border-neutral-200 bg-white p-4 shadow-sm"><div className="mb-3.5 flex items-center justify-between gap-3.5"><div><div className="text-xs font-bold tracking-[1.5px] text-neutral-500">SELECTED MODEL FEATURE INFLUENCE</div><h2 className="text-2xl">{data.feature_summary.method}</h2></div></div><div className="mt-2.5 h-[320px] w-full"><ResponsiveContainer width="100%" height="100%"><BarChart data={chartData} layout="vertical" margin={{ top: 6, right: 30, left: 16, bottom: 6 }}><CartesianGrid horizontal={false} stroke="#e5e5e5" /><XAxis type="number" axisLine={false} tickLine={false} tick={{ fill: "#666666", fontSize: 11 }} /><YAxis type="category" dataKey="feature" width={190} axisLine={false} tickLine={false} tick={{ fill: "#333333", fontSize: 12 }} /><Tooltip cursor={{ fill: "#f5f5f5" }} formatter={(value) => [Number(value).toFixed(4), "Influence"]} contentStyle={{ borderRadius: 8, borderColor: "#e5e5e5", fontSize: 12 }} /><Bar dataKey="value" radius={[0, 4, 4, 0]} barSize={20}>{chartData.map((entry, i) => <Cell key={entry.feature} fill={i === 0 ? "#111111" : i < 3 ? "#555555" : "#999999"} />)}</Bar></BarChart></ResponsiveContainer></div></section>
      <section className="mt-4 rounded-lg border border-neutral-200 bg-white p-4 shadow-sm">
        <div className="mb-4 flex flex-wrap items-end justify-between gap-3">
          <div><div className="text-xs font-bold tracking-[1.5px] text-neutral-500">MODEL BENCHMARK</div><h2 className="text-2xl text-neutral-900">Held-out ranking performance</h2></div>
          <span className="rounded bg-neutral-100 px-2 py-1 text-xs font-semibold text-neutral-600">3 models + baseline</span>
        </div>
        {comparison ? <div className="space-y-5">
          {Object.entries(comparison.held_out_by_year).sort(([a], [b]) => Number(a) - Number(b)).map(([year, result]) => <div key={year}>
            {(() => {
              const differences = ["lgbm", "logistic_regression", "random_forest"].flatMap((name) => {
                const interval = comparison.bootstrap_95ci[year]?.diff_vs_naive?.[name]?.pr_auc;
                return interval ? [`${benchmarkLabels[name]} [${interval[0].toFixed(3)}, ${interval[1].toFixed(3)}]`] : [];
              });
              return <>
            <div className="mb-2 flex items-center justify-between text-sm"><span className="font-semibold text-neutral-800">{year} <span className="ml-1 rounded bg-neutral-100 px-1.5 py-0.5 text-xs font-medium capitalize text-neutral-500">{result.split}</span></span><span className="text-neutral-500">{result.n_pos} presence · {result.n_bg} background</span></div>
            <div className="overflow-x-auto rounded-md border border-neutral-200"><table className="w-full min-w-[620px] text-left text-sm"><thead className="bg-neutral-50 text-xs uppercase tracking-wide text-neutral-500"><tr><th className="px-3 py-2.5 font-semibold">Method</th><th className="px-3 py-2.5 font-semibold">PR-AUC</th><th className="px-3 py-2.5 font-semibold">ROC-AUC</th><th className="px-3 py-2.5 font-semibold">Recall in top 10%</th></tr></thead><tbody>{["lgbm", "logistic_regression", "random_forest", "naive"].map((name) => { const metrics = result[name as keyof typeof result]; if (!metrics || typeof metrics !== "object" || !("pr_auc" in metrics)) return null; return <tr key={name} className="border-t border-neutral-100"><th className="whitespace-nowrap px-3 py-2.5 font-medium text-neutral-800">{benchmarkLabels[name]}</th><td className="px-3 py-2.5 tabular-nums text-neutral-700">{(metrics.pr_auc * 100).toFixed(1)}%</td><td className="px-3 py-2.5 tabular-nums text-neutral-700">{(metrics.roc_auc * 100).toFixed(1)}%</td><td className="px-3 py-2.5 tabular-nums text-neutral-700">{(metrics.recall_at_top10pct * 100).toFixed(1)}%</td></tr>; })}</tbody></table></div>
            {differences.length > 0 && <p className="mt-1.5 text-xs leading-5 text-neutral-500">PR-AUC difference vs baseline, paired 95% CI: {differences.join(" · ")}</p>}
              </>;
            })()}
          </div>)}
          <p className="text-xs leading-5 text-neutral-500">PR-AUC and ROC-AUC measure ranking on sampled presence/background data; they are not real-world accuracy or calibrated probabilities. The baseline ranks cells by past conflict density. 2023 is the untouched test year.</p>
        </div> : <p className="text-sm text-neutral-500">Benchmark metrics are not available yet. Run the ML training commands to generate them.</p>}
      </section>
    </>}
  </div>;
}
