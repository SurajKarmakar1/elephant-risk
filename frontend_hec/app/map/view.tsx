"use client";

import { useEffect, useRef, useState } from "react";
import type { Map as MapLibreMap } from "maplibre-gl";
import { api, errorMessage, type ConflictCollection, type MapModel, type RiskCollection, type RiskProperties, type ShapEntry } from "../../lib/api";
import { RISK_COLORS, RISK_LEVELS } from "../../lib/riskColors";
import { RISK_BADGE_CLASSES } from "../../lib/riskBadgeClasses";
import { ErrorBlock, LoadingBlock, PageHeading } from "../components/AppShell";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "../../components/ui/select";

const YEARS = [2004, 2005, 2006, 2007, 2008, 2009, 2010, 2019, 2020, 2021, 2022, 2023];
const MODELS = [
  { value: "lgbm", label: "LightGBM" },
  { value: "logistic_regression", label: "Logistic Regression" },
  { value: "random_forest", label: "Random Forest" },
] as const;
const STYLE_URL = "https://tiles.openfreemap.org/styles/liberty";
const offlineStyle = "/offline-style.json";

export default function MapDashboard({ model, onModelChange }: { model: MapModel; onModelChange: (model: MapModel) => void }) {
  const mapHost = useRef<HTMLDivElement>(null);
  const mapRef = useRef<MapLibreMap | null>(null);
  const layersReady = useRef(false);
  const interactionsReady = useRef(false);
  const fallbackRef = useRef(false);
  const showConflictsRef = useRef(false);
  const yearRef = useRef(2023);
  const modelRef = useRef<MapModel>("lgbm");
  const [year, setYear] = useState(2023);
  const [showConflicts, setShowConflicts] = useState(false);
  const [fallback, setFallback] = useState(false);
  const [mapError, setMapError] = useState("");
  const [detail, setDetail] = useState<RiskProperties | null>(null);
  const [explanation, setExplanation] = useState<ShapEntry[] | null>(null);
  const [detailError, setDetailError] = useState("");
  const [loadedYear, setLoadedYear] = useState<number | null>(null);
  const [loadedModel, setLoadedModel] = useState<MapModel | null>(null);
  const [cellCount, setCellCount] = useState(0);
  const [dataError, setDataError] = useState("");
  const dataRef = useRef<RiskCollection | null>(null);
  const conflictsRef = useRef<ConflictCollection | null>(null);

  const installLayers = (map: MapLibreMap) => {
    if (!map.getSource("risk")) map.addSource("risk", { type: "geojson", data: dataRef.current ?? { type: "FeatureCollection", features: [] } });
    if (!map.getLayer("risk-fill")) map.addLayer({ id: "risk-fill", type: "fill", source: "risk", paint: { "fill-color": ["match", ["get", "risk_level"], "low", RISK_COLORS.low, "moderate", RISK_COLORS.moderate, "high", RISK_COLORS.high, "critical", RISK_COLORS.critical, "#94a3b8"], "fill-opacity": 0.48 } });
    if (!map.getLayer("risk-outline")) map.addLayer({ id: "risk-outline", type: "line", source: "risk", paint: { "line-color": "#fffdf8", "line-width": 0.75, "line-opacity": 0.68 } });
    if (!map.getSource("conflicts")) map.addSource("conflicts", { type: "geojson", data: conflictsRef.current ?? { type: "FeatureCollection", features: [] } });
    if (!map.getLayer("conflict-points")) map.addLayer({ id: "conflict-points", type: "circle", source: "conflicts", layout: { visibility: showConflictsRef.current ? "visible" : "none" }, paint: { "circle-radius": ["interpolate", ["linear"], ["zoom"], 6, 2.2, 11, 4], "circle-color": "#111111", "circle-stroke-color": "#ffffff", "circle-stroke-width": 1, "circle-opacity": 0.82 } });
    layersReady.current = true;
    if (!interactionsReady.current) {
      map.on("click", "risk-fill", (event) => {
        const raw = event.features?.[0]?.properties as (RiskProperties & { risk_score: number | string; year: number | string }) | undefined;
        const props = raw ? { ...raw, risk_score: Number(raw.risk_score), year: Number(raw.year) } : undefined;
        if (!props?.cell_id) return;
        setDetail(props); setExplanation(null); setDetailError("");
        if (modelRef.current !== "random_forest") {
          void api<ShapEntry[]>(`/explain/${encodeURIComponent(props.cell_id)}?year=${yearRef.current}&model=${modelRef.current}`).then(setExplanation).catch((e: unknown) => setDetailError(errorMessage(e)));
        } else {
          setExplanation([]);
        }
      });
      map.on("mouseenter", "risk-fill", () => { map.getCanvas().style.cursor = "pointer"; });
      map.on("mouseleave", "risk-fill", () => { map.getCanvas().style.cursor = ""; });
      interactionsReady.current = true;
    }
    if (!map.getCenter().lng || map.getZoom() < 3) map.jumpTo({ center: [92.82, 26.76], zoom: 8.25 });
  };

  useEffect(() => {
    let disposed = false;
    let map: MapLibreMap | undefined;
    let styleFallbackTimer: ReturnType<typeof setTimeout> | undefined;
    layersReady.current = false;
    interactionsReady.current = false;
    fallbackRef.current = false;
    void import("maplibre-gl").then((maplibre) => {
      if (disposed || !mapHost.current) return;
      maplibre.setWorkerUrl("/maplibre-gl-worker.mjs");
      const instance = new maplibre.Map({ container: mapHost.current, style: STYLE_URL, center: [92.82, 26.76], zoom: 8.25 });
      map = instance;
      mapRef.current = instance;
      instance.addControl(new maplibre.NavigationControl({ showCompass: false }), "top-right");
      const applyOfflineStyle = () => {
        if (fallbackRef.current) return;
        fallbackRef.current = true;
        setFallback(true);
        instance.setStyle(offlineStyle);
      };
      instance.on("style.load", () => {
        if (!layersReady.current && styleFallbackTimer) clearTimeout(styleFallbackTimer);
        try {
          installLayers(instance);
        } catch (error) {
          console.error("Failed to add risk map layers", error);
          setMapError(errorMessage(error));
        }
      });
      instance.on("error", (event) => {
        if (!fallbackRef.current && event.error && !layersReady.current) {
          applyOfflineStyle();
        }
      });
      styleFallbackTimer = setTimeout(() => {
        if (!layersReady.current) applyOfflineStyle();
      }, 7000);
    }).catch((e: unknown) => setMapError(errorMessage(e)));
    return () => { disposed = true; if (styleFallbackTimer) clearTimeout(styleFallbackTimer); map?.remove(); mapRef.current = null; };
  }, []);

  useEffect(() => {
    yearRef.current = year;
    modelRef.current = model;
    const controller = new AbortController();
    Promise.all([api<RiskCollection>(`/risk-map?year=${year}&model=${model}`, controller.signal), api<ConflictCollection>(`/conflicts?year_from=2004&year_to=${year}`, controller.signal)])
      .then(([risk, conflicts]) => {
        if (controller.signal.aborted) return;
        dataRef.current = risk; conflictsRef.current = conflicts;
        setCellCount(risk.features.length);
        setLoadedYear(year);
        setLoadedModel(model);
        const map = mapRef.current;
        if (map?.getSource("risk")) (map.getSource("risk") as import("maplibre-gl").GeoJSONSource).setData(risk);
        if (map?.getSource("conflicts")) (map.getSource("conflicts") as import("maplibre-gl").GeoJSONSource).setData(conflicts);
      }).catch((e: unknown) => { if (!controller.signal.aborted) { setDataError(errorMessage(e)); setLoadedYear(year); } });
    return () => controller.abort();
  }, [year, model]);

  useEffect(() => {
    showConflictsRef.current = showConflicts;
    const map = mapRef.current;
    if (map?.getLayer("conflict-points")) map.setLayoutProperty("conflict-points", "visibility", showConflicts ? "visible" : "none");
  }, [showConflicts, fallback]);

  const isLoading = loadedYear !== year || loadedModel !== model;
  const modelLabel = MODELS.find((entry) => entry.value === model)?.label ?? "LightGBM";
  return <div className="min-w-0 w-full">
    <PageHeading eyebrow="SPATIAL EXPLORER | CELL LEVEL" title="Risk map" action={<div className="flex flex-wrap items-center justify-end gap-x-3 gap-y-2">
      <label className="flex h-9 items-center gap-2"><span className="text-xs tracking-widest text-neutral-500">MODEL</span><Select value={model} onValueChange={(value) => { if (value && MODELS.some((entry) => entry.value === value)) { setDataError(""); onModelChange(value as MapModel); setDetail(null); } }}><SelectTrigger aria-label="Risk map model" className="h-9 min-w-40 border-neutral-200 bg-white text-sm font-semibold text-neutral-700"><SelectValue /></SelectTrigger><SelectContent align="start" alignItemWithTrigger={false} className="border border-neutral-200 bg-white text-neutral-800 shadow-lg">{MODELS.map((entry) => <SelectItem className="text-neutral-800 focus:bg-neutral-100 focus:text-neutral-900" key={entry.value} value={entry.value}>{entry.label}</SelectItem>)}</SelectContent></Select></label>
      <label className="flex h-9 items-center gap-2"><span className="text-xs tracking-widest text-neutral-500">YEAR</span><Select value={String(year)} onValueChange={(value) => { if (value) { setDataError(""); setYear(Number(value)); setDetail(null); } }}><SelectTrigger aria-label="Risk map year" className="h-9 min-w-20 border-neutral-200 bg-white text-sm font-semibold text-neutral-700"><SelectValue /></SelectTrigger><SelectContent align="start" alignItemWithTrigger={false} className="border border-neutral-200 bg-white text-neutral-800 shadow-lg">{YEARS.map((y) => <SelectItem className="text-neutral-800 focus:bg-neutral-100 focus:text-neutral-900" key={y} value={String(y)}>{y}</SelectItem>)}</SelectContent></Select></label>
    </div>} />
    {dataError ? <ErrorBlock message={dataError} /> : <section className="min-w-0 w-full overflow-hidden rounded-md border border-neutral-200 bg-white shadow-sm max-sm:mx-[-1rem] max-sm:rounded-none max-sm:border-x-0"><div className="flex h-12 items-center justify-between border-b border-neutral-200 px-4 max-sm:px-2.5"><div className="flex items-center gap-2 text-xs text-neutral-500 max-sm:gap-1.5 max-sm:text-xs [&>strong]:text-sm [&>strong]:font-semibold [&>strong]:text-neutral-700 max-sm:[&>strong]:text-sm"><span className="h-1.5 w-1.5 rounded-full bg-neutral-500" /><strong>{isLoading ? "Updating cells..." : `${cellCount.toLocaleString()} scored cells`}</strong><span className="mx-0.5 h-3.5 border-l border-neutral-200" /><span>{modelLabel} / {year}</span></div><label className="flex cursor-pointer items-center gap-2 text-xs text-neutral-600 max-sm:gap-1 max-sm:text-xs"><input className="peer sr-only" type="checkbox" checked={showConflicts} onChange={(e) => setShowConflicts(e.target.checked)} /><span className="relative h-3.5 w-6 rounded-full bg-neutral-200 transition-colors after:absolute after:left-0.5 after:top-0.5 after:h-2.5 after:w-2.5 after:rounded-full after:bg-white after:transition-transform peer-checked:bg-neutral-500 peer-checked:after:translate-x-[11px]" /><span>Historical conflict records</span></label></div>
      <div className="relative h-[64vh] max-h-[650px] min-h-[430px] w-full bg-neutral-100 max-sm:h-[calc(100dvh-265px)] max-sm:min-h-[390px]"><div ref={mapHost} className="absolute inset-0 z-0 h-full w-full" aria-label="Interactive risk map" />
        {isLoading && <div className="pointer-events-none absolute left-1/2 top-3 z-[3] -translate-x-1/2 [&_.loading-block]:min-h-0 [&_.loading-block]:justify-start [&_.loading-block]:rounded [&_.loading-block]:border [&_.loading-block]:border-neutral-200 [&_.loading-block]:bg-white/95 [&_.loading-block]:px-2.5 [&_.loading-block]:py-2 [&_.loading-block]:text-sm"><LoadingBlock label="Loading risk cells" /></div>}
        {mapError && <div className="absolute left-3 top-3 z-[3] rounded border border-neutral-200 bg-white p-2 text-xs text-neutral-600 shadow">Map could not start: {mapError}</div>}
        {fallback && <div className="absolute left-3 top-3 z-[3] rounded border border-neutral-200 bg-white px-2 py-1.5 text-xs text-neutral-600 shadow [&>span]:mr-1.5 [&>span]:inline-block [&>span]:h-1.5 [&>span]:w-1.5 [&>span]:rounded-full [&>span]:bg-neutral-500"><span /> Offline basemap | overlays active</div>}
        {detail && <aside className="absolute right-3 top-3 bottom-3 z-[4] w-[282px] overflow-y-auto overscroll-contain rounded-md border border-neutral-200 bg-white p-4 shadow-xl max-sm:left-2.5 max-sm:right-2.5 max-sm:top-auto max-sm:bottom-2.5 max-sm:w-auto max-sm:max-h-[55%] max-sm:p-3.5">
          <button className="absolute right-3 top-2 cursor-pointer border-0 bg-transparent text-xl text-neutral-500 hover:text-neutral-800" aria-label="Close cell details" onClick={() => setDetail(null)}>x</button>
          <div className="text-xs font-bold tracking-[1.5px] text-neutral-500">SELECTED LANDSCAPE CELL</div>
          <div className="mt-2 break-all font-mono text-xs text-neutral-600">{detail.cell_id}</div>
          <div className="mt-5 flex items-end justify-between [&_small]:block [&_small]:text-xs [&_small]:tracking-widest [&_small]:text-neutral-500 [&_strong]:mt-1 [&_strong]:block [&_strong]:text-3xl [&_strong]:font-normal [&_strong]:text-neutral-700">
            <div><small>RELATIVE RISK SCORE ({modelLabel})</small><strong>{Number(detail.risk_score).toFixed(3)}</strong></div>
            <span className={`inline-flex items-center gap-1 rounded px-2 py-1 text-xs capitalize [&>i]:h-1 [&>i]:w-1 [&>i]:rounded-full [&>i]:bg-current ${RISK_BADGE_CLASSES[detail.risk_level]}`}><i />{detail.risk_level}</span>
          </div>
          <div className="my-4 border-t border-neutral-200" />
          {model !== "random_forest" ? <><div className="text-xs font-bold tracking-[1.5px] text-neutral-500">{model === "lgbm" ? "CELL SHAP CONTRIBUTIONS" : "CELL LOG-ODDS CONTRIBUTIONS"}</div>{explanation ? <div className="mt-2 grid [&>div]:flex [&>div]:justify-between [&>div]:gap-2 [&>div]:border-b [&>div]:border-neutral-100 [&>div]:py-2 [&>div]:text-sm [&>div]:capitalize [&>div]:text-neutral-600 [&_b]:font-mono [&_.positive]:text-neutral-900 [&_.negative]:text-neutral-400">{explanation.slice().sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution)).slice(0, 5).map((entry) => <div key={entry.feature}><span>{entry.feature.replaceAll("_", " ")}</span><b className={entry.contribution >= 0 ? "positive" : "negative"}>{entry.contribution >= 0 ? "+" : "-"}{Math.abs(entry.contribution).toFixed(3)}</b></div>)}</div> : detailError ? <p className="text-sm text-neutral-600">{detailError}</p> : <LoadingBlock label="Loading cell explanation" />}</> : <p className="text-sm leading-5 text-neutral-500">Random Forest uses global feature importance; it does not provide per-cell contributions here.</p>}
        </aside>}
        <div className="absolute bottom-6 left-3 z-[2] grid min-w-[120px] gap-2 rounded border border-neutral-200 bg-white/95 p-3 text-neutral-600 shadow [&>small]:mb-0.5 [&>small]:text-xs [&>small]:tracking-widest [&>small]:text-neutral-500 [&>div]:flex [&>div]:items-center [&>div]:gap-2 [&>div]:text-xs [&>div]:capitalize [&_i]:h-2 [&_i]:w-2 [&_i]:rounded-sm"><small>RELATIVE PRIORITY</small>{RISK_LEVELS.map((level) => <div key={level}><i style={{ background: RISK_COLORS[level] }} />{level}</div>)}</div>
        <div className="absolute bottom-2.5 right-3 z-[2] rounded bg-white/80 p-1.5 text-xs tracking-widest text-neutral-600 [&>span]:px-1">KAZIRANGA-INFLUENCED LANDSCAPE <span>|</span> ASSAM, INDIA</div>
      </div></section>}
  </div>;
}

