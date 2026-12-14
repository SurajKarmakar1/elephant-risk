"use client";

import { useEffect, useRef, useState } from "react";
import type { Map as MapLibreMap } from "maplibre-gl";
import { api, errorMessage, type ConflictCollection, type RiskCollection, type RiskProperties, type ShapEntry } from "../../lib/api";
import { RISK_COLORS, RISK_LEVELS } from "../../lib/riskColors";
import { Disclaimer, ErrorBlock, LoadingBlock, PageHeading } from "../components/AppShell";

const YEARS = [2004, 2005, 2006, 2007, 2008, 2009, 2010, 2019, 2020, 2021, 2022, 2023];
const STYLE_URL = "https://tiles.openfreemap.org/styles/liberty";
const offlineStyle = "/offline-style.json";

export default function MapDashboard() {
  const mapHost = useRef<HTMLDivElement>(null);
  const mapRef = useRef<MapLibreMap | null>(null);
  const layersReady = useRef(false);
  const interactionsReady = useRef(false);
  const fallbackRef = useRef(false);
  const showConflictsRef = useRef(false);
  const yearRef = useRef(2023);
  const [year, setYear] = useState(2023);
  const [showConflicts, setShowConflicts] = useState(false);
  const [fallback, setFallback] = useState(false);
  const [mapError, setMapError] = useState("");
  const [detail, setDetail] = useState<RiskProperties | null>(null);
  const [explanation, setExplanation] = useState<ShapEntry[] | null>(null);
  const [detailError, setDetailError] = useState("");
  const [loadedYear, setLoadedYear] = useState<number | null>(null);
  const [cellCount, setCellCount] = useState(0);
  const [dataError, setDataError] = useState("");
  const dataRef = useRef<RiskCollection | null>(null);
  const conflictsRef = useRef<ConflictCollection | null>(null);

  const installLayers = (map: MapLibreMap) => {
    if (!map.getSource("risk")) map.addSource("risk", { type: "geojson", data: dataRef.current ?? { type: "FeatureCollection", features: [] } });
    if (!map.getLayer("risk-fill")) map.addLayer({ id: "risk-fill", type: "fill", source: "risk", paint: { "fill-color": ["match", ["get", "risk_level"], "low", RISK_COLORS.low, "moderate", RISK_COLORS.moderate, "high", RISK_COLORS.high, "critical", RISK_COLORS.critical, "#94a3b8"], "fill-opacity": 0.48 } });
    if (!map.getLayer("risk-outline")) map.addLayer({ id: "risk-outline", type: "line", source: "risk", paint: { "line-color": "#fffdf8", "line-width": 0.75, "line-opacity": 0.68 } });
    if (!map.getSource("conflicts")) map.addSource("conflicts", { type: "geojson", data: conflictsRef.current ?? { type: "FeatureCollection", features: [] } });
    if (!map.getLayer("conflict-points")) map.addLayer({ id: "conflict-points", type: "circle", source: "conflicts", layout: { visibility: showConflictsRef.current ? "visible" : "none" }, paint: { "circle-radius": ["interpolate", ["linear"], ["zoom"], 6, 2.2, 11, 4], "circle-color": "#183c32", "circle-stroke-color": "#fffdf8", "circle-stroke-width": 1, "circle-opacity": 0.82 } });
    layersReady.current = true;
    if (!interactionsReady.current) {
      map.on("click", "risk-fill", (event) => {
        const raw = event.features?.[0]?.properties as (RiskProperties & { risk_score: number | string; year: number | string }) | undefined;
        const props = raw ? { ...raw, risk_score: Number(raw.risk_score), year: Number(raw.year) } : undefined;
        if (!props?.cell_id) return;
        setDetail(props); setExplanation(null); setDetailError("");
        void api<ShapEntry[]>(`/explain/${encodeURIComponent(props.cell_id)}?year=${yearRef.current}`).then(setExplanation).catch((e: unknown) => setDetailError(errorMessage(e)));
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
    const controller = new AbortController();
    Promise.all([api<RiskCollection>(`/risk-map?year=${year}`, controller.signal), api<ConflictCollection>(`/conflicts?year_from=2004&year_to=${year}`, controller.signal)])
      .then(([risk, conflicts]) => {
        if (controller.signal.aborted) return;
        dataRef.current = risk; conflictsRef.current = conflicts;
        setCellCount(risk.features.length);
        setLoadedYear(year);
        const map = mapRef.current;
        if (map?.getSource("risk")) (map.getSource("risk") as import("maplibre-gl").GeoJSONSource).setData(risk);
        if (map?.getSource("conflicts")) (map.getSource("conflicts") as import("maplibre-gl").GeoJSONSource).setData(conflicts);
      }).catch((e: unknown) => { if (!controller.signal.aborted) { setDataError(errorMessage(e)); setLoadedYear(year); } });
    return () => controller.abort();
  }, [year]);

  useEffect(() => {
    showConflictsRef.current = showConflicts;
    const map = mapRef.current;
    if (map?.getLayer("conflict-points")) map.setLayoutProperty("conflict-points", "visibility", showConflicts ? "visible" : "none");
  }, [showConflicts, fallback]);

  const isLoading = loadedYear !== year;
  return <main className="page-content map-page">
    <PageHeading eyebrow="SPATIAL EXPLORER · CELL LEVEL" title="Risk map" description="Explore relative priority across the landscape. Select a hexagon to inspect its cell-level explanation." action={<label className="select-wrap"><span>YEAR</span><select value={year} onChange={(e) => { setDataError(""); setYear(Number(e.target.value)); setDetail(null); }} aria-label="Risk map year">{YEARS.map((y) => <option key={y}>{y}</option>)}</select><b>⌄</b></label>} />
    <Disclaimer />
    {dataError ? <ErrorBlock message={dataError} /> : <section className="map-workspace"><div className="map-toolbar"><div className="map-toolbar-left"><span className="map-data-dot" /><strong>{isLoading ? "Updating cells…" : `${cellCount.toLocaleString()} scored cells`}</strong><span className="toolbar-divider" /><span>{year} cell-year layer</span></div><label className={`toggle-control ${showConflicts ? "checked" : ""}`}><input type="checkbox" checked={showConflicts} onChange={(e) => setShowConflicts(e.target.checked)} /><span className="toggle-track" /><span>Historical conflict records</span></label></div>
      <div className="map-stage"><div ref={mapHost} className="map-canvas" aria-label="Interactive risk map" />
        {isLoading && <div className="map-loading"><LoadingBlock label="Loading risk cells" /></div>}
        {mapError && <div className="map-notice">Map could not start: {mapError}</div>}
        {fallback && <div className="offline-badge"><span /> Offline basemap · overlays active</div>}
        {detail && <aside className="cell-panel"><button className="panel-close" aria-label="Close cell details" onClick={() => setDetail(null)}>×</button><div className="eyebrow">SELECTED LANDSCAPE CELL</div><div className="cell-id">{detail.cell_id}</div><div className="cell-score-line"><div><small>RELATIVE RISK SCORE</small><strong>{Number(detail.risk_score).toFixed(3)}</strong></div><span className={`risk-badge ${detail.risk_level}`}><i />{detail.risk_level}</span></div><div className="cell-detail-divider" /><div className="eyebrow">CELL CONTRIBUTIONS</div>{explanation ? <div className="cell-factors">{explanation.slice().sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution)).slice(0, 5).map((entry) => <div key={entry.feature}><span>{entry.feature.replaceAll("_", " ")}</span><b className={entry.contribution >= 0 ? "positive" : "negative"}>{entry.contribution >= 0 ? "+" : "−"}{Math.abs(entry.contribution).toFixed(3)}</b></div>)}</div> : detailError ? <p className="inline-error">{detailError}</p> : <LoadingBlock label="Calculating explanation" />}<small className="panel-caveat">Contributions are SHAP values on the model’s raw log-odds margin.</small></aside>}
        <div className="map-legend"><small>RELATIVE PRIORITY</small>{RISK_LEVELS.map((level) => <div key={level}><i style={{ background: RISK_COLORS[level] }} />{level}</div>)}</div>
        <div className="map-coordinates">KAZIRANGA-INFLUENCED LANDSCAPE <span>·</span> ASSAM, INDIA</div>
      </div></section>}
  </main>;
}
