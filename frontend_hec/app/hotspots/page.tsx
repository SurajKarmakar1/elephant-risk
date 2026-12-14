"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { api, errorMessage, type Hotspot } from "../../lib/api";
import { RISK_COLORS } from "../../lib/riskColors";
import { Disclaimer, ErrorBlock, LoadingBlock, PageHeading } from "../components/AppShell";

const YEARS = [2004, 2005, 2006, 2007, 2008, 2009, 2010, 2019, 2020, 2021, 2022, 2023];
export default function HotspotsPage() {
  const [year, setYear] = useState(2023);
  const [cells, setCells] = useState<Hotspot[]>([]);
  const [loadedYear, setLoadedYear] = useState<number | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    const controller = new AbortController();
    api<{ year: number; cells: Hotspot[] }>(`/hotspots?year=${year}&limit=100`, controller.signal).then((r) => { setCells(r.cells); setLoadedYear(year); }).catch((e: unknown) => { if (!controller.signal.aborted) { setError(errorMessage(e)); setLoadedYear(year); } });
    return () => controller.abort();
  }, [year]);
  return <main className="page-content">
    <PageHeading eyebrow="FIELD VERIFICATION QUEUE · TOP 100" title="Priority cells" description="The highest relative risk scores for the selected year, ordered for landscape review." action={<label className="select-wrap"><span>YEAR</span><select value={year} onChange={(e) => { setError(""); setYear(Number(e.target.value)); }} aria-label="Hotspot year">{YEARS.map((y) => <option key={y}>{y}</option>)}</select><b>⌄</b></label>} />
    <Disclaimer />
    <section className="panel hotspot-panel"><div className="panel-head table-head"><div><div className="eyebrow">RANKED CELL-YEARS</div><h2>Highest priority · {year}</h2></div><Link className="text-link" href="/map">Open map <span>↗</span></Link></div>{loadedYear !== year ? <LoadingBlock label="Loading priority cells" /> : error ? <ErrorBlock message={error} /> : <div className="table-scroll"><table><thead><tr><th>RANK</th><th>H3 CELL ID</th><th>RELATIVE SCORE</th><th>RISK LEVEL</th><th>LEADING FACTORS</th></tr></thead><tbody>{cells.map((cell, i) => <tr key={cell.cell_id}><td className="rank-cell">{String(i + 1).padStart(2, "0")}</td><td className="mono-cell">{cell.cell_id}</td><td><div className="score-cell"><strong>{cell.risk_score.toFixed(3)}</strong><span><i style={{ width: `${cell.risk_score * 100}%`, background: RISK_COLORS[cell.risk_level] }} /></span></div></td><td><span className={`risk-badge ${cell.risk_level}`}><i />{cell.risk_level}</span></td><td><div className="factor-chips">{cell.top_factors.slice(0, 3).map((f) => <span key={f}>{f.replaceAll("_", " ")}</span>)}</div></td></tr>)}</tbody></table></div>}<div className="table-foot"><span>Showing {cells.length} cells · scores rank landscape priority</span><span>{year === 2023 ? "2023 export contains 119 record rows" : `${year} observed source year`}</span></div></section>
  </main>;
}
