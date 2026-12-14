"use client";

import { useEffect, useState } from "react";
import { api, errorMessage, type Hotspot, type MapModel } from "../../lib/api";
import { RISK_BADGE_CLASSES } from "../../lib/riskBadgeClasses";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "../../components/ui/table";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "../../components/ui/select";
import { ErrorBlock, LoadingBlock, PageHeading } from "./AppShell";

const YEARS = [2004, 2005, 2006, 2007, 2008, 2009, 2010, 2019, 2020, 2021, 2022, 2023];

const MODEL_LABELS: Record<MapModel, string> = { lgbm: "LightGBM", logistic_regression: "Logistic Regression", random_forest: "Random Forest" };

export default function HotspotsPage({ model }: { model: MapModel }) {
  const [year, setYear] = useState(2023);
  const [cells, setCells] = useState<Hotspot[]>([]);
  const [loadedYear, setLoadedYear] = useState<number | null>(null);
  const [loadedModel, setLoadedModel] = useState<MapModel | null>(null);
  const [factorScope, setFactorScope] = useState("cell_contribution");
  const [error, setError] = useState<{ model: MapModel; message: string } | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    api<{ year: number; model: MapModel; factor_scope: string; cells: Hotspot[] }>(`/hotspots?year=${year}&limit=100&model=${model}`, controller.signal)
      .then((result) => {
        setCells(result.cells);
        setFactorScope(result.factor_scope);
        setError(null);
        setLoadedYear(year);
        setLoadedModel(model);
      })
      .catch((cause: unknown) => {
        if (!controller.signal.aborted) {
          setError({ model, message: errorMessage(cause) });
          setLoadedYear(year);
          setLoadedModel(model);
        }
      });
    return () => controller.abort();
  }, [year, model]);

  return (
    <div>
      <PageHeading
        eyebrow="FIELD VERIFICATION QUEUE · TOP 100"
        title="Priority cells"
        action={
          <div className="flex h-9 items-center gap-2">
            <span className="text-xs tracking-widest text-neutral-500">YEAR</span>
            <Select
              value={String(year)}
              onValueChange={(value) => {
                if (value) {
                  setError(null);
                  setYear(Number(value));
                }
              }}
            >
              <SelectTrigger
                aria-label="Hotspot year"
                className="h-9 min-w-20 border-neutral-200 bg-white text-sm font-semibold text-neutral-700"
              >
                <SelectValue />
              </SelectTrigger>
              <SelectContent
                align="start"
                alignItemWithTrigger={false}
                className="border border-neutral-200 bg-white text-neutral-800 shadow-lg"
              >
                {YEARS.map((itemYear) => (
                  <SelectItem
                    className="text-neutral-800 focus:bg-neutral-100 focus:text-neutral-900"
                    key={itemYear}
                    value={String(itemYear)}
                  >
                    {itemYear}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
        }
      />

      <section className="overflow-hidden rounded-lg border border-neutral-200 bg-white shadow-sm">
        <div className="mb-3 flex items-center justify-between gap-3 px-5 pt-5">
          <div>
            <div className="text-xs font-bold tracking-[1.5px] text-neutral-500">RANKED CELL-YEARS</div>
            <h2 className="mt-1 text-2xl font-normal text-neutral-800">Highest priority · {MODEL_LABELS[model]} · {year}</h2>
          </div>
          <a className="whitespace-nowrap text-sm font-semibold text-neutral-600 hover:text-neutral-900" href="#map">
            Open map <span className="ml-1">↗</span>
          </a>
        </div>

        {loadedYear !== year || loadedModel !== model ? (
          <LoadingBlock label="Loading priority cells" />
        ) : error?.model === model ? (
          <ErrorBlock message={error.message} />
        ) : (
          <Table className="text-left whitespace-nowrap">
            <TableHeader className="bg-neutral-50">
              <TableRow className="hover:bg-transparent">
                <TableHead className="h-9 border-y border-neutral-200 px-3 text-xs font-bold tracking-widest text-neutral-400">RANK</TableHead>
                <TableHead className="h-9 border-y border-neutral-200 px-3 text-xs font-bold tracking-widest text-neutral-400">H3 CELL ID</TableHead>
                <TableHead className="h-9 border-y border-neutral-200 px-3 text-xs font-bold tracking-widest text-neutral-400">RELATIVE SCORE</TableHead>
                <TableHead className="h-9 border-y border-neutral-200 px-3 text-xs font-bold tracking-widest text-neutral-400">RISK LEVEL</TableHead>
                <TableHead className="h-9 border-y border-neutral-200 px-3 text-xs font-bold tracking-widest text-neutral-400">{factorScope === "global_feature_importance" ? "GLOBAL MODEL FEATURES" : "LEADING FACTORS"}</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {cells.map((cell, index) => (
                <TableRow className="border-b border-neutral-100 hover:bg-neutral-50" key={cell.cell_id}>
                  <TableCell className="h-11 w-14 border-b border-neutral-100 px-3 font-mono text-sm text-neutral-400">
                    {String(index + 1).padStart(2, "0")}
                  </TableCell>
                  <TableCell className="h-11 border-b border-neutral-100 px-3 font-mono text-sm text-neutral-700">
                    {cell.cell_id}
                  </TableCell>
                  <TableCell className="h-11 border-b border-neutral-100 px-3 text-sm text-neutral-600">
                    <div className="flex items-center gap-2">
                      <strong className="w-12 font-mono text-base text-neutral-800">{cell.risk_score.toFixed(3)}</strong>
                    </div>
                  </TableCell>
                  <TableCell className="h-11 border-b border-neutral-100 px-3">
                    <span className={`inline-flex items-center gap-1 rounded px-2 py-1 text-xs capitalize ${RISK_BADGE_CLASSES[cell.risk_level]}`}>
                      <i className="h-1 w-1 rounded-full bg-current" />
                      {cell.risk_level}
                    </span>
                  </TableCell>
                  <TableCell className="h-11 border-b border-neutral-100 px-3">
                    <div className="flex gap-1">
                      {cell.top_factors.slice(0, 3).map((factor) => (
                        <span className="rounded bg-neutral-100 px-1.5 py-1 text-sm capitalize text-neutral-500" key={factor}>
                          {factor.replaceAll("_", " ")}
                        </span>
                      ))}
                    </div>
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        )}

        <div className="flex justify-between gap-3 border-t border-neutral-200 bg-neutral-50 px-4 py-2.5 text-xs text-neutral-500">
          <span>Showing {cells.length} cells · {factorScope === "global_feature_importance" ? "factors summarize the selected model" : "leading factors are cell-specific"}</span>
          <span>{year === 2023 ? "2023 export contains 119 record rows" : `${year} observed source year`}</span>
        </div>
      </section>
    </div>
  );
}
