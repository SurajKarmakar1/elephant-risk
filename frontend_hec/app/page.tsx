"use client";

import { useState } from "react";
import type { MapModel } from "../lib/api";
import OverviewSection from "./components/OverviewSection";
import MapSection from "./map/view";
import HotspotsSection from "./components/HotspotsSection";
import InsightsSection from "./components/InsightsSection";

/**
 * Single-page dashboard (Agent.md §6 Phase 5): everything lives on this one
 * route — no sidebar, no navbar. Each section keeps its own data logic
 * untouched; this file only composes them and adds in-page anchor links.
 * The risk map leads the page.
 */
export default function Home() {
  const [model, setModel] = useState<MapModel>("lgbm");
  return (
    <>
      <main className="mx-auto min-w-0 w-full max-w-6xl flex-1 px-4 py-7 md:px-10 md:py-9">
        <div id="map">
          <MapSection model={model} onModelChange={setModel} />
        </div>

        <div className="mt-11 scroll-mt-5" id="overview">
          <OverviewSection model={model} />
        </div>

        <div className="mt-11 scroll-mt-5" id="hotspots">
          <HotspotsSection model={model} />
        </div>

        <div className="mt-11 scroll-mt-5" id="insights">
          <InsightsSection model={model} />
        </div>
      </main>
    </>
  );
}
