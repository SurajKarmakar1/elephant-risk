import { Disclaimer } from "./components/AppShell";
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
  return (
    <>
      <main className="page-content">
        <Disclaimer />

        <div id="map">
          <MapSection />
        </div>

        <div className="section-block" id="overview">
          <OverviewSection />
        </div>

        <div className="section-block" id="hotspots">
          <HotspotsSection />
        </div>

        <div className="section-block" id="insights">
          <InsightsSection />
        </div>
      </main>
      <footer className="site-footer">
        <span>HEC LANDSCAPE PRIORITY · KAZIRANGA-INFLUENCED REGION</span>
        <span>For field verification planning</span>
      </footer>
    </>
  );
}
