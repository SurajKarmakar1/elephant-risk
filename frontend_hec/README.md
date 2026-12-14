# frontend_hec — single-page HEC risk dashboard

Next.js 16 (App Router, Turbopack + Tailwind 4) frontend for the elephant-risk
project. **One page only** (`app/page.tsx`) — no sidebar, no navbar; everything
is a section: Overview → Risk map → Priority cells → Model insights.

## Run

```powershell
# from the repo root — backend first, then frontend
.\run_backend.ps1      # FastAPI on http://localhost:8000
.\run_frontend.ps1     # Next.js on http://localhost:3000
```

## Layout

```text
app/page.tsx              # composes the four sections + footer
app/layout.tsx            # metadata + Geist font
app/globals.css           # Tailwind 4 entry + B&W theme (risk colors excepted)
app/components/
  AppShell.tsx            # PageHeading / Disclaimer / LoadingBlock / ErrorBlock
  OverviewSection.tsx     # stats cards + model snapshot (GET /risk-map, /insights)
  HotspotsSection.tsx     # top-100 table (GET /hotspots?year=&limit=100)
  InsightsSection.tsx     # Recharts global mean |SHAP| bars (GET /insights)
app/map/view.tsx          # the risk map (MapLibre GL, client-only)
lib/api.ts                # typed fetch helpers for the 7 §5 endpoints
lib/riskColors.ts         # GENERATED — mirrors ml/src/config.py, do not edit
public/maplibre-gl-worker.mjs   # vendored worker (see "Map notes")
public/offline-style.json       # offline basemap fallback (style spec v8)
```

`lib/riskColors.ts` is generated and drift-checked by
`python ml/src/gen_risk_colors.py --check` (guarded by
`backend/tests/test_risk_colors_contract.py`) — never edit it by hand.

## Map notes

- Basemap: OpenFreeMap `liberty` style (no API key), verified at
  implementation time. If it does not load, `public/offline-style.json`
  (single background layer) is used so risk/conflict GeoJSON still renders
  fully offline.
- **MapLibre worker:** the bundler rewrites maplibre's default worker URL to
  a path served as text/html, which breaks the map ("Worker failed to load").
  The fix is `setWorkerUrl("/maplibre-gl-worker.mjs")` + the vendored file in
  `public/` — keep both.
- Risk layer: fill by `risk_level` via the generated `RISK_FILL_MATCH`
  expression + a separate hex-outline line layer.
- Year changes call `source.setData()` only — the map is never rebuilt.
- Clicking a hexagon opens the cell panel with the score and SHAP factors.

## Styling

Black and white everywhere **except risk indicators**: risk-level badges,
the HIGH + CRITICAL badge/progress, map hexagon fills, legend swatches and
hotspot score bars keep their `RISK_COLORS` values.

## Framing rule (non-negotiable)

UI wording is always *risk score / risk level / priority* — never "prediction
of attack". Scores are relative rankings for field verification, not
calibrated probabilities, and never a live elephant location.
