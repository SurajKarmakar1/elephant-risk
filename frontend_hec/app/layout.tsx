import type { Metadata } from "next";
import { AppShell } from "./components/AppShell";
import "maplibre-gl/dist/maplibre-gl.css";
import "./globals.css";

export const metadata: Metadata = {
  title: "Elephant Landscape Intelligence | HEC Priority Assessment",
  description: "Explainable, cell-level human–elephant conflict risk assessment for field verification planning in Assam.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return <html lang="en"><body><AppShell>{children}</AppShell></body></html>;
}
