import type { Metadata } from "next";
import { Geist } from "next/font/google";
import { AppShell } from "./components/AppShell";
import "maplibre-gl/dist/maplibre-gl.css";
import "./globals.css";

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
});

export const metadata: Metadata = {
  title: "Elephant Landscape Intelligence | HEC Priority Assessment",
  description: "Explainable, cell-level human–elephant conflict risk assessment for field verification planning in Assam.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return <html lang="en" className={geistSans.variable}><body className="font-sans"><AppShell>{children}</AppShell></body></html>;
}
