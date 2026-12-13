"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const links = [
  { href: "/", label: "Overview", icon: "◫" },
  { href: "/map", label: "Risk map", icon: "⌖" },
  { href: "/hotspots", label: "Priority cells", icon: "↗" },
  { href: "/insights", label: "Model insights", icon: "⌁" },
];

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  return <div className="app-frame">
    <aside className="sidebar">
      <Link href="/" className="brand"><span className="brand-mark">E</span><span><strong>ELEPHANT</strong><small>LANDSCAPE INTELLIGENCE</small></span></Link>
      <div className="nav-caption">WORKSPACE</div>
      <nav aria-label="Main navigation">{links.map((link) => <Link key={link.href} href={link.href} className={`nav-link ${pathname === link.href ? "active" : ""}`}><span className="nav-icon">{link.icon}</span>{link.label}{pathname === link.href && <span className="nav-dot" />}</Link>)}</nav>
      <div className="sidebar-bottom"><div className="status-line"><span className="status-pip" /> Local model online</div><p>Human–elephant conflict<br />priority assessment</p><small>ASSAM · INDIA</small></div>
    </aside>
    <div className="main-column"><header className="topbar"><div className="crumb"><span>FIELD INTELLIGENCE</span><i>/</i><strong>{links.find((x) => x.href === pathname)?.label ?? "Dashboard"}</strong></div><div className="topbar-right"><span className="live-indicator" /><span>LOCAL DATASET</span><div className="avatar">HE</div></div></header>{children}<footer className="site-footer"><span>HEC LANDSCAPE PRIORITY · KAZIRANGA-INFLUENCED REGION</span><span>For field verification planning</span></footer></div>
  </div>;
}

export function PageHeading({ eyebrow, title, description, action }: { eyebrow: string; title: string; description: string; action?: React.ReactNode }) {
  return <div className="page-heading"><div><div className="eyebrow">{eyebrow}</div><h1>{title}</h1><p>{description}</p></div>{action && <div className="heading-action">{action}</div>}</div>;
}

export function Disclaimer() {
  return <div className="disclaimer"><span className="disclaimer-icon">i</span><p><strong>Decision support, not an alert.</strong> Scores show relative landscape priority for field verification. They are not calibrated probabilities, predictions of attacks, or live elephant locations.</p></div>;
}

export function LoadingBlock({ label = "Loading landscape data" }: { label?: string }) { return <div className="loading-block"><span className="spinner" /><span>{label}</span></div>; }
export function ErrorBlock({ message }: { message: string }) { return <div className="error-block"><strong>Data connection unavailable</strong><p>{message}</p><small>Start the FastAPI service with <code>run_backend.ps1</code>.</small></div>; }
