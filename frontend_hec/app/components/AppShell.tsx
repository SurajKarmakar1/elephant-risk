"use client";

/** Shared building blocks for the single-page dashboard (no sidebar/navbar). */

export function PageHeading({ eyebrow, title, description, action }: { eyebrow: string; title: string; description: string; action?: React.ReactNode }) {
  return <div className="page-heading"><div><div className="eyebrow">{eyebrow}</div><h1>{title}</h1><p>{description}</p></div>{action && <div className="heading-action">{action}</div>}</div>;
}

export function Disclaimer() {
  return <div className="disclaimer"><span className="disclaimer-icon">i</span><p><strong>Decision support, not an alert.</strong> Scores show relative landscape priority for field verification. They are not calibrated probabilities, predictions of attacks, or live elephant locations.</p></div>;
}

export function LoadingBlock({ label = "Loading landscape data" }: { label?: string }) { return <div className="loading-block"><span className="spinner" /><span>{label}</span></div>; }
export function ErrorBlock({ message }: { message: string }) { return <div className="error-block"><strong>Data connection unavailable</strong><p>{message}</p><small>Start the FastAPI service with <code>run_backend.ps1</code>.</small></div>; }
