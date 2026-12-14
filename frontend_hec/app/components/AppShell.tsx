"use client";

/** Shared building blocks for the single-page dashboard (no sidebar/navbar). */

export function PageHeading({ eyebrow, title, description, action }: { eyebrow: string; title: string; description?: string; action?: React.ReactNode }) {
  return <div className="mb-6 flex flex-col items-start justify-between gap-4 sm:flex-row sm:items-end"><div><div className="mb-2 text-xs font-bold tracking-[1.5px] text-neutral-500">{eyebrow}</div><h1 className="m-0 text-3xl font-normal leading-tight tracking-tight text-neutral-800">{title}</h1>{description && <p className="mt-2 max-w-xl text-sm leading-relaxed text-neutral-500">{description}</p>}</div>{action && <div className="shrink-0">{action}</div>}</div>;
}

export function LoadingBlock({ label = "Loading landscape data" }: { label?: string }) { return <div className="flex min-h-28 items-center justify-center gap-2 text-sm text-neutral-500"><span className="h-3.5 w-3.5 animate-spin rounded-full border-2 border-neutral-200 border-t-neutral-600" /><span>{label}</span></div>; }
export function ErrorBlock({ message }: { message: string }) { return <div className="my-4 rounded-md border border-neutral-200 bg-neutral-50 p-4 text-neutral-600"><strong className="text-base font-semibold text-neutral-700">Data connection unavailable</strong><p className="my-2 text-sm">{message}</p><small className="text-xs text-neutral-500">Start the FastAPI service with <code className="bg-neutral-200 px-1">run_backend.ps1</code>.</small></div>; }
