import type { ReactNode } from 'react';

interface PageHeaderProps {
  title: string;
  subtitle: string;
  modeTag?: 'HISTORICAL' | 'LIVE' | 'SIMULATED' | 'BENCHMARK';
  actions?: ReactNode;
}

export function PageHeader({ title, subtitle, modeTag, actions }: PageHeaderProps) {
  const badgeStyle =
    modeTag === 'LIVE'
      ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
      : modeTag === 'SIMULATED'
        ? 'bg-amber-50 text-amber-700 border-amber-200'
        : modeTag === 'BENCHMARK'
          ? 'bg-sky-50 text-sky-700 border-sky-200'
          : 'bg-slate-100 text-slate-700 border-slate-200';

  return (
    <div className="mb-6 flex flex-col gap-4 border-b border-slate-200 pb-5 sm:flex-row sm:items-center sm:justify-between">
      <div>
        <div className="flex flex-wrap items-center gap-3">
          <h1 className="font-display text-2xl font-bold tracking-tight text-slate-900">{title}</h1>
          {modeTag && (
            <span
              className={`inline-flex items-center whitespace-nowrap rounded-md border px-2.5 py-0.5 text-xs font-semibold uppercase tracking-wide ${badgeStyle}`}
            >
              {modeTag}
            </span>
          )}
        </div>
        <p className="mt-1 text-sm text-slate-600">{subtitle}</p>
      </div>
      {actions && <div className="flex flex-wrap items-center gap-2.5">{actions}</div>}
    </div>
  );
}
