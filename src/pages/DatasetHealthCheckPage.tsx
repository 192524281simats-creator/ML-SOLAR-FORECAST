import { useEffect, useState } from 'react';
import { AlertTriangle, CheckCircle2, HeartPulse } from 'lucide-react';
import { PageHeader } from '../components/PageHeader';
import { ensureArrayPayload, extractApiError, solarApi } from '../services/api';
import type { DatasetRecord, HealthCheckReport } from '../types/solar';

export function DatasetHealthCheckPage() {
  const [datasets, setDatasets] = useState<DatasetRecord[]>([]);
  const [selectedId, setSelectedId] = useState<number | ''>('');
  const [report, setReport] = useState<HealthCheckReport | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    solarApi
      .listDatasets()
      .then((list) => {
        const arr = ensureArrayPayload<DatasetRecord>(list);
        setDatasets(arr);
        if (arr.length > 0) setSelectedId(arr[0].id);
      })
      .catch((err) => setError(extractApiError(err, 'Failed to load datasets')));
  }, []);

  const runCheck = async (id: number) => {
    setLoading(true);
    setError(null);
    try {
      const res = await solarApi.getHealthCheck(id);
      setReport(res);
    } catch (err) {
      setError(extractApiError(err, 'Health check failed'));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (typeof selectedId === 'number') {
      runCheck(selectedId);
    }
  }, [selectedId]);

  const checks = ensureArrayPayload<{ check: string; status: string; detail: string }>(report?.checks);
  const detectedCols = ensureArrayPayload<string>(report?.detected_columns);
  const recs = ensureArrayPayload<string>(report?.recommendations);
  const missingEntries = Object.entries(report?.missing_values ?? {});
  const outlierEntries = Object.entries(report?.outlier_summary ?? {});

  return (
    <div>
      <PageHeader
        title="Dataset Health Check & Schema Audit"
        subtitle="Inspect chronological timestamps, duplicates, negative nighttime readings, outliers, and real available features."
        modeTag="HISTORICAL"
        actions={
          <div className="flex items-center gap-2">
            <select
              value={selectedId}
              onChange={(e) => setSelectedId(e.target.value ? Number(e.target.value) : '')}
              className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm"
            >
              {datasets.length === 0 && <option value="">No datasets</option>}
              {datasets.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.name} (#{d.id})
                </option>
              ))}
            </select>
            {typeof selectedId === 'number' && (
              <button
                type="button"
                onClick={() => runCheck(selectedId)}
                disabled={loading}
                className="inline-flex items-center gap-2 whitespace-nowrap rounded-lg bg-[#0B1528] px-4 py-2 text-sm font-semibold text-white hover:bg-slate-800"
              >
                <HeartPulse className="h-4 w-4" />
                <span>{loading ? 'Auditing...' : 'Re-Run Audit'}</span>
              </button>
            )}
          </div>
        }
      />

      {error && (
        <div className="mb-6 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">{error}</div>
      )}

      {report ? (
        <div className="space-y-6">
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <div className="rounded-xl border border-slate-200 bg-white p-5">
              <div className="text-xs font-semibold uppercase text-slate-500">Overall Status</div>
              <div className="mt-2 text-xl font-bold text-slate-900">{report.overall_status}</div>
              <div className="text-xs text-slate-500">{report.plant_ids.join(', ')} &bull; {report.inverter_count} inverters</div>
            </div>
            <div className="rounded-xl border border-slate-200 bg-white p-5">
              <div className="text-xs font-semibold uppercase text-slate-500">Total Records</div>
              <div className="font-mono-num mt-2 text-2xl font-bold text-slate-900">{report.total_records.toLocaleString()}</div>
              <div className="text-xs text-slate-500">Interval: ~{report.sampling_interval_minutes ?? 15} min</div>
            </div>
            <div className="rounded-xl border border-slate-200 bg-white p-5">
              <div className="text-xs font-semibold uppercase text-slate-500">Duplicate Timestamps</div>
              <div className="font-mono-num mt-2 text-2xl font-bold text-slate-900">{report.duplicate_timestamps}</div>
              <div className="text-xs text-slate-500">Guarded against M2M join</div>
            </div>
            <div className="rounded-xl border border-slate-200 bg-white p-5">
              <div className="text-xs font-semibold uppercase text-slate-500">Negative Power Rows</div>
              <div className="font-mono-num mt-2 text-2xl font-bold text-slate-900">{report.negative_power_count}</div>
              <div className="text-xs text-slate-500">Clipped at 0.0 kW if present</div>
            </div>
          </div>

          <div className="rounded-xl border border-amber-200 bg-amber-50 px-5 py-3 text-xs font-medium text-amber-900">
            {report.unsupported_columns_note}
          </div>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <div className="rounded-xl border border-slate-200 bg-white p-6">
              <h3 className="font-display text-sm font-bold text-slate-900">Validation Checks</h3>
              <div className="mt-4 space-y-3">
                {checks.map((c, idx) => (
                  <div key={idx} className="flex items-start gap-3 rounded-lg border border-slate-100 bg-slate-50 p-3">
                    {c.status === 'PASS' ? (
                      <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" />
                    ) : (
                      <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
                    )}
                    <div>
                      <div className="text-sm font-semibold text-slate-900">{c.check}</div>
                      <div className="text-xs text-slate-600">{c.detail}</div>
                    </div>
                  </div>
                ))}
              </div>
              <div className="mt-4 border-t border-slate-100 pt-3">
                <div className="text-xs font-semibold uppercase text-slate-500">Recommendations</div>
                <ul className="mt-2 list-disc space-y-1 pl-4 text-xs text-slate-700">
                  {recs.map((r, i) => (
                    <li key={i}>{r}</li>
                  ))}
                </ul>
              </div>
            </div>

            <div className="rounded-xl border border-slate-200 bg-white p-6">
              <h3 className="font-display text-sm font-bold text-slate-900">Detected Columns &amp; Missing Values</h3>
              <div className="mt-3 flex flex-wrap gap-1.5">
                {detectedCols.map((col) => (
                  <span key={col} className="font-mono-num rounded border border-slate-200 bg-slate-100 px-2 py-0.5 text-xs text-slate-700">
                    {col}
                  </span>
                ))}
              </div>
              <div className="mt-4 grid grid-cols-2 gap-2 text-xs">
                {missingEntries.map(([col, cnt]) => (
                  <div key={col} className="flex items-center justify-between rounded border border-slate-100 px-3 py-1.5">
                    <span className="font-mono-num text-slate-700">{col}</span>
                    <span className="font-mono-num font-semibold text-slate-900">{cnt} missing</span>
                  </div>
                ))}
              </div>
              {outlierEntries.length > 0 && (
                <div className="mt-4 border-t border-slate-100 pt-3">
                  <div className="text-xs font-semibold uppercase text-slate-500">IQR Outlier Inspection (3&times;IQR)</div>
                  <div className="mt-2 space-y-1.5 text-xs">
                    {outlierEntries.map(([col, stats]) => (
                      <div key={col} className="flex items-center justify-between rounded bg-slate-50 px-3 py-1.5">
                        <span className="font-mono-num font-medium">{col}</span>
                        <span className="font-mono-num text-slate-600">
                          {stats.count} outliers (min {stats.min}, max {stats.max})
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>
      ) : (
        <div className="rounded-xl border border-slate-200 bg-white p-8 text-center text-sm text-slate-500">
          {loading ? 'Running dataset health check...' : 'Upload or select a dataset to run the schema and quality audit.'}
        </div>
      )}
    </div>
  );
}
