import { useCallback, useEffect, useState } from 'react';
import { PageHeader } from '../components/PageHeader';
import { ensureArrayPayload, extractApiError, solarApi } from '../services/api';
import type { PredictionHistoryRow } from '../types/solar';

export function PredictionHistoryPage() {
  const [rows, setRows] = useState<PredictionHistoryRow[]>([]);
  const [modeFilter, setModeFilter] = useState('ALL');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadRows = useCallback(async (mode: string) => {
    setLoading(true);
    try {
      const list = await solarApi.getPredictionHistory(mode === 'ALL' ? undefined : mode, 200);
      setRows(ensureArrayPayload<PredictionHistoryRow>(list));
      setError(null);
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadRows(modeFilter);
  }, [modeFilter, loadRows]);

  return (
    <div>
      <PageHeader
        title="Prediction History Audit Log"
        subtitle="Filterable SQLite audit trail separating HISTORICAL, LIVE, and SIMULATED forecasts."
        actions={
          <div className="flex gap-2">
            {['ALL', 'HISTORICAL', 'LIVE', 'SIMULATED'].map((m) => (
              <button
                key={m}
                type="button"
                onClick={() => setModeFilter(m)}
                className={`whitespace-nowrap rounded-lg border px-3 py-1.5 text-xs font-semibold ${
                  modeFilter === m
                    ? 'border-[#0B1528] bg-[#0B1528] text-white'
                    : 'border-slate-300 bg-white text-slate-700 hover:bg-slate-50'
                }`}
              >
                {m}
              </button>
            ))}
          </div>
        }
      />

      {error && (
        <div className="mb-6 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">{error}</div>
      )}

      <div className="rounded-xl border border-slate-200 bg-white shadow-xs">
        {loading ? (
          <div className="p-8 text-center text-sm text-slate-500">Loading prediction history...</div>
        ) : rows.length === 0 ? (
          <div className="p-8 text-center text-sm text-slate-500">No logged forecasts for filter &ldquo;{modeFilter}&rdquo;.</div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-200 bg-slate-50 font-semibold uppercase text-slate-500">
                <tr>
                  <th className="px-4 py-3">Mode</th>
                  <th className="px-4 py-3">Source / Model</th>
                  <th className="px-4 py-3">Plant / Inverter</th>
                  <th className="px-4 py-3">Target Timestamp</th>
                  <th className="px-4 py-3">Predicted (kW)</th>
                  <th className="px-4 py-3">Actual (kW)</th>
                  <th className="px-4 py-3">Abs Error (kW)</th>
                  <th className="px-4 py-3">Alert</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200">
                {rows.map((r) => (
                  <tr key={r.id} className="hover:bg-slate-50">
                    <td className="px-4 py-2.5">
                      <span
                        className={`rounded px-2 py-0.5 text-[10px] font-bold ${
                          r.mode === 'LIVE'
                            ? 'bg-emerald-100 text-emerald-800'
                            : r.mode === 'SIMULATED'
                              ? 'bg-amber-100 text-amber-800'
                              : 'bg-slate-100 text-slate-800'
                        }`}
                      >
                        {r.mode}
                      </span>
                    </td>
                    <td className="px-4 py-2.5 font-medium text-slate-800">{r.source_label}</td>
                    <td className="px-4 py-2.5 text-slate-600">{r.plant_id || '—'} / {r.source_key || '—'}</td>
                    <td className="font-mono-num px-4 py-2.5">{r.target_timestamp}</td>
                    <td className="font-mono-num px-4 py-2.5 font-semibold text-slate-900">{r.predicted_power_kw}</td>
                    <td className="font-mono-num px-4 py-2.5">{r.actual_power_kw ?? '—'}</td>
                    <td className="font-mono-num px-4 py-2.5">{r.abs_error_kw ?? '—'}</td>
                    <td className="px-4 py-2.5">
                      {r.low_generation_alert ? (
                        <span className="rounded bg-amber-100 px-1.5 py-0.5 text-[10px] font-bold text-amber-800">LOW GEN</span>
                      ) : (
                        '—'
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
