import { useCallback, useEffect, useState } from 'react';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { PageHeader } from '../components/PageHeader';
import { useLiveSocket } from '../hooks/useLiveSocket';
import { ensureArrayPayload, extractApiError, solarApi } from '../services/api';
import type { ModelRunRecord, RealtimeStatusPayload } from '../types/solar';

export function LiveForecastingPage() {
  const [status, setStatus] = useState<RealtimeStatusPayload | null>(null);
  const [models, setModels] = useState<ModelRunRecord[]>([]);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      const [st, hist] = await Promise.all([solarApi.getRealtimeStatus(), solarApi.getModelsHistory()]);
      setStatus(st);
      setModels(ensureArrayPayload<ModelRunRecord>(hist).filter((m) => m.status === 'completed'));
      setError(null);
    } catch (err) {
      setError(extractApiError(err, 'Failed to load live forecast stream'));
    }
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);

  useLiveSocket(refresh);

  const handleModelChange = async (id: number) => {
    try {
      await solarApi.selectActiveModel(id);
      await refresh();
    } catch (err) {
      setError(extractApiError(err));
    }
  };

  const recentPreds = [...ensureArrayPayload<RealtimeStatusPayload['recent_predictions'][number]>(status?.recent_predictions)].reverse();
  const activeModel = status?.active_model;

  return (
    <div>
      <PageHeader
        title="Live Streaming Solar Forecast"
        subtitle="Real-time WebSocket chart tracking predicted vs reconciled actual solar power across active inference streams."
        modeTag={status?.simulation_running ? 'SIMULATED' : 'LIVE'}
        actions={
          <select
            value={activeModel?.id ?? ''}
            onChange={(e) => e.target.value && handleModelChange(Number(e.target.value))}
            disabled={models.length === 0}
            className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm"
          >
            {models.length === 0 && <option value="">No trained model active</option>}
            {models.map((m) => (
              <option key={m.id} value={m.id}>
                {m.architecture} (#{m.id}) {m.is_active ? '★' : ''}
              </option>
            ))}
          </select>
        }
      />

      {error && (
        <div className="mb-6 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">{error}</div>
      )}

      <div className="mb-6 grid grid-cols-1 gap-4 sm:grid-cols-3">
        <div className="rounded-xl border border-slate-200 bg-white p-5">
          <div className="text-xs font-semibold uppercase text-slate-500">Active Inference Engine</div>
          <div className="mt-2 text-base font-bold text-slate-900">
            {activeModel?.architecture ?? 'None'}
          </div>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-5">
          <div className="text-xs font-semibold uppercase text-slate-500">Latest Forecast</div>
          <div className="font-mono-num mt-2 text-2xl font-bold text-sky-700">
            {recentPreds.length > 0 ? `${recentPreds[recentPreds.length - 1].predicted_power_kw} kW` : '—'}
          </div>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-5">
          <div className="text-xs font-semibold uppercase text-slate-500">Reconciled Live MAE</div>
          <div className="font-mono-num mt-2 text-2xl font-bold text-emerald-700">
            {status?.live_metrics?.mae !== null && status?.live_metrics?.mae !== undefined
              ? `${status.live_metrics.mae} kW`
              : 'Pending Actuals'}
          </div>
        </div>
      </div>

      <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-xs">
        <h3 className="font-display mb-4 text-sm font-bold text-slate-900">
          Streaming Predicted vs Actual Solar Power (kW)
        </h3>
        {recentPreds.length === 0 ? (
          <div className="py-12 text-center text-sm text-slate-500">
            No live forecasts yet. Ingest sensor telemetry or start a stream in Real-Time Monitoring.
          </div>
        ) : (
          <div className="h-80">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={recentPreds}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="target_timestamp" tick={{ fontSize: 10 }} />
                <YAxis tick={{ fontSize: 11 }} />
                <Tooltip />
                <Legend />
                <Line type="monotone" dataKey="predicted_power_kw" name="Predicted (kW)" stroke="#0EA5E9" strokeWidth={2.5} />
                <Line type="monotone" dataKey="actual_power_kw" name="Actual Reconciled (kW)" stroke="#0B1528" strokeWidth={2} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        )}
      </div>
    </div>
  );
}
