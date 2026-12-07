import { useEffect, useState } from 'react';
import {
  Bar,
  BarChart,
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
import { ensureArrayPayload, extractApiError, solarApi } from '../services/api';
import type { ModelRunRecord } from '../types/solar';

export function ModelEvaluationPage() {
  const [models, setModels] = useState<ModelRunRecord[]>([]);
  const [selectedId, setSelectedId] = useState<number | ''>('');
  const [selectedModel, setSelectedModel] = useState<ModelRunRecord | null>(null);
  const [liveMetrics, setLiveMetrics] = useState<{ count: number; mae: number | null; rmse: number | null; r2: number | null }>({
    count: 0,
    mae: null,
    rmse: null,
    r2: null,
  });
  const [error, setError] = useState<string | null>(null);

  const loadOverview = async (modelId?: number) => {
    try {
      const res = await solarApi.getEvaluationOverview(modelId);
      setModels(ensureArrayPayload<ModelRunRecord>(res.available_models));
      setSelectedModel(res.selected_model);
      if (res.selected_model && !modelId) {
        setSelectedId(res.selected_model.id);
      }
      setLiveMetrics(res.live_metrics);
      setError(null);
    } catch (err) {
      setError(extractApiError(err, 'Failed to load model evaluation'));
    }
  };

  useEffect(() => {
    loadOverview();
  }, []);

  const handleModelChange = (idStr: string) => {
    const id = idStr ? Number(idStr) : undefined;
    setSelectedId(id ?? '');
    if (id) loadOverview(id);
  };

  const ev = selectedModel?.evaluation;
  const samples = ensureArrayPayload(ev?.samples);
  const errDist = ensureArrayPayload(ev?.error_distribution);

  return (
    <div>
      <PageHeader
        title="Model Evaluation & Accuracy Diagnostics"
        subtitle="Train, validation, unseen test split metrics, safe zero-excluded MAPE, residual error distribution, and reconciled live performance."
        actions={
          <select
            value={selectedId}
            onChange={(e) => handleModelChange(e.target.value)}
            className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm"
          >
            {models.length === 0 && <option value="">No completed models</option>}
            {models.map((m) => (
              <option key={m.id} value={m.id}>
                {m.architecture} (#{m.id}) {m.is_active ? '★ Active' : ''}
              </option>
            ))}
          </select>
        }
      />

      {error && (
        <div className="mb-6 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">{error}</div>
      )}

      {!ev ? (
        <div className="rounded-xl border border-slate-200 bg-white p-8 text-center text-sm text-slate-500">
          Train at least one model to inspect real evaluation metrics.
        </div>
      ) : (
        <div className="space-y-6">
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <div className="rounded-xl border border-slate-200 bg-white p-5">
              <div className="text-xs font-semibold uppercase text-slate-500">Test MAE</div>
              <div className="font-mono-num mt-2 text-2xl font-bold text-slate-900">{ev.test_mae} kW</div>
              <div className="font-mono-num text-xs text-slate-500">Train {ev.train_mae} &bull; Val {ev.val_mae}</div>
            </div>
            <div className="rounded-xl border border-slate-200 bg-white p-5">
              <div className="text-xs font-semibold uppercase text-slate-500">Test RMSE</div>
              <div className="font-mono-num mt-2 text-2xl font-bold text-slate-900">{ev.test_rmse} kW</div>
              <div className="font-mono-num text-xs text-slate-500">Train {ev.train_rmse} &bull; Val {ev.val_rmse}</div>
            </div>
            <div className="rounded-xl border border-slate-200 bg-white p-5">
              <div className="text-xs font-semibold uppercase text-slate-500">R² &amp; R² Score (%)</div>
              <div className="font-mono-num mt-2 text-2xl font-bold text-emerald-700">
                {ev.test_r2} ({ev.r2_score_pct ?? (ev.test_r2 * 100).toFixed(2)}%)
              </div>
              <div className="font-mono-num text-xs text-slate-500">Val R²: {ev.val_r2}</div>
            </div>
            <div className="rounded-xl border border-slate-200 bg-white p-5">
              <div className="text-xs font-semibold uppercase text-slate-500">Safe MAPE (Zero-Excluded)</div>
              <div className="font-mono-num mt-2 text-2xl font-bold text-slate-900">
                {ev.test_mape !== null ? `${ev.test_mape}%` : 'N/A'}
              </div>
              <div className="font-mono-num text-xs text-slate-500">
                Evaluated {ev.mape_evaluated_count} pts ({ev.mape_excluded_zero_count} nighttime zeros excluded)
              </div>
            </div>
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
            <h3 className="font-display mb-1 text-sm font-bold text-slate-900">Reconciled Live &amp; Simulated Telemetry Accuracy</h3>
            <p className="mb-3 text-xs text-slate-500">
              Computed across {liveMetrics.count} live forecasts where ground-truth AC power arrived at the target timestamp.
            </p>
            <div className="font-mono-num grid grid-cols-3 gap-4 text-sm">
              <div className="rounded-lg bg-slate-50 p-3">
                <span className="text-xs text-slate-500">Live MAE:</span> <strong>{liveMetrics.mae ?? '—'} kW</strong>
              </div>
              <div className="rounded-lg bg-slate-50 p-3">
                <span className="text-xs text-slate-500">Live RMSE:</span> <strong>{liveMetrics.rmse ?? '—'} kW</strong>
              </div>
              <div className="rounded-lg bg-slate-50 p-3">
                <span className="text-xs text-slate-500">Live R²:</span> <strong>{liveMetrics.r2 ?? '—'}</strong>
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
              <h3 className="font-display mb-4 text-sm font-bold text-slate-900">Test Set Actual vs Predicted (kW)</h3>
              <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={samples}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="timestamp" hide />
                    <YAxis tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Legend />
                    <Line type="monotone" dataKey="actual_kw" name="Actual (kW)" stroke="#0B1528" strokeWidth={2} dot={false} />
                    <Line type="monotone" dataKey="predicted_kw" name="Predicted (kW)" stroke="#0EA5E9" strokeWidth={2} dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
              <h3 className="font-display mb-4 text-sm font-bold text-slate-900">Residual Error Histogram (Predicted - Actual)</h3>
              <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={errDist}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="bin_mid" tick={{ fontSize: 11 }} />
                    <YAxis tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Bar dataKey="count" name="Sample Count" fill="#10B981" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
