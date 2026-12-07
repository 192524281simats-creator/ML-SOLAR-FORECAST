import { useEffect, useState } from 'react';
import { Clock } from 'lucide-react';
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
import { ensureArrayPayload, extractApiError, solarApi } from '../services/api';
import type { DatasetRecord, HistoricalForecastResponse, ModelRunRecord } from '../types/solar';

export function HistoricalForecastingPage() {
  const [models, setModels] = useState<ModelRunRecord[]>([]);
  const [datasets, setDatasets] = useState<DatasetRecord[]>([]);
  const [modelId, setModelId] = useState<number | ''>('');
  const [datasetId, setDatasetId] = useState<number | ''>('');
  const [horizonSteps, setHorizonSteps] = useState(24);
  const [thresholdKw, setThresholdKw] = useState(20);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<HistoricalForecastResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    Promise.all([solarApi.getModelsHistory(), solarApi.listDatasets()])
      .then(([mList, dList]) => {
        const completed = ensureArrayPayload<ModelRunRecord>(mList).filter((m) => m.status === 'completed');
        const dsArr = ensureArrayPayload<DatasetRecord>(dList);
        setModels(completed);
        setDatasets(dsArr);
        const active = completed.find((m) => m.is_active) ?? completed[0];
        if (active) setModelId(active.id);
        if (dsArr[0]) setDatasetId(dsArr[0].id);
      })
      .catch((err) => setError(extractApiError(err)));
  }, []);

  const handleForecast = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const res = await solarApi.runHistoricalForecast({
        model_id: typeof modelId === 'number' ? modelId : null,
        dataset_id: typeof datasetId === 'number' ? datasetId : null,
        horizon_steps: horizonSteps,
        low_generation_threshold_kw: thresholdKw,
      });
      setResult(res);
    } catch (err) {
      setError(extractApiError(err, 'Historical forecast failed'));
    } finally {
      setBusy(false);
    }
  };

  const predictions = ensureArrayPayload(result?.predictions);

  return (
    <div>
      <PageHeader
        title="Historical Multi-Step Forecasting"
        subtitle="Generate horizon forecasts on unseen historical sequences and compare predicted AC power against recorded plant output."
        modeTag="HISTORICAL"
      />

      {error && (
        <div className="mb-6 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">{error}</div>
      )}

      <form onSubmit={handleForecast} className="mb-6 rounded-xl border border-slate-200 bg-white p-6 shadow-xs">
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <div>
            <label className="block text-xs font-semibold text-slate-700">Trained Model</label>
            <select
              value={modelId}
              onChange={(e) => setModelId(e.target.value ? Number(e.target.value) : '')}
              className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
            >
              {models.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.architecture} (#{m.id}) {m.is_active ? '★' : ''}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="block text-xs font-semibold text-slate-700">Dataset</label>
            <select
              value={datasetId}
              onChange={(e) => setDatasetId(e.target.value ? Number(e.target.value) : '')}
              className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
            >
              {datasets.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.name} (#{d.id})
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="block text-xs font-semibold text-slate-700">Horizon Steps (15-min intervals)</label>
            <input
              type="number"
              min={1}
              max={192}
              value={horizonSteps}
              onChange={(e) => setHorizonSteps(Number(e.target.value))}
              className="font-mono-num mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
            />
          </div>
          <div>
            <label className="block text-xs font-semibold text-slate-700">Low-Generation Alert (kW)</label>
            <input
              type="number"
              min={0}
              value={thresholdKw}
              onChange={(e) => setThresholdKw(Number(e.target.value))}
              className="font-mono-num mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
            />
          </div>
        </div>

        <div className="mt-4 flex justify-end border-t border-slate-100 pt-4">
          <button
            type="submit"
            disabled={busy || models.length === 0}
            className="inline-flex items-center gap-2 whitespace-nowrap rounded-lg bg-[#0B1528] px-5 py-2 text-sm font-semibold text-white hover:bg-slate-800 disabled:opacity-50"
          >
            <Clock className="h-4 w-4" />
            <span>{busy ? 'Forecasting...' : 'Generate Historical Forecast'}</span>
          </button>
        </div>
      </form>

      {result && (
        <div className="space-y-6">
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <div className="rounded-xl border border-slate-200 bg-white p-5">
              <div className="text-xs font-semibold uppercase text-slate-500">Peak Predicted</div>
              <div className="font-mono-num mt-2 text-2xl font-bold text-slate-900">{result.peak_predicted_kw} kW</div>
            </div>
            <div className="rounded-xl border border-slate-200 bg-white p-5">
              <div className="text-xs font-semibold uppercase text-slate-500">Horizon Energy</div>
              <div className="font-mono-num mt-2 text-2xl font-bold text-slate-900">{result.total_predicted_energy_kwh} kWh</div>
            </div>
            <div className="rounded-xl border border-slate-200 bg-white p-5">
              <div className="text-xs font-semibold uppercase text-slate-500">Horizon MAE</div>
              <div className="font-mono-num mt-2 text-2xl font-bold text-sky-700">
                {result.horizon_mae_kw !== null ? `${result.horizon_mae_kw} kW` : 'Future Horizon'}
              </div>
            </div>
            <div className="rounded-xl border border-slate-200 bg-white p-5">
              <div className="text-xs font-semibold uppercase text-slate-500">Low-Gen Alerts</div>
              <div className="font-mono-num mt-2 text-2xl font-bold text-amber-600">{result.low_generation_alert_count}</div>
            </div>
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-xs">
            <h3 className="font-display mb-4 text-sm font-bold text-slate-900">
              {result.architecture} &mdash; Multi-Step Forecast ({result.horizon_steps} steps)
            </h3>
            <div className="h-80">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={predictions}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="timestamp" tick={{ fontSize: 10 }} />
                  <YAxis tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend />
                  <Line type="monotone" dataKey="actual_power_kw" name="Actual Power (kW)" stroke="#0B1528" strokeWidth={2} />
                  <Line type="monotone" dataKey="predicted_power_kw" name="Forecasted Power (kW)" stroke="#0EA5E9" strokeWidth={2} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
