import { useEffect, useState } from 'react';
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { PageHeader } from '../components/PageHeader';
import { ensureArrayPayload, extractApiError, solarApi } from '../services/api';
import type { DatasetRecord } from '../types/solar';

export function HistoricalAnalyticsPage() {
  const [datasets, setDatasets] = useState<DatasetRecord[]>([]);
  const [datasetId, setDatasetId] = useState<number | ''>('');
  const [analytics, setAnalytics] = useState<any>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    solarApi
      .listDatasets()
      .then((list) => {
        const arr = ensureArrayPayload<DatasetRecord>(list);
        setDatasets(arr);
        if (arr.length > 0) setDatasetId(arr[0].id);
      })
      .catch((err) => setError(extractApiError(err)));
  }, []);

  useEffect(() => {
    if (typeof datasetId !== 'number') return;
    setLoading(true);
    solarApi
      .getDatasetAnalytics(datasetId)
      .then((res) => {
        setAnalytics(res);
        setError(null);
      })
      .catch((err) => setError(extractApiError(err)))
      .finally(() => setLoading(false));
  }, [datasetId]);

  const plantComp = ensureArrayPayload<any>(analytics?.plant_comparison);
  const hourly = ensureArrayPayload<any>(analytics?.hourly_profile);
  const series = ensureArrayPayload<any>(analytics?.time_series_sample);
  const alerts = ensureArrayPayload<any>(analytics?.low_generation_alerts);

  return (
    <div>
      <PageHeader
        title="Historical Solar & Weather Analytics"
        subtitle="Explore diurnal irradiance profiles, plant AC power output, module temperatures, and daytime low-generation events."
        modeTag="HISTORICAL"
        actions={
          <select
            value={datasetId}
            onChange={(e) => setDatasetId(e.target.value ? Number(e.target.value) : '')}
            className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm"
          >
            {datasets.map((d) => (
              <option key={d.id} value={d.id}>
                {d.name} (#{d.id})
              </option>
            ))}
          </select>
        }
      />

      {error && (
        <div className="mb-6 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">{error}</div>
      )}

      {loading && <div className="p-8 text-center text-sm text-slate-500">Computing historical analytics...</div>}

      {!loading && analytics && (
        <div className="space-y-6">
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {plantComp.map((p) => (
              <div key={p.plant} className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
                <div className="text-xs font-semibold uppercase text-slate-500">{p.plant}</div>
                <div className="font-mono-num mt-2 text-2xl font-bold text-slate-900">Peak {p.peak_ac_kw} kW</div>
                <div className="font-mono-num mt-1 text-xs text-slate-600">
                  Avg Power: {p.avg_ac_kw} kW &bull; Avg Irrad: {p.avg_irradiation} &bull; {p.records.toLocaleString()} rows
                </div>
              </div>
            ))}
          </div>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
              <h3 className="font-display mb-4 text-sm font-bold text-slate-900">Average Hourly Diurnal Profile (AC Power kW)</h3>
              <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={hourly}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="HOUR" tick={{ fontSize: 11 }} />
                    <YAxis tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Legend />
                    <Bar dataKey="AC_POWER_KW" name="Avg AC Power (kW)" fill="#0EA5E9" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
              <h3 className="font-display mb-4 text-sm font-bold text-slate-900">Sampled Chronological Solar Generation</h3>
              <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={series}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="DATE_TIME" hide />
                    <YAxis tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Legend />
                    <Area type="monotone" dataKey="AC_POWER_KW" name="AC Power (kW)" stroke="#0B1528" fill="#BAE6FD" />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
            <h3 className="font-display mb-3 text-sm font-bold text-slate-900">
              Daytime Low-Generation Events (08:00–16:00, {alerts.length} shown)
            </h3>
            {alerts.length === 0 ? (
              <p className="text-xs text-slate-500">No daytime low-generation anomalies found below threshold.</p>
            ) : (
              <div className="max-h-60 overflow-y-auto">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-slate-200 bg-slate-50 text-slate-500">
                    <tr>
                      <th className="px-3 py-2">Timestamp</th>
                      <th className="px-3 py-2">Plant</th>
                      <th className="px-3 py-2">AC Power (kW)</th>
                      <th className="px-3 py-2">Irradiation</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {alerts.map((a, idx) => (
                      <tr key={idx}>
                        <td className="font-mono-num px-3 py-1.5">{a.timestamp}</td>
                        <td className="px-3 py-1.5">{a.plant}</td>
                        <td className="font-mono-num px-3 py-1.5 font-semibold text-amber-700">{a.ac_power_kw}</td>
                        <td className="font-mono-num px-3 py-1.5">{a.irradiation}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
