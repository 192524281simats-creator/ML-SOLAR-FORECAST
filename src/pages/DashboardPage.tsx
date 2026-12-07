import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  Activity,
  ArrowRight,
  BrainCircuit,
  Database,
  FileSpreadsheet,
  Radio,
  Sun,
  Trophy,
} from 'lucide-react';
import { PageHeader } from '../components/PageHeader';
import { extractApiError, solarApi } from '../services/api';

export function DashboardPage() {
  const [summary, setSummary] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    solarApi
      .getDashboardSummary()
      .then((data) => {
        setSummary(data);
        setError(null);
      })
      .catch((err) => setError(extractApiError(err, 'Unable to load dashboard summary')))
      .finally(() => setLoading(false));
  }, []);

  const activeModel = summary?.active_model;
  const bestAlgo = summary?.best_algorithm;
  const latestDs = summary?.latest_dataset;
  const rtStatus = summary?.realtime_status;

  return (
    <div>
      <PageHeader
        title="SOLAR FORECAST AI Control Center"
        subtitle="Unified full-stack platform for Kaggle historical training, 5-algorithm neural benchmarking, and live telemetry forecasting."
        actions={
          <>
            <Link
              to="/datasets"
              className="inline-flex items-center gap-2 whitespace-nowrap rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50"
            >
              <Database className="h-4 w-4" />
              <span>Manage Datasets</span>
            </Link>
            <Link
              to="/training"
              className="inline-flex items-center gap-2 whitespace-nowrap rounded-lg bg-[#0B1528] px-4 py-2 text-sm font-semibold text-white hover:bg-slate-800"
            >
              <BrainCircuit className="h-4 w-4" />
              <span>Train All 5 Models</span>
            </Link>
          </>
        }
      />

      {error && (
        <div className="mb-6 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">
          {error}
        </div>
      )}

      {/* Top KPI Cards */}
      <div className="mb-6 grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="flex items-center justify-between text-xs font-semibold uppercase tracking-wider text-slate-500">
            <span>Datasets Loaded</span>
            <Database className="h-4 w-4 text-sky-600" />
          </div>
          <div className="font-mono-num mt-2 text-3xl font-bold text-slate-900">
            {loading ? '—' : summary?.dataset_count ?? 0}
          </div>
          <div className="mt-1 truncate text-xs text-slate-500">
            {latestDs ? `${latestDs.name} (${latestDs.record_count.toLocaleString()} rows)` : 'No dataset uploaded yet'}
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="flex items-center justify-between text-xs font-semibold uppercase tracking-wider text-slate-500">
            <span>Trained Models</span>
            <BrainCircuit className="h-4 w-4 text-amber-600" />
          </div>
          <div className="font-mono-num mt-2 text-3xl font-bold text-slate-900">
            {loading ? '—' : summary?.completed_model_count ?? 0}
          </div>
          <div className="mt-1 truncate text-xs text-slate-500">
            {activeModel ? `Active: ${activeModel.architecture}` : 'No completed active model'}
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="flex items-center justify-between text-xs font-semibold uppercase tracking-wider text-slate-500">
            <span>Best Algorithm</span>
            <Trophy className="h-4 w-4 text-emerald-600" />
          </div>
          <div className="mt-2 truncate text-xl font-bold text-slate-900">
            {loading ? '—' : bestAlgo ? bestAlgo.algorithm_short : 'Not Benchmarked'}
          </div>
          <div className="font-mono-num mt-1 text-xs text-slate-600">
            {bestAlgo
              ? `Test MAE: ${bestAlgo.test_mae} kW • R²: ${bestAlgo.r2_score_pct}%`
              : 'Run Train All 5 Algorithms to rank'}
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="flex items-center justify-between text-xs font-semibold uppercase tracking-wider text-slate-500">
            <span>Live Telemetry Stream</span>
            <Radio className="h-4 w-4 text-emerald-600" />
          </div>
          <div className="mt-2 text-xl font-bold text-slate-900">
            {rtStatus?.simulation_running
              ? 'SIMULATED STREAM'
              : rtStatus?.mqtt_connected
                ? 'MQTT LIVE'
                : 'STANDBY'}
          </div>
          <div className="font-mono-num mt-1 text-xs text-slate-600">
            Total forecasts logged: {summary?.total_predictions ?? 0}
          </div>
        </div>
      </div>

      {/* Two Operating Modes + Quick Actions */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-xs">
          <div className="flex items-center justify-between">
            <span className="rounded-md border border-slate-200 bg-slate-100 px-2.5 py-0.5 text-xs font-semibold uppercase text-slate-700">
              Mode 1 &bull; HISTORICAL DATASET MODE
            </span>
            <Sun className="h-5 w-5 text-amber-500" />
          </div>
          <h2 className="font-display mt-3 text-lg font-bold text-slate-900">
            Kaggle Historical Pipeline &amp; 5-Algorithm Benchmark
          </h2>
          <p className="mt-2 text-sm text-slate-600">
            Ingest Kaggle Plant 1 &amp; Plant 2 generation and weather sensor datasets via API or ZIP/CSV/Excel upload, validate schemas without inventing unsupported columns, run 12-step chronological preprocessing (70/15/15 split), and train ANN, GRU, LSTM, CNN-LSTM, and Hybrid ANN-GRU side-by-side.
          </p>
          <div className="mt-5 flex flex-wrap gap-2.5">
            <Link
              to="/datasets"
              className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-lg bg-slate-900 px-3.5 py-2 text-xs font-semibold text-white hover:bg-slate-800"
            >
              <span>1. Upload / Kaggle</span>
              <ArrowRight className="h-3.5 w-3.5" />
            </Link>
            <Link
              to="/preprocessing"
              className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50"
            >
              <span>2. 12-Step Preprocess</span>
            </Link>
            <Link
              to="/comparison"
              className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50"
            >
              <span>3. Algorithm Comparison</span>
            </Link>
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-xs">
          <div className="flex items-center justify-between">
            <span className="rounded-md border border-emerald-200 bg-emerald-50 px-2.5 py-0.5 text-xs font-semibold uppercase text-emerald-700">
              Mode 2 &bull; REAL-TIME MONITORING MODE
            </span>
            <Activity className="h-5 w-5 text-emerald-600" />
          </div>
          <h2 className="font-display mt-3 text-lg font-bold text-slate-900">
            Live Inverter Telemetry, MQTT, Weather API &amp; Streaming Inference
          </h2>
          <p className="mt-2 text-sm text-slate-600">
            Connect genuine REST inverter sensors, MQTT brokers, or Open-Meteo irradiance feeds using the exact same feature scaler and rolling lookback buffer. Switch seamlessly between any of the 5 trained algorithms and reconcile live predicted vs actual power over WebSockets.
          </p>
          <div className="mt-5 flex flex-wrap gap-2.5">
            <Link
              to="/realtime"
              className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-lg bg-emerald-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-emerald-700"
            >
              <span>Open Live Monitor</span>
              <ArrowRight className="h-3.5 w-3.5" />
            </Link>
            <Link
              to="/forecast-live"
              className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50"
            >
              <span>Live Forecasting Chart</span>
            </Link>
            <Link
              to="/reports"
              className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50"
            >
              <FileSpreadsheet className="h-3.5 w-3.5" />
              <span>Export Reports</span>
            </Link>
          </div>
        </div>
      </div>
    </div>
  );
}
