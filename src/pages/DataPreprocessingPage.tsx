import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { CheckCircle2, SlidersHorizontal } from 'lucide-react';
import { PageHeader } from '../components/PageHeader';
import { ensureArrayPayload, extractApiError, solarApi } from '../services/api';
import type { DatasetRecord } from '../types/solar';

export function DataPreprocessingPage() {
  const [datasets, setDatasets] = useState<DatasetRecord[]>([]);
  const [datasetId, setDatasetId] = useState<number | ''>('');
  const [aggregationMode, setAggregationMode] = useState<'plant_level' | 'inverter_level'>('plant_level');
  const [plantFilter, setPlantFilter] = useState('All');
  const [powerUnit, setPowerUnit] = useState<'kW' | 'W'>('kW');
  const [lookbackSteps, setLookbackSteps] = useState(24);
  const [missingStrategy, setMissingStrategy] = useState('interpolate_short');
  const [outlierMethod, setOutlierMethod] = useState('iqr_clip');
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    solarApi
      .listDatasets()
      .then((list) => {
        const arr = ensureArrayPayload<DatasetRecord>(list);
        setDatasets(arr);
        if (arr.length > 0) setDatasetId(arr[0].id);
      })
      .catch((err) => setError(extractApiError(err, 'Failed to load datasets')));
  }, []);

  const handleRun = async (e: React.FormEvent) => {
    e.preventDefault();
    if (typeof datasetId !== 'number') return;
    setBusy(true);
    setError(null);
    try {
      const res = await solarApi.preprocessDataset(datasetId, {
        aggregation_mode: aggregationMode,
        plant_filter: plantFilter === 'All' ? null : plantFilter,
        target_column: 'AC_POWER_KW',
        power_unit: powerUnit,
        lookback_steps: lookbackSteps,
        interval_minutes: 15,
        lag_steps: [1, 2, 4, 24],
        missing_strategy: missingStrategy,
        outlier_method: outlierMethod,
      });
      setResult(res);
    } catch (err) {
      setError(extractApiError(err, 'Preprocessing failed'));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div>
      <PageHeader
        title="12-Step Chronological Data Preprocessing"
        subtitle="Deduplicate timestamps, guard against many-to-many joins, engineer cyclic time & lag features, and fit MinMaxScaler exclusively on the 70% chronological training split."
        modeTag="HISTORICAL"
        actions={
          result ? (
            <Link
              to="/training"
              className="inline-flex items-center gap-2 whitespace-nowrap rounded-lg bg-[#0B1528] px-4 py-2 text-sm font-semibold text-white hover:bg-slate-800"
            >
              <span>Proceed to Model Training</span>
            </Link>
          ) : undefined
        }
      />

      {error && (
        <div className="mb-6 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">{error}</div>
      )}

      <form onSubmit={handleRun} className="mb-6 rounded-xl border border-slate-200 bg-white p-6 shadow-xs">
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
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
            <label className="block text-xs font-semibold text-slate-700">Aggregation Level</label>
            <select
              value={aggregationMode}
              onChange={(e) => setAggregationMode(e.target.value as 'plant_level' | 'inverter_level')}
              className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
            >
              <option value="plant_level">Plant-Level Aggregate (Recommended)</option>
              <option value="inverter_level">Inverter-Level Granularity</option>
            </select>
          </div>
          <div>
            <label className="block text-xs font-semibold text-slate-700">Plant Filter</label>
            <select
              value={plantFilter}
              onChange={(e) => setPlantFilter(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
            >
              <option value="All">All Available Plants</option>
              <option value="Plant 1">Plant 1 Only</option>
              <option value="Plant 2">Plant 2 Only</option>
            </select>
          </div>
          <div>
            <label className="block text-xs font-semibold text-slate-700">Raw Power Unit</label>
            <select
              value={powerUnit}
              onChange={(e) => setPowerUnit(e.target.value as 'kW' | 'W')}
              className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
            >
              <option value="kW">Kilowatts (kW)</option>
              <option value="W">Watts (W &rarr; divide by 1000)</option>
            </select>
          </div>
          <div>
            <label className="block text-xs font-semibold text-slate-700">Sequence Lookback Steps</label>
            <input
              type="number"
              min={4}
              max={96}
              value={lookbackSteps}
              onChange={(e) => setLookbackSteps(Number(e.target.value))}
              className="font-mono-num mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
            />
          </div>
          <div>
            <label className="block text-xs font-semibold text-slate-700">Missing Values &amp; Outliers</label>
            <div className="mt-1 flex gap-2">
              <select
                value={missingStrategy}
                onChange={(e) => setMissingStrategy(e.target.value)}
                className="w-1/2 rounded-lg border border-slate-300 px-2 py-2 text-xs"
              >
                <option value="interpolate_short">Interpolate (&le;4)</option>
                <option value="forward_fill">Forward Fill</option>
                <option value="drop">Drop Nulls</option>
              </select>
              <select
                value={outlierMethod}
                onChange={(e) => setOutlierMethod(e.target.value)}
                className="w-1/2 rounded-lg border border-slate-300 px-2 py-2 text-xs"
              >
                <option value="iqr_clip">IQR Clip (3&times;)</option>
                <option value="none">No Clipping</option>
              </select>
            </div>
          </div>
        </div>

        <div className="mt-5 flex items-center justify-between border-t border-slate-100 pt-4">
          <div className="text-xs text-slate-500">
            Zero Data Leakage Guarantee: <span className="font-semibold text-slate-700">70% Train / 15% Val / 15% Test</span> chronological split; MinMaxScaler fitted on training rows only.
          </div>
          <button
            type="submit"
            disabled={busy || typeof datasetId !== 'number'}
            className="inline-flex items-center gap-2 whitespace-nowrap rounded-lg bg-sky-600 px-5 py-2.5 text-sm font-semibold text-white hover:bg-sky-700 disabled:opacity-50"
          >
            <SlidersHorizontal className="h-4 w-4" />
            <span>{busy ? 'Running 12-Step Pipeline...' : 'Run 12-Step Preprocessing'}</span>
          </button>
        </div>
      </form>

      {result && (
        <div className="rounded-xl border border-emerald-200 bg-white p-6 shadow-xs">
          <div className="flex items-center gap-2 text-emerald-700">
            <CheckCircle2 className="h-5 w-5" />
            <h3 className="font-display text-base font-bold">
              Preprocessing Complete (Run #{result.preprocessing_run_id})
            </h3>
          </div>

          <div className="mt-4 grid grid-cols-1 gap-4 sm:grid-cols-3">
            <div className="rounded-lg bg-slate-50 p-4">
              <div className="text-xs font-semibold uppercase text-slate-500">Before Cleaning</div>
              <div className="font-mono-num mt-1 text-xl font-bold text-slate-900">
                {(result.before_stats?.raw_rows ?? 0).toLocaleString()} raw rows
              </div>
              <div className="text-xs text-slate-500">
                Missing before: {result.before_stats?.missing_values_before ?? 0}
              </div>
            </div>
            <div className="rounded-lg bg-slate-50 p-4">
              <div className="text-xs font-semibold uppercase text-slate-500">After Aggregation &amp; Lags</div>
              <div className="font-mono-num mt-1 text-xl font-bold text-slate-900">
                {(result.after_stats?.processed_rows ?? 0).toLocaleString()} clean rows
              </div>
              <div className="text-xs text-slate-500">
                Target: <span className="font-mono-num font-semibold">{result.target_column}</span>
              </div>
            </div>
            <div className="rounded-lg bg-slate-50 p-4">
              <div className="text-xs font-semibold uppercase text-slate-500">Chronological Split (70/15/15)</div>
              <div className="font-mono-num mt-1 text-sm font-bold text-slate-900">
                Train {result.split_summary?.train_rows} / Val {result.split_summary?.val_rows} / Test {result.split_summary?.test_rows}
              </div>
              <div className="text-xs text-emerald-700">{result.split_summary?.scaler_fitted_on}</div>
            </div>
          </div>

          <div className="mt-4">
            <div className="text-xs font-semibold uppercase text-slate-500">Engineered Feature Order ({ensureArrayPayload(result.feature_order).length})</div>
            <div className="mt-2 flex flex-wrap gap-1.5">
              {ensureArrayPayload<string>(result.feature_order).map((f) => (
                <span key={f} className="font-mono-num rounded border border-slate-200 bg-slate-100 px-2.5 py-0.5 text-xs text-slate-800">
                  {f}
                </span>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
