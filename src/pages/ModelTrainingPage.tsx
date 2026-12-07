import { useCallback, useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { BrainCircuit, Play, Sparkles, Trophy } from 'lucide-react';
import { Line, LineChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis, Legend } from 'recharts';
import { PageHeader } from '../components/PageHeader';
import { ensureArrayPayload, extractApiError, solarApi } from '../services/api';
import type { AlgorithmKey, DatasetRecord, ModelRunRecord } from '../types/solar';

const ALGORITHMS: { key: AlgorithmKey; label: string }[] = [
  { key: 'ann', label: 'ANN' },
  { key: 'gru', label: 'GRU' },
  { key: 'lstm', label: 'LSTM' },
  { key: 'cnn_lstm', label: 'CNN-LSTM' },
  { key: 'hybrid_ann_gru', label: 'Hybrid ANN-GRU' },
];

export function ModelTrainingPage() {
  const [datasets, setDatasets] = useState<DatasetRecord[]>([]);
  const [datasetId, setDatasetId] = useState<number | ''>('');
  const [selectedAlgorithm, setSelectedAlgorithm] = useState<AlgorithmKey>('hybrid_ann_gru');
  const [epochs, setEpochs] = useState(15);
  const [batchSize, setBatchSize] = useState(32);
  const [lookbackSteps, setLookbackSteps] = useState(24);
  const [learningRate, setLearningRate] = useState(0.001);
  const [gruUnits, setGruUnits] = useState(64);
  const [annUnits, setAnnUnits] = useState(32);

  const [batchId, setBatchId] = useState<string | undefined>(undefined);
  const [queueRuns, setQueueRuns] = useState<ModelRunRecord[]>([]);
  const [historyRuns, setHistoryRuns] = useState<ModelRunRecord[]>([]);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const refreshData = useCallback(async (targetBatch?: string) => {
    try {
      const [queue, hist] = await Promise.all([
        solarApi.getTrainingStatus(targetBatch ? { batch_id: targetBatch } : undefined),
        solarApi.getModelsHistory(),
      ]);
      setQueueRuns(ensureArrayPayload<ModelRunRecord>(queue));
      setHistoryRuns(ensureArrayPayload<ModelRunRecord>(hist));
    } catch {
      // Ignore transient poll errors
    }
  }, []);

  useEffect(() => {
    solarApi
      .listDatasets()
      .then((list) => {
        const arr = ensureArrayPayload<DatasetRecord>(list);
        setDatasets(arr);
        if (arr.length > 0) setDatasetId(arr[0].id);
      })
      .catch((err) => setError(extractApiError(err)));
    refreshData();
  }, [refreshData]);

  const hasActiveJobs = queueRuns.some((r) => ['waiting', 'queued', 'running'].includes(r.status));

  useEffect(() => {
    if (!hasActiveJobs) return;
    const timer = window.setInterval(() => {
      refreshData(batchId);
    }, 2000);
    return () => window.clearInterval(timer);
  }, [hasActiveJobs, batchId, refreshData]);

  const handleTrainAll = async () => {
    if (typeof datasetId !== 'number') return;
    setBusy(true);
    setError(null);
    setMessage(null);
    try {
      const res = await solarApi.trainAllAlgorithms({
        dataset_id: datasetId,
        lookback_steps: lookbackSteps,
        epochs,
        batch_size: batchSize,
        learning_rate: learningRate,
        gru_units: gruUnits,
        ann_units: annUnits,
      });
      setBatchId(res.batch_id);
      setMessage(`Started benchmark batch ${res.batch_id} training all 5 algorithms on identical 70/15/15 split.`);
      await refreshData(res.batch_id);
    } catch (err) {
      setError(extractApiError(err, 'Failed to start Train All benchmark'));
    } finally {
      setBusy(false);
    }
  };

  const handleTrainSingle = async () => {
    if (typeof datasetId !== 'number') return;
    setBusy(true);
    setError(null);
    setMessage(null);
    try {
      const res = await solarApi.trainSingleAlgorithm({
        dataset_id: datasetId,
        algorithm: selectedAlgorithm,
        lookback_steps: lookbackSteps,
        epochs,
        batch_size: batchSize,
        learning_rate: learningRate,
        gru_units: gruUnits,
        ann_units: annUnits,
      });
      setBatchId(res.batch_id);
      setMessage(`Started training ${selectedAlgorithm.toUpperCase()} (Run #${res.training_id}).`);
      await refreshData(res.batch_id);
    } catch (err) {
      setError(extractApiError(err, 'Failed to start training'));
    } finally {
      setBusy(false);
    }
  };

  const activeCurveRun = queueRuns.find((r) => Array.isArray(r.history) && r.history.length > 0) ?? historyRuns.find((r) => Array.isArray(r.history) && r.history.length > 0);
  const lossCurve = ensureArrayPayload(activeCurveRun?.history);

  return (
    <div>
      <PageHeader
        title="Multi-Algorithm Model Training"
        subtitle="Train all five deep learning models on identical chronological splits with EarlyStopping and zero data leakage, or train any individual algorithm."
        modeTag="BENCHMARK"
        actions={
          <Link
            to="/comparison"
            className="inline-flex items-center gap-2 whitespace-nowrap rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-semibold text-slate-800 hover:bg-slate-50"
          >
            <Trophy className="h-4 w-4 text-amber-500" />
            <span>View Algorithm Comparison</span>
          </Link>
        }
      />

      {error && (
        <div className="mb-6 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">{error}</div>
      )}
      {message && (
        <div className="mb-6 rounded-xl border border-sky-200 bg-sky-50 px-4 py-3 text-sm text-sky-900">{message}</div>
      )}

      {/* Hyperparameters & Launch Panel */}
      <div className="mb-6 rounded-xl border border-slate-200 bg-white p-6 shadow-xs">
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <div>
            <label className="block text-xs font-semibold text-slate-700">Training Dataset</label>
            <select
              value={datasetId}
              onChange={(e) => setDatasetId(e.target.value ? Number(e.target.value) : '')}
              className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
            >
              {datasets.length === 0 && <option value="">Upload a dataset first</option>}
              {datasets.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.name} (#{d.id})
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="block text-xs font-semibold text-slate-700">Epochs (max 50)</label>
            <input
              type="number"
              min={1}
              max={50}
              value={epochs}
              onChange={(e) => setEpochs(Math.min(50, Math.max(1, Number(e.target.value))))}
              className="font-mono-num mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
            />
          </div>
          <div>
            <label className="block text-xs font-semibold text-slate-700">Batch Size &amp; Lookback</label>
            <div className="mt-1 flex gap-2">
              <input
                type="number"
                min={8}
                max={256}
                value={batchSize}
                onChange={(e) => setBatchSize(Number(e.target.value))}
                className="font-mono-num w-1/2 rounded-lg border border-slate-300 px-2.5 py-2 text-sm"
                title="Batch Size"
              />
              <input
                type="number"
                min={4}
                max={96}
                value={lookbackSteps}
                onChange={(e) => setLookbackSteps(Number(e.target.value))}
                className="font-mono-num w-1/2 rounded-lg border border-slate-300 px-2.5 py-2 text-sm"
                title="Lookback Steps"
              />
            </div>
          </div>
          <div>
            <label className="block text-xs font-semibold text-slate-700">Units (Recurrent / Dense) &amp; LR</label>
            <div className="mt-1 flex gap-2">
              <input
                type="number"
                min={16}
                max={256}
                value={gruUnits}
                onChange={(e) => setGruUnits(Number(e.target.value))}
                className="font-mono-num w-1/3 rounded-lg border border-slate-300 px-2 py-2 text-xs"
                title="GRU/LSTM Units"
              />
              <input
                type="number"
                min={8}
                max={256}
                value={annUnits}
                onChange={(e) => setAnnUnits(Number(e.target.value))}
                className="font-mono-num w-1/3 rounded-lg border border-slate-300 px-2 py-2 text-xs"
                title="Dense ANN Units"
              />
              <input
                type="number"
                step="0.0005"
                min={0.0001}
                max={0.05}
                value={learningRate}
                onChange={(e) => setLearningRate(Number(e.target.value))}
                className="font-mono-num w-1/3 rounded-lg border border-slate-300 px-2 py-2 text-xs"
                title="Learning Rate"
              />
            </div>
          </div>
        </div>

        <div className="mt-5 flex flex-col gap-3 border-t border-slate-100 pt-4 sm:flex-row sm:items-center sm:justify-between">
          <button
            type="button"
            disabled={busy || typeof datasetId !== 'number'}
            onClick={handleTrainAll}
            className="inline-flex items-center justify-center gap-2 whitespace-nowrap rounded-lg bg-[#0B1528] px-5 py-2.5 text-sm font-semibold text-white hover:bg-slate-800 disabled:opacity-50"
          >
            <Sparkles className="h-4 w-4 text-amber-400" />
            <span>{busy ? 'Dispatching...' : 'Train All 5 Algorithms (Benchmark)'}</span>
          </button>

          <div className="flex flex-wrap items-center gap-2">
            <select
              value={selectedAlgorithm}
              onChange={(e) => setSelectedAlgorithm(e.target.value as AlgorithmKey)}
              className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm"
            >
              {ALGORITHMS.map((a) => (
                <option key={a.key} value={a.key}>
                  {a.label}
                </option>
              ))}
            </select>
            <button
              type="button"
              disabled={busy || typeof datasetId !== 'number'}
              onClick={handleTrainSingle}
              className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-lg border border-sky-600 bg-sky-50 px-4 py-2 text-sm font-semibold text-sky-700 hover:bg-sky-100 disabled:opacity-50"
            >
              <Play className="h-4 w-4" />
              <span>Train Selected</span>
            </button>
          </div>
        </div>
      </div>

      {/* Live Queue Status */}
      {queueRuns.length > 0 && (
        <div className="mb-6 rounded-xl border border-slate-200 bg-white p-6 shadow-xs">
          <div className="mb-4 flex items-center justify-between">
            <div className="flex items-center gap-2">
              <BrainCircuit className="h-4 w-4 text-sky-600" />
              <h3 className="font-display text-sm font-bold text-slate-900">Current Experiment Queue</h3>
            </div>
            {hasActiveJobs && <span className="text-xs font-semibold text-sky-700">Live polling every 2s...</span>}
          </div>
          <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-5">
            {queueRuns.map((run) => (
              <div key={run.id} className="rounded-lg border border-slate-200 bg-slate-50 p-4">
                <div className="flex items-center justify-between">
                  <span className="text-sm font-bold text-slate-900">{run.algorithm_label}</span>
                  <span
                    className={`rounded px-2 py-0.5 text-[11px] font-semibold uppercase ${
                      run.status === 'completed'
                        ? 'bg-emerald-100 text-emerald-800'
                        : run.status === 'running'
                          ? 'bg-sky-100 text-sky-800'
                          : run.status === 'failed'
                            ? 'bg-rose-100 text-rose-800'
                            : 'bg-slate-200 text-slate-700'
                    }`}
                  >
                    {run.status}
                  </span>
                </div>
                <div className="font-mono-num mt-2 text-xs text-slate-600">
                  Epoch {run.current_epoch}/{run.total_epochs} ({run.progress_pct}%)
                </div>
                <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-slate-200">
                  <div className="h-full bg-sky-600 transition-all" style={{ width: `${run.progress_pct}%` }} />
                </div>
                {run.evaluation && (
                  <div className="font-mono-num mt-2 text-xs font-semibold text-slate-800">
                    Test MAE: {run.evaluation.test_mae} kW
                  </div>
                )}
                {run.error_message && (
                  <div className="mt-2 text-xs text-rose-700">{run.error_message}</div>
                )}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Training Loss Curve */}
      {lossCurve.length > 0 && (
        <div className="mb-6 rounded-xl border border-slate-200 bg-white p-6 shadow-xs">
          <h3 className="font-display mb-3 text-sm font-bold text-slate-900">
            Epoch Loss Curve &mdash; {activeCurveRun?.architecture}
          </h3>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={lossCurve}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="epoch" tick={{ fontSize: 11 }} />
                <YAxis tick={{ fontSize: 11 }} />
                <Tooltip />
                <Legend />
                <Line type="monotone" dataKey="loss" name="Train Loss (MSE)" stroke="#0EA5E9" strokeWidth={2} />
                <Line type="monotone" dataKey="val_loss" name="Validation Loss (MSE)" stroke="#0B1528" strokeWidth={2} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {/* Historical Training Runs Table */}
      <div className="rounded-xl border border-slate-200 bg-white shadow-xs">
        <div className="border-b border-slate-200 px-6 py-4">
          <h3 className="font-display text-sm font-bold text-slate-900">All Trained Model Versions ({historyRuns.length})</h3>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-200 bg-slate-50 font-semibold uppercase text-slate-500">
              <tr>
                <th className="px-4 py-3">Model</th>
                <th className="px-4 py-3">Status</th>
                <th className="px-4 py-3">Test MAE</th>
                <th className="px-4 py-3">Test RMSE</th>
                <th className="px-4 py-3">Test R²</th>
                <th className="px-4 py-3">Time (s)</th>
                <th className="px-4 py-3">Active</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200">
              {historyRuns.map((m) => (
                <tr key={m.id} className="hover:bg-slate-50">
                  <td className="px-4 py-3">
                    <div className="font-semibold text-slate-900">{m.architecture}</div>
                    <div className="font-mono-num text-[11px] text-slate-500">#{m.id} &bull; {m.version_tag}</div>
                  </td>
                  <td className="px-4 py-3">{m.status}</td>
                  <td className="font-mono-num px-4 py-3 font-semibold">{m.evaluation?.test_mae ?? '—'}</td>
                  <td className="font-mono-num px-4 py-3">{m.evaluation?.test_rmse ?? '—'}</td>
                  <td className="font-mono-num px-4 py-3">{m.evaluation?.test_r2 ?? '—'}</td>
                  <td className="font-mono-num px-4 py-3">{m.training_duration_sec ?? '—'}</td>
                  <td className="px-4 py-3">
                    {m.is_active ? (
                      <span className="rounded bg-emerald-100 px-2 py-0.5 font-semibold text-emerald-800">ACTIVE</span>
                    ) : (
                      '—'
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
