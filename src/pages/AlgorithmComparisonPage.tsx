import { useCallback, useEffect, useState } from 'react';
import { CheckCircle2, Download, RefreshCw, Trophy } from 'lucide-react';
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
import type { AnnGruResearchComparison, ComparisonAlgorithmRow, ComparisonPayload } from '../types/solar';

const ALGO_COLORS: Record<string, string> = {
  ann: '#64748b',
  gru: '#0ea5e9',
  lstm: '#8b5cf6',
  cnn_lstm: '#f59e0b',
  hybrid_ann_gru: '#10b981',
};

export function AlgorithmComparisonPage() {
  const [payload, setPayload] = useState<ComparisonPayload | null>(null);
  const [loading, setLoading] = useState(true);
  const [busySelect, setBusySelect] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [visibleLines, setVisibleLines] = useState<Record<string, boolean>>({
    ann: true,
    gru: true,
    lstm: true,
    cnn_lstm: true,
    hybrid_ann_gru: true,
  });

  const loadComparison = useCallback(async () => {
    setLoading(true);
    try {
      const data = await solarApi.getModelComparison();
      setPayload(data);
      setError(null);
    } catch (err) {
      setError(extractApiError(err, 'Failed to load algorithm comparison'));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadComparison();
  }, [loadComparison]);

  const handleSelectActive = async (modelId: number) => {
    setBusySelect(modelId);
    try {
      await solarApi.selectActiveModel(modelId);
      await loadComparison();
    } catch (err) {
      setError(extractApiError(err, 'Failed to switch active model'));
    } finally {
      setBusySelect(null);
    }
  };

  const algorithms = ensureArrayPayload<ComparisonAlgorithmRow>(payload?.algorithms);
  const completed = algorithms.filter((a) => a.test_mae !== null);
  const best = payload?.best_algorithm;
  const tradeOffs = ensureArrayPayload<string>(payload?.trade_off_notes);
  const research = ensureArrayPayload<AnnGruResearchComparison>(payload?.ann_gru_research);
  const aligned = ensureArrayPayload<Record<string, string | number | null>>(payload?.aligned_predictions);
  const activeWithHist = completed[0];
  const errDist = ensureArrayPayload<{ bin_label: string; bin_mid: number; count: number }>(activeWithHist?.error_distribution);

  return (
    <div>
      <PageHeader
        title="Multi-Algorithm Comparison & Best Model Identification"
        subtitle="Real unseen test evaluation across ANN, GRU, LSTM, CNN-LSTM, and Hybrid ANN-GRU on identical chronological splits."
        modeTag="BENCHMARK"
        actions={
          <>
            <button
              type="button"
              onClick={loadComparison}
              className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              <span>Refresh</span>
            </button>
            <a
              href="/api/reports/comparison?file_format=xlsx"
              className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-lg bg-[#0B1528] px-3.5 py-2 text-xs font-semibold text-white hover:bg-slate-800"
            >
              <Download className="h-3.5 w-3.5" />
              <span>Excel (.xlsx)</span>
            </a>
            <a
              href="/api/reports/comparison?file_format=pdf"
              className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50"
            >
              <Download className="h-3.5 w-3.5" />
              <span>PDF Report</span>
            </a>
            <a
              href="/api/reports/comparison?file_format=csv"
              className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50"
            >
              <Download className="h-3.5 w-3.5" />
              <span>CSV</span>
            </a>
          </>
        }
      />

      {error && (
        <div className="mb-6 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">{error}</div>
      )}

      {loading ? (
        <div className="rounded-xl border border-slate-200 bg-white p-8 text-center text-sm text-slate-500">
          Loading benchmark comparison...
        </div>
      ) : !payload?.has_runs ? (
        <div className="rounded-xl border border-slate-200 bg-white p-8 text-center text-sm text-slate-500">
          No trained benchmark runs found yet. Visit Model Training and click &ldquo;Train All 5 Algorithms&rdquo;.
        </div>
      ) : (
        <div className="space-y-6">
          {/* Best Performing Algorithm Hero Card */}
          {best && (
            <div className="rounded-xl border border-emerald-200 bg-emerald-50/70 p-6 shadow-xs">
              <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
                <div>
                  <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-emerald-800">
                    <Trophy className="h-4 w-4 text-amber-500" />
                    <span>Automatically Identified Best Performing Algorithm</span>
                  </div>
                  <h2 className="font-display mt-1 text-2xl font-bold text-slate-900">
                    {best.algorithm_name}
                  </h2>
                  <p className="mt-1 text-sm text-slate-700">{best.selection_reason}</p>
                </div>
                <div className="grid grid-cols-3 gap-4 rounded-xl bg-white px-5 py-3 shadow-xs">
                  <div>
                    <div className="text-[11px] font-semibold uppercase text-slate-500">Test MAE</div>
                    <div className="font-mono-num text-lg font-bold text-slate-900">{best.test_mae} kW</div>
                  </div>
                  <div>
                    <div className="text-[11px] font-semibold uppercase text-slate-500">Test RMSE</div>
                    <div className="font-mono-num text-lg font-bold text-slate-900">{best.test_rmse} kW</div>
                  </div>
                  <div>
                    <div className="text-[11px] font-semibold uppercase text-slate-500">R² Score</div>
                    <div className="font-mono-num text-lg font-bold text-emerald-700">{best.r2_score_pct}%</div>
                  </div>
                </div>
              </div>
              {tradeOffs.length > 0 && (
                <div className="mt-4 space-y-1 border-t border-emerald-200/80 pt-3 text-xs text-slate-700">
                  {tradeOffs.map((note, idx) => (
                    <div key={idx}>&bull; {note}</div>
                  ))}
                </div>
              )}
            </div>
          )}

          {/* Side-by-Side Ranking Table */}
          <div className="rounded-xl border border-slate-200 bg-white shadow-xs">
            <div className="border-b border-slate-200 px-6 py-4">
              <h3 className="font-display text-sm font-bold text-slate-900">
                Side-by-Side Unseen Test Performance Ranking
              </h3>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-200 bg-slate-50 font-semibold uppercase text-slate-500">
                  <tr>
                    <th className="px-4 py-3">Rank</th>
                    <th className="px-4 py-3">Algorithm</th>
                    <th className="px-4 py-3">Status</th>
                    <th className="px-4 py-3">Test MAE (kW)</th>
                    <th className="px-4 py-3">Test RMSE (kW)</th>
                    <th className="px-4 py-3">Test R²</th>
                    <th className="px-4 py-3">R² (%)</th>
                    <th className="px-4 py-3">MAPE (%)</th>
                    <th className="px-4 py-3">Time (s)</th>
                    <th className="px-4 py-3">Inf (ms)</th>
                    <th className="px-4 py-3 text-right">Select Active</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200">
                  {algorithms.map((a) => (
                    <tr key={a.model_id} className={a.rank === 1 ? 'bg-emerald-50/40' : 'hover:bg-slate-50'}>
                      <td className="font-mono-num px-4 py-3 font-bold text-slate-900">
                        {a.rank ? `#${a.rank}` : '—'}
                      </td>
                      <td className="px-4 py-3 font-semibold text-slate-900">{a.algorithm_full_name}</td>
                      <td className="px-4 py-3">{a.status}</td>
                      <td className="font-mono-num px-4 py-3 font-semibold">{a.test_mae ?? '—'}</td>
                      <td className="font-mono-num px-4 py-3">{a.test_rmse ?? '—'}</td>
                      <td className="font-mono-num px-4 py-3">{a.test_r2 ?? '—'}</td>
                      <td className="font-mono-num px-4 py-3">{a.r2_score_pct !== null ? `${a.r2_score_pct}%` : '—'}</td>
                      <td className="font-mono-num px-4 py-3">
                        {a.test_mape !== null ? `${a.test_mape}%` : 'N/A'}
                      </td>
                      <td className="font-mono-num px-4 py-3">{a.training_time_sec ?? '—'}</td>
                      <td className="font-mono-num px-4 py-3">{a.inference_time_ms ?? '—'}</td>
                      <td className="px-4 py-3 text-right">
                        {a.is_active ? (
                          <span className="inline-flex items-center gap-1 whitespace-nowrap rounded-md bg-emerald-100 px-2.5 py-1 font-semibold text-emerald-800">
                            <CheckCircle2 className="h-3.5 w-3.5" />
                            Active
                          </span>
                        ) : a.raw_status === 'completed' ? (
                          <button
                            type="button"
                            disabled={busySelect === a.model_id}
                            onClick={() => handleSelectActive(a.model_id)}
                            className="whitespace-nowrap rounded-md border border-slate-300 bg-white px-2.5 py-1 font-semibold text-slate-700 hover:bg-slate-100"
                          >
                            {busySelect === a.model_id ? 'Switching...' : 'Set Active'}
                          </button>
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

          {/* 4 Metric Comparison Bar Charts */}
          {completed.length > 0 && (
            <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
              <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
                <h3 className="font-display mb-4 text-sm font-bold text-slate-900">Test MAE &amp; RMSE Comparison (Lower is Better)</h3>
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={completed}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="algorithm_label" tick={{ fontSize: 11 }} />
                      <YAxis tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Legend />
                      <Bar dataKey="test_mae" name="Test MAE (kW)" fill="#0EA5E9" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="test_rmse" name="Test RMSE (kW)" fill="#0B1528" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
                <h3 className="font-display mb-4 text-sm font-bold text-slate-900">Explained Variance R² (%) &amp; Training Speed</h3>
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={completed}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="algorithm_label" tick={{ fontSize: 11 }} />
                      <YAxis tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Legend />
                      <Bar dataKey="r2_score_pct" name="R² Score (%)" fill="#10B981" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="training_time_sec" name="Train Time (s)" fill="#F59E0B" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>
          )}

          {/* Aligned Test Set Actual vs Predicted Multi-Algorithm Overlay */}
          {aligned.length > 0 && (
            <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-xs">
              <div className="mb-4 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
                <h3 className="font-display text-sm font-bold text-slate-900">
                  Actual vs Predicted Power Overlay (Shared Unseen Test Split)
                </h3>
                <div className="flex flex-wrap gap-2">
                  {Object.keys(visibleLines).map((key) => (
                    <button
                      key={key}
                      type="button"
                      onClick={() => setVisibleLines((prev) => ({ ...prev, [key]: !prev[key] }))}
                      className={`whitespace-nowrap rounded border px-2.5 py-1 text-xs font-semibold ${
                        visibleLines[key]
                          ? 'border-slate-900 bg-slate-900 text-white'
                          : 'border-slate-200 bg-white text-slate-500'
                      }`}
                    >
                      {key.toUpperCase()}
                    </button>
                  ))}
                </div>
              </div>
              <div className="h-80">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={aligned}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="timestamp" hide />
                    <YAxis tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Legend />
                    <Line type="monotone" dataKey="actual_kw" name="Actual Power (kW)" stroke="#0f172a" strokeWidth={2.5} dot={false} />
                    {Object.entries(visibleLines).map(
                      ([key, enabled]) =>
                        enabled && (
                          <Line
                            key={key}
                            type="monotone"
                            dataKey={`${key}_kw`}
                            name={key.toUpperCase()}
                            stroke={ALGO_COLORS[key]}
                            strokeWidth={1.75}
                            dot={false}
                          />
                        ),
                    )}
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}

          {/* Hybrid ANN-GRU Baseline Research Comparison & Error Distribution */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-xs">
              <h3 className="font-display mb-4 text-sm font-bold text-slate-900">
                Proposed Hybrid ANN-GRU vs Baseline Analysis
              </h3>
              {research.length === 0 ? (
                <p className="text-xs text-slate-500">Train Hybrid ANN-GRU alongside baselines to view comparative deltas.</p>
              ) : (
                <div className="space-y-3">
                  {research.map((item) => (
                    <div key={item.baseline_key} className="rounded-lg border border-slate-200 bg-slate-50 p-3.5">
                      <div className="flex items-center justify-between">
                        <span className="text-sm font-bold text-slate-900">{item.comparison_title}</span>
                        <span className="font-mono-num text-xs font-semibold text-slate-700">
                          MAE {item.mae_improvement_pct >= 0 ? `+${item.mae_improvement_pct}%` : `${item.mae_improvement_pct}%`}
                        </span>
                      </div>
                      <p className="mt-1 text-xs text-slate-600">{item.summary}</p>
                    </div>
                  ))}
                </div>
              )}
            </div>

            {errDist.length > 0 && (
              <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-xs">
                <h3 className="font-display mb-4 text-sm font-bold text-slate-900">
                  Residual Error Distribution ({activeWithHist?.algorithm_label})
                </h3>
                <div className="h-60">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={errDist}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="bin_mid" tick={{ fontSize: 11 }} />
                      <YAxis tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Bar dataKey="count" name="Test Samples" fill="#6366f1" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
