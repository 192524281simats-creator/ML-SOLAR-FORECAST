import { useEffect, useState } from 'react';
import { Cpu } from 'lucide-react';
import { PageHeader } from '../components/PageHeader';
import { ensureArrayPayload, extractApiError, solarApi } from '../services/api';
import type { ArchitectureDescriptor, ArchitectureLayer } from '../types/solar';

export function ModelArchitecturePage() {
  const [algos, setAlgos] = useState<{ key: string; label: string; full_name: string }[]>([]);
  const [architectures, setArchitectures] = useState<Record<string, ArchitectureDescriptor>>({});
  const [selectedKey, setSelectedKey] = useState('hybrid_ann_gru');
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    solarApi
      .getArchitectures()
      .then((res) => {
        setAlgos(ensureArrayPayload<{ key: string; label: string; full_name: string }>(res.supported_algorithms));
        setArchitectures(res.architectures ?? {});
      })
      .catch((err) => setError(extractApiError(err)));
  }, []);

  const current = architectures[selectedKey];
  const layers = ensureArrayPayload<ArchitectureLayer>(current?.layers);

  return (
    <div>
      <PageHeader
        title="Multi-Algorithm Neural Architectures"
        subtitle="Inspect TensorFlow/Keras layer topologies across all five forecasting architectures evaluated on identical chronological sequences."
      />

      {error && (
        <div className="mb-6 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">{error}</div>
      )}

      {/* Algorithm Selector Tabs */}
      <div className="mb-6 flex flex-wrap gap-2">
        {algos.map((a) => (
          <button
            key={a.key}
            type="button"
            onClick={() => setSelectedKey(a.key)}
            className={`whitespace-nowrap rounded-lg border px-4 py-2 text-sm font-semibold transition-colors ${
              selectedKey === a.key
                ? 'border-[#0B1528] bg-[#0B1528] text-white'
                : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50'
            }`}
          >
            {a.label}
          </button>
        ))}
      </div>

      {current && (
        <div className="space-y-6">
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <div className="rounded-xl border border-slate-200 bg-white p-5">
              <div className="text-xs font-semibold uppercase text-slate-500">Architecture</div>
              <div className="mt-2 text-base font-bold text-slate-900">{current.architecture_name}</div>
            </div>
            <div className="rounded-xl border border-slate-200 bg-white p-5">
              <div className="text-xs font-semibold uppercase text-slate-500">Input Tensor</div>
              <div className="font-mono-num mt-2 text-lg font-bold text-slate-900">
                ({current.input_shape?.join(', ')})
              </div>
              <div className="text-xs text-slate-500">(lookback_steps, features)</div>
            </div>
            <div className="rounded-xl border border-slate-200 bg-white p-5">
              <div className="text-xs font-semibold uppercase text-slate-500">Est. Parameters</div>
              <div className="font-mono-num mt-2 text-lg font-bold text-slate-900">
                {(current.estimated_parameters ?? 0).toLocaleString()}
              </div>
              <div className="text-xs text-slate-500">Optimizer: {current.optimizer} &bull; Loss: MSE</div>
            </div>
            <div className="rounded-xl border border-slate-200 bg-white p-5">
              <div className="text-xs font-semibold uppercase text-slate-500">Regularization</div>
              <div className="mt-2 text-sm font-bold text-slate-900">
                EarlyStopping + ModelCheckpoint
              </div>
              <div className="text-xs text-slate-500">Max {current.max_epochs} epochs &bull; Batch {current.default_batch_size}</div>
            </div>
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-xs">
            <div className="mb-4 flex items-center gap-2">
              <Cpu className="h-4 w-4 text-sky-600" />
              <h3 className="font-display text-sm font-bold text-slate-900">Layer-by-Layer Execution Flow</h3>
            </div>
            <div className="space-y-3">
              {layers.map((layer, idx) => (
                <div
                  key={idx}
                  className="flex flex-col justify-between gap-2 rounded-lg border border-slate-200 bg-slate-50 px-4 py-3 sm:flex-row sm:items-center"
                >
                  <div>
                    <div className="flex items-center gap-2">
                      <span className="font-mono-num text-xs font-bold text-sky-700">#{idx + 1}</span>
                      <span className="text-sm font-bold text-slate-900">{layer.name}</span>
                      <span className="font-mono-num rounded bg-white px-2 py-0.5 text-xs text-slate-700 ring-1 ring-slate-200">
                        {layer.type}
                      </span>
                    </div>
                    <p className="mt-1 text-xs text-slate-600">{layer.details}</p>
                  </div>
                  <div className="font-mono-num shrink-0 text-xs font-semibold text-slate-800">{layer.shape}</div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
