import { PageHeader } from '../components/PageHeader';

export function AboutProjectPage() {
  return (
    <div>
      <PageHeader
        title="About SOLAR FORECAST AI"
        subtitle="Academic Project: Real-Time Solar Power Generation Forecasting Using a Hybrid ANN-GRU & Multi-Algorithm Benchmarking Pipeline."
      />

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-xs">
          <h2 className="font-display text-base font-bold text-slate-900">Methodology &amp; Zero-Leakage Protocol</h2>
          <ul className="mt-3 list-disc space-y-2 pl-5 text-sm text-slate-600">
            <li>Ingests real Kaggle Plant 1 &amp; Plant 2 solar generation and weather sensor datasets without fabricating unsupported columns such as humidity or cloud cover.</li>
            <li>Deduplicates inverter and weather timestamps prior to merging to prevent many-to-many join inflation.</li>
            <li>Splits chronological sequences strictly into 70% training, 15% validation, and 15% unseen test splits without random shuffling.</li>
            <li>Fits MinMaxScaler exclusively on the 70% training split and inverse-transforms predictions to kW before computing MAE, RMSE, R², R² Score (%), and zero-excluded MAPE.</li>
          </ul>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-xs">
          <h2 className="font-display text-base font-bold text-slate-900">Benchmarked Deep Learning Algorithms</h2>
          <ul className="mt-3 list-disc space-y-2 pl-5 text-sm text-slate-600">
            <li><strong>ANN:</strong> Flattened multivariate lookback sequence through deep ReLU Dense feedforward layers.</li>
            <li><strong>GRU:</strong> Two-layer Gated Recurrent Unit sequence encoder with dropout regularization.</li>
            <li><strong>LSTM:</strong> Two-layer Long Short-Term Memory network capturing long-term dependencies.</li>
            <li><strong>CNN-LSTM:</strong> 1D Convolutional local feature extractor paired with MaxPooling and LSTM temporal encoder.</li>
            <li><strong>Hybrid ANN-GRU (Proposed):</strong> Gated Recurrent Unit temporal encoder fused with a non-linear Dense ANN projection head.</li>
          </ul>
        </div>
      </div>
    </div>
  );
}
