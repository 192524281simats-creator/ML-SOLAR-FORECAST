import { useCallback, useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { CloudDownload, Database, Trash2, Upload } from 'lucide-react';
import { PageHeader } from '../components/PageHeader';
import { ensureArrayPayload, extractApiError, solarApi } from '../services/api';
import type { DatasetRecord } from '../types/solar';

export function DatasetManagementPage() {
  const [datasets, setDatasets] = useState<DatasetRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<{ type: 'success' | 'error'; text: string } | null>(null);

  const [kaggleSlug, setKaggleSlug] = useState('anikannal/solar-power-generation-data');
  const [kaggleName, setKaggleName] = useState('Kaggle Solar Power Generation (Plant 1 & Plant 2)');
  const [uploadName, setUploadName] = useState('');
  const [selectedFiles, setSelectedFiles] = useState<File[]>([]);

  const loadDatasets = useCallback(async () => {
    setLoading(true);
    try {
      const list = await solarApi.listDatasets();
      setDatasets(ensureArrayPayload<DatasetRecord>(list));
    } catch (err) {
      setDatasets([]);
      setMessage({ type: 'error', text: extractApiError(err, 'Failed to fetch datasets') });
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadDatasets();
  }, [loadDatasets]);

  const handleKaggleDownload = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setMessage(null);
    try {
      const res = await solarApi.downloadKaggleDataset(kaggleSlug, kaggleName);
      setMessage({
        type: 'success',
        text: `Downloaded "${res?.dataset?.name ?? kaggleName}" (${res?.dataset?.record_count ?? 0} rows).`,
      });
      await loadDatasets();
    } catch (err) {
      setMessage({ type: 'error', text: extractApiError(err, 'Kaggle download failed') });
    } finally {
      setBusy(false);
    }
  };

  const handleManualUpload = async (e: React.FormEvent) => {
    e.preventDefault();
    if (selectedFiles.length === 0) {
      setMessage({ type: 'error', text: 'Please select at least one CSV, ZIP, or Excel file.' });
      return;
    }
    setBusy(true);
    setMessage(null);
    try {
      const res = await solarApi.uploadDatasetFiles(selectedFiles, uploadName || undefined);
      setMessage({
        type: 'success',
        text: `Uploaded "${res?.dataset?.name ?? 'Dataset'}" (${res?.dataset?.record_count ?? 0} records).`,
      });
      setSelectedFiles([]);
      setUploadName('');
      await loadDatasets();
    } catch (err) {
      setMessage({ type: 'error', text: extractApiError(err, 'Upload failed') });
    } finally {
      setBusy(false);
    }
  };

  const handleDelete = async (id: number) => {
    setBusy(true);
    try {
      await solarApi.deleteDataset(id);
      await loadDatasets();
    } catch (err) {
      setMessage({ type: 'error', text: extractApiError(err, 'Delete failed') });
    } finally {
      setBusy(false);
    }
  };

  const safeDatasets = ensureArrayPayload<DatasetRecord>(datasets);

  return (
    <div>
      <PageHeader
        title="Dataset Management"
        subtitle="Load the Kaggle Solar Power Generation dataset (Plant 1 & Plant 2) via server-side API or upload CSV, ZIP, and Excel files."
        modeTag="HISTORICAL"
        actions={
          safeDatasets.length > 0 ? (
            <Link
              to="/health-check"
              className="inline-flex items-center gap-2 whitespace-nowrap rounded-lg bg-[#0B1528] px-4 py-2 text-sm font-semibold text-white hover:bg-slate-800"
            >
              <span>Run Health Check</span>
            </Link>
          ) : undefined
        }
      />

      {message && (
        <div
          className={`mb-6 rounded-xl border px-4 py-3 text-sm ${
            message.type === 'success'
              ? 'border-emerald-200 bg-emerald-50 text-emerald-800'
              : 'border-rose-200 bg-rose-50 text-rose-800'
          }`}
        >
          {message.text}
        </div>
      )}

      <div className="mb-8 grid grid-cols-1 gap-6 lg:grid-cols-2">
        {/* Kaggle API Card */}
        <form onSubmit={handleKaggleDownload} className="rounded-xl border border-slate-200 bg-white p-6 shadow-xs">
          <div className="flex items-center gap-2.5 text-slate-900">
            <CloudDownload className="h-5 w-5 text-sky-600" />
            <h2 className="font-display text-base font-bold">Kaggle API Download (Server-Side)</h2>
          </div>
          <p className="mt-1.5 text-xs text-slate-600">
            Downloads <span className="font-mono-num font-semibold">anikannal/solar-power-generation-data</span> using server credentials. Never exposes credentials to the browser.
          </p>
          <div className="mt-4 space-y-3">
            <div>
              <label className="block text-xs font-semibold text-slate-700">Kaggle Dataset Slug</label>
              <input
                type="text"
                value={kaggleSlug}
                onChange={(e) => setKaggleSlug(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-sky-500 focus:outline-none"
                required
              />
            </div>
            <div>
              <label className="block text-xs font-semibold text-slate-700">Display Name</label>
              <input
                type="text"
                value={kaggleName}
                onChange={(e) => setKaggleName(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-sky-500 focus:outline-none"
              />
            </div>
            <button
              type="submit"
              disabled={busy}
              className="inline-flex items-center gap-2 whitespace-nowrap rounded-lg bg-sky-600 px-4 py-2 text-sm font-semibold text-white hover:bg-sky-700 disabled:opacity-50"
            >
              <CloudDownload className="h-4 w-4" />
              <span>{busy ? 'Downloading...' : 'Download from Kaggle'}</span>
            </button>
          </div>
        </form>

        {/* Manual Upload Card */}
        <form onSubmit={handleManualUpload} className="rounded-xl border border-slate-200 bg-white p-6 shadow-xs">
          <div className="flex items-center gap-2.5 text-slate-900">
            <Upload className="h-5 w-5 text-amber-600" />
            <h2 className="font-display text-base font-bold">Manual CSV / ZIP / Excel Upload</h2>
          </div>
          <p className="mt-1.5 text-xs text-slate-600">
            Upload a ZIP archive or select multiple CSV/XLSX files (e.g., <span className="font-mono-num">Plant_1_Generation_Data.csv</span> + <span className="font-mono-num">Plant_1_Weather_Sensor_Data.csv</span>). Roles are auto-detected.
          </p>
          <div className="mt-4 space-y-3">
            <div>
              <label className="block text-xs font-semibold text-slate-700">Dataset Name (optional)</label>
              <input
                type="text"
                placeholder="e.g. Kaggle Plant 1 & 2 Solar Bundle"
                value={uploadName}
                onChange={(e) => setUploadName(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-sky-500 focus:outline-none"
              />
            </div>
            <div>
              <label className="block text-xs font-semibold text-slate-700">Select CSV, ZIP, or XLSX Files</label>
              <input
                type="file"
                multiple
                accept=".csv,.zip,.xlsx,.xls"
                onChange={(e) => setSelectedFiles(Array.from(e.target.files ?? []))}
                className="mt-1 block w-full text-sm text-slate-600 file:mr-3 file:rounded-lg file:border-0 file:bg-slate-100 file:px-3 file:py-2 file:text-xs file:font-semibold file:text-slate-700 hover:file:bg-slate-200"
              />
              {selectedFiles.length > 0 && (
                <p className="mt-1 text-xs text-slate-500">
                  {selectedFiles.length} file(s) ready: {selectedFiles.map((f) => f.name).join(', ')}
                </p>
              )}
            </div>
            <button
              type="submit"
              disabled={busy}
              className="inline-flex items-center gap-2 whitespace-nowrap rounded-lg bg-[#0B1528] px-4 py-2 text-sm font-semibold text-white hover:bg-slate-800 disabled:opacity-50"
            >
              <Upload className="h-4 w-4" />
              <span>{busy ? 'Processing Upload...' : 'Upload & Inspect Dataset'}</span>
            </button>
          </div>
        </form>
      </div>

      {/* Stored Datasets Table */}
      <div className="rounded-xl border border-slate-200 bg-white shadow-xs">
        <div className="flex items-center justify-between border-b border-slate-200 px-6 py-4">
          <div className="flex items-center gap-2">
            <Database className="h-4 w-4 text-slate-500" />
            <h3 className="font-display text-sm font-bold text-slate-900">Registered Historical Datasets</h3>
          </div>
          <span className="font-mono-num text-xs text-slate-500">{safeDatasets.length} dataset(s)</span>
        </div>

        {loading ? (
          <div className="p-8 text-center text-sm text-slate-500">Loading datasets...</div>
        ) : safeDatasets.length === 0 ? (
          <div className="p-8 text-center text-sm text-slate-500">
            No historical datasets uploaded yet. Download from Kaggle or upload CSV/ZIP/Excel files above.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-slate-200 bg-slate-50 text-xs font-semibold uppercase tracking-wider text-slate-500">
                <tr>
                  <th className="px-5 py-3">Dataset</th>
                  <th className="px-4 py-3">Source</th>
                  <th className="px-4 py-3">Plants</th>
                  <th className="px-4 py-3">Records</th>
                  <th className="px-4 py-3">Date Range</th>
                  <th className="px-4 py-3">Detected Columns</th>
                  <th className="px-4 py-3">Status</th>
                  <th className="px-4 py-3 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200">
                {safeDatasets.map((ds) => {
                  const features = ensureArrayPayload<string>(ds.available_features);
                  return (
                    <tr key={ds.id} className="hover:bg-slate-50/70">
                      <td className="px-5 py-3.5 font-semibold text-slate-900">
                        <div>{ds.name}</div>
                        <div className="text-xs font-normal text-slate-500">ID #{ds.id} &bull; {ds.file_role}</div>
                      </td>
                      <td className="px-4 py-3.5 text-xs text-slate-600">{ds.source}</td>
                      <td className="px-4 py-3.5 text-xs text-slate-700">{ds.plant_label || 'Plant 1'}</td>
                      <td className="font-mono-num px-4 py-3.5 text-xs font-semibold text-slate-900">
                        {(ds.record_count ?? 0).toLocaleString()}
                      </td>
                      <td className="font-mono-num px-4 py-3.5 text-xs text-slate-600">
                        {ds.date_start ? ds.date_start.slice(0, 10) : '—'} to {ds.date_end ? ds.date_end.slice(0, 10) : '—'}
                      </td>
                      <td className="px-4 py-3.5 text-xs text-slate-600">
                        <span className="font-mono-num">{features.slice(0, 5).join(', ')}</span>
                        {features.length > 5 ? ` (+${features.length - 5})` : ''}
                      </td>
                      <td className="px-4 py-3.5">
                        <span className="inline-flex whitespace-nowrap rounded-md border border-slate-200 bg-slate-100 px-2 py-0.5 text-xs font-semibold text-slate-700">
                          {ds.status}
                        </span>
                      </td>
                      <td className="px-4 py-3.5 text-right">
                        <button
                          type="button"
                          onClick={() => handleDelete(ds.id)}
                          disabled={busy}
                          className="inline-flex items-center gap-1 rounded-md border border-rose-200 px-2.5 py-1 text-xs font-medium text-rose-700 hover:bg-rose-50"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                          <span>Remove</span>
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
