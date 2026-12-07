import { useCallback, useEffect, useState } from 'react';
import { Download, FileSpreadsheet } from 'lucide-react';
import { PageHeader } from '../components/PageHeader';
import { ensureArrayPayload, extractApiError, solarApi } from '../services/api';
import type { GeneratedReportRow } from '../types/solar';

export function ReportsPage() {
  const [reports, setReports] = useState<GeneratedReportRow[]>([]);
  const [reportType, setReportType] = useState('comparison');
  const [fileFormat, setFileFormat] = useState('xlsx');
  const [title, setTitle] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadReports = useCallback(async () => {
    try {
      const list = await solarApi.listReports();
      setReports(ensureArrayPayload<GeneratedReportRow>(list));
    } catch (err) {
      setError(extractApiError(err));
    }
  }, []);

  useEffect(() => {
    loadReports();
  }, [loadReports]);

  const handleGenerate = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await solarApi.generateReport({
        report_type: reportType,
        file_format: fileFormat,
        title: title || undefined,
      });
      setTitle('');
      await loadReports();
    } catch (err) {
      setError(extractApiError(err, 'Failed to generate report'));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div>
      <PageHeader
        title="Reports & Academic Exports"
        subtitle="Generate multi-sheet Excel workbooks with embedded Matplotlib benchmark charts, ReportLab PDFs, and CSV datasets."
      />

      {error && (
        <div className="mb-6 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">{error}</div>
      )}

      <form onSubmit={handleGenerate} className="mb-6 rounded-xl border border-slate-200 bg-white p-6 shadow-xs">
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
          <div>
            <label className="block text-xs font-semibold text-slate-700">Report Type</label>
            <select
              value={reportType}
              onChange={(e) => setReportType(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
            >
              <option value="comparison">5-Algorithm Benchmark Comparison</option>
              <option value="evaluation">Model Evaluation Summary</option>
              <option value="historical_forecast">Historical Forecast Log</option>
              <option value="live_monitoring">Live Telemetry &amp; Predictions</option>
              <option value="preprocessing">Preprocessing Runs Summary</option>
            </select>
          </div>
          <div>
            <label className="block text-xs font-semibold text-slate-700">Format</label>
            <select
              value={fileFormat}
              onChange={(e) => setFileFormat(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
            >
              <option value="xlsx">Excel Workbook (.xlsx)</option>
              <option value="pdf">PDF Document (.pdf)</option>
              <option value="csv">CSV Table (.csv)</option>
            </select>
          </div>
          <div>
            <label className="block text-xs font-semibold text-slate-700">Custom Title (optional)</label>
            <input
              type="text"
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              placeholder="e.g. Final Benchmark Report"
              className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
            />
          </div>
        </div>
        <div className="mt-4 flex justify-end border-t border-slate-100 pt-4">
          <button
            type="submit"
            disabled={busy}
            className="inline-flex items-center gap-2 whitespace-nowrap rounded-lg bg-[#0B1528] px-5 py-2 text-sm font-semibold text-white hover:bg-slate-800 disabled:opacity-50"
          >
            <FileSpreadsheet className="h-4 w-4" />
            <span>{busy ? 'Generating...' : 'Generate Report'}</span>
          </button>
        </div>
      </form>

      <div className="rounded-xl border border-slate-200 bg-white shadow-xs">
        <div className="border-b border-slate-200 px-6 py-4">
          <h3 className="font-display text-sm font-bold text-slate-900">Generated Reports ({reports.length})</h3>
        </div>
        {reports.length === 0 ? (
          <div className="p-8 text-center text-sm text-slate-500">No reports generated yet.</div>
        ) : (
          <div className="divide-y divide-slate-200">
            {reports.map((r) => (
              <div key={r.id} className="flex flex-col justify-between gap-3 px-6 py-4 sm:flex-row sm:items-center">
                <div>
                  <div className="text-sm font-bold text-slate-900">{r.title}</div>
                  <div className="font-mono-num text-xs text-slate-500">
                    {r.report_type} &bull; .{r.file_format} &bull; {r.created_at?.slice(0, 19).replace('T', ' ')}
                  </div>
                </div>
                <a
                  href={r.download_url}
                  className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-lg border border-slate-300 bg-white px-3.5 py-1.5 text-xs font-semibold text-slate-800 hover:bg-slate-50"
                >
                  <Download className="h-3.5 w-3.5" />
                  <span>Download .{r.file_format}</span>
                </a>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
