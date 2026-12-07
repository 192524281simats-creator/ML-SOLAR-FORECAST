import { useEffect, useState } from 'react';
import { Save } from 'lucide-react';
import { PageHeader } from '../components/PageHeader';
import { extractApiError, solarApi } from '../services/api';
import type { AppSettings } from '../types/solar';

export function SettingsPage() {
  const [settings, setSettings] = useState<AppSettings>({
    default_lookback_steps: 24,
    interval_minutes: 15,
    low_generation_threshold_kw: 20,
    weather_latitude: 13.0827,
    weather_longitude: 80.2707,
  });
  const [kaggleConfigured, setKaggleConfigured] = useState(false);
  const [busy, setBusy] = useState(false);
  const [savedMsg, setSavedMsg] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    solarApi
      .getSettings()
      .then((res) => {
        if (res.settings) setSettings(res.settings);
        setKaggleConfigured(Boolean(res.kaggle_configured));
      })
      .catch((err) => setError(extractApiError(err)));
  }, []);

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setSavedMsg(null);
    setError(null);
    try {
      const updated = await solarApi.updateSettings(settings);
      if (updated) setSettings(updated);
      setSavedMsg('System parameters saved.');
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div>
      <PageHeader
        title="System Settings & Environment"
        subtitle="Configure default sequence parameters, alert thresholds, weather coordinates, and inspect server-side Kaggle status."
      />

      {error && (
        <div className="mb-6 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">{error}</div>
      )}
      {savedMsg && (
        <div className="mb-6 rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-3 text-sm text-emerald-800">{savedMsg}</div>
      )}

      <form onSubmit={handleSave} className="space-y-6 rounded-xl border border-slate-200 bg-white p-6 shadow-xs">
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
          <div>
            <label className="block text-xs font-semibold text-slate-700">Default Lookback Steps</label>
            <input
              type="number"
              min={4}
              max={96}
              value={settings.default_lookback_steps}
              onChange={(e) => setSettings({ ...settings, default_lookback_steps: Number(e.target.value) })}
              className="font-mono-num mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
            />
          </div>
          <div>
            <label className="block text-xs font-semibold text-slate-700">Interval (Minutes)</label>
            <input
              type="number"
              min={5}
              max={60}
              value={settings.interval_minutes}
              onChange={(e) => setSettings({ ...settings, interval_minutes: Number(e.target.value) })}
              className="font-mono-num mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
            />
          </div>
          <div>
            <label className="block text-xs font-semibold text-slate-700">Low-Generation Alert (kW)</label>
            <input
              type="number"
              min={0}
              value={settings.low_generation_threshold_kw}
              onChange={(e) => setSettings({ ...settings, low_generation_threshold_kw: Number(e.target.value) })}
              className="font-mono-num mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
            />
          </div>
          <div>
            <label className="block text-xs font-semibold text-slate-700">Default Latitude</label>
            <input
              type="number"
              step="0.0001"
              value={settings.weather_latitude}
              onChange={(e) => setSettings({ ...settings, weather_latitude: Number(e.target.value) })}
              className="font-mono-num mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
            />
          </div>
          <div>
            <label className="block text-xs font-semibold text-slate-700">Default Longitude</label>
            <input
              type="number"
              step="0.0001"
              value={settings.weather_longitude}
              onChange={(e) => setSettings({ ...settings, weather_longitude: Number(e.target.value) })}
              className="font-mono-num mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
            />
          </div>
          <div>
            <label className="block text-xs font-semibold text-slate-700">Server-Side Kaggle API</label>
            <div className="mt-2 text-xs font-semibold text-slate-700">
              {kaggleConfigured ? 'Configured on Server Environment' : 'Not Configured (Use Manual CSV/ZIP Upload)'}
            </div>
          </div>
        </div>

        <div className="flex justify-end border-t border-slate-100 pt-4">
          <button
            type="submit"
            disabled={busy}
            className="inline-flex items-center gap-2 whitespace-nowrap rounded-lg bg-[#0B1528] px-5 py-2 text-sm font-semibold text-white hover:bg-slate-800"
          >
            <Save className="h-4 w-4" />
            <span>{busy ? 'Saving...' : 'Save Settings'}</span>
          </button>
        </div>
      </form>
    </div>
  );
}
