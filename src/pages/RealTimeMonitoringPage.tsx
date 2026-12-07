import { useCallback, useEffect, useState } from 'react';
import { CloudSun, Play, Radio, Send, Square, Wifi } from 'lucide-react';
import { PageHeader } from '../components/PageHeader';
import { useLiveSocket } from '../hooks/useLiveSocket';
import { ensureArrayPayload, extractApiError, solarApi } from '../services/api';
import type { ModelRunRecord, RealtimeStatusPayload } from '../types/solar';

export function RealTimeMonitoringPage() {
  const [status, setStatus] = useState<RealtimeStatusPayload | null>(null);
  const [models, setModels] = useState<ModelRunRecord[]>([]);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  // REST manual reading form
  const [plantId, setPlantId] = useState('Plant 1');
  const [sourceKey, setSourceKey] = useState('Inverter_1');
  const [ambientTemp, setAmbientTemp] = useState(29.5);
  const [moduleTemp, setModuleTemp] = useState(41.2);
  const [irradiation, setIrradiation] = useState(0.74);
  const [acPowerKw, setAcPowerKw] = useState(310.5);

  // MQTT broker form
  const [brokerHost, setBrokerHost] = useState('test.mosquitto.org');
  const [brokerPort, setBrokerPort] = useState(1883);
  const [mqttTopic, setMqttTopic] = useState('solar/plant1/telemetry');

  // Weather API form
  const [lat, setLat] = useState(13.0827);
  const [lon, setLon] = useState(80.2707);

  const loadStatus = useCallback(async () => {
    try {
      const [st, mHist] = await Promise.all([solarApi.getRealtimeStatus(), solarApi.getModelsHistory()]);
      setStatus(st);
      setModels(ensureArrayPayload<ModelRunRecord>(mHist).filter((m) => m.status === 'completed'));
    } catch (err) {
      setError(extractApiError(err, 'Failed to load real-time status'));
    }
  }, []);

  useEffect(() => {
    loadStatus();
  }, [loadStatus]);

  const handleWsMsg = useCallback(() => {
    loadStatus();
  }, [loadStatus]);

  const { connected: wsConnected } = useLiveSocket(handleWsMsg);

  const handleSwitchModel = async (id: number) => {
    setBusy(true);
    try {
      await solarApi.selectActiveModel(id);
      setMessage('Switched active live inference model without retraining.');
      await loadStatus();
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setBusy(false);
    }
  };

  const handleRestIngest = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const res = await solarApi.ingestRealtimeMeasurement({
        timestamp: new Date().toISOString().slice(0, 19).replace('T', ' '),
        plant_id: plantId,
        source_key: sourceKey,
        ambient_temperature: ambientTemp,
        module_temperature: moduleTemp,
        irradiation,
        ac_power_kw: acPowerKw,
        source_type: 'REST',
        data_mode: 'LIVE',
      });
      setMessage(
        res.forecast
          ? `LIVE reading ingested & forecast generated: ${res.forecast.predicted_power_kw} kW`
          : `LIVE reading buffered (${res.buffer_count}/${res.required_lookback} steps needed for forecast).`,
      );
      await loadStatus();
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setBusy(false);
    }
  };

  const handleMqttConnect = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await solarApi.connectMqtt({
        broker_host: brokerHost,
        broker_port: brokerPort,
        topic: mqttTopic,
        plant_id: plantId,
        source_key: sourceKey,
      });
      setMessage(`Connected to MQTT broker ${brokerHost}:${brokerPort}`);
      await loadStatus();
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setBusy(false);
    }
  };

  const handleWeatherFetch = async () => {
    setBusy(true);
    setError(null);
    try {
      const res = await solarApi.fetchWeatherApiNow({
        latitude: lat,
        longitude: lon,
        plant_id: plantId,
        source_key: 'Weather_API_Station',
      });
      setMessage(`Fetched Open-Meteo live irradiance (${res.irradiation} kW/m²) & ingested reading.`);
      await loadStatus();
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setBusy(false);
    }
  };

  const handleSimToggle = async () => {
    setBusy(true);
    setError(null);
    try {
      if (status?.simulation_running) {
        await solarApi.stopSimulation();
        setMessage('Simulation stream stopped.');
      } else {
        await solarApi.startSimulation({
          plant_id: plantId,
          source_key: 'Simulated_Inverter',
          interval_seconds: 2.0,
          seed_lookback: true,
        });
        setMessage('Simulation mode started (explicitly tagged SIMULATED).');
      }
      await loadStatus();
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setBusy(false);
    }
  };

  const activeModel = status?.active_model;
  const buffers = ensureArrayPayload<RealtimeStatusPayload['buffers'][number]>(status?.buffers);
  const recentMeas = ensureArrayPayload<RealtimeStatusPayload['recent_measurements'][number]>(status?.recent_measurements);

  return (
    <div>
      <PageHeader
        title="Real-Time Sensor, MQTT, Weather API & Telemetry Monitor"
        subtitle="Ingest genuine inverter measurements via REST/MQTT/Open-Meteo or run an explicitly tagged SIMULATED stream using any trained model."
        modeTag={status?.simulation_running ? 'SIMULATED' : 'LIVE'}
        actions={
          <div className="flex items-center gap-2">
            <span className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700">
              <Wifi className={`h-3.5 w-3.5 ${wsConnected ? 'text-emerald-600' : 'text-slate-400'}`} />
              <span>WS {wsConnected ? 'Connected' : 'Reconnecting'}</span>
            </span>
          </div>
        }
      />

      {error && (
        <div className="mb-6 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">{error}</div>
      )}
      {message && (
        <div className="mb-6 rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-3 text-sm text-emerald-800">{message}</div>
      )}

      {/* Active Inference Model Selector */}
      <div className="mb-6 flex flex-col justify-between gap-4 rounded-xl border border-slate-200 bg-white p-5 shadow-xs sm:flex-row sm:items-center">
        <div>
          <div className="text-xs font-semibold uppercase text-slate-500">Active Real-Time Forecasting Model</div>
          <div className="mt-1 text-base font-bold text-slate-900">
            {activeModel ? `${activeModel.architecture} (${activeModel.version_tag})` : 'No trained model active yet'}
          </div>
          {activeModel && (
            <div className="font-mono-num text-xs text-slate-600">
              Lookback: {activeModel.lookback_steps} steps &bull; Test MAE: {activeModel.test_mae ?? '—'} kW
            </div>
          )}
        </div>
        <select
          value={activeModel?.id ?? ''}
          onChange={(e) => e.target.value && handleSwitchModel(Number(e.target.value))}
          disabled={busy || models.length === 0}
          className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm"
        >
          {models.length === 0 && <option value="">Train a model first</option>}
          {models.map((m) => (
            <option key={m.id} value={m.id}>
              {m.architecture} (#{m.id}) {m.evaluation ? `- MAE ${m.evaluation.test_mae} kW` : ''}
            </option>
          ))}
        </select>
      </div>

      {/* 3 Telemetry Ingestion Cards */}
      <div className="mb-6 grid grid-cols-1 gap-6 lg:grid-cols-3">
        {/* REST Sensor Ingest */}
        <form onSubmit={handleRestIngest} className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="mb-3 flex items-center gap-2 font-display text-sm font-bold text-slate-900">
            <Send className="h-4 w-4 text-sky-600" />
            <span>REST Inverter / Sensor Ingest</span>
          </div>
          <div className="grid grid-cols-2 gap-2.5 text-xs">
            <div>
              <label className="font-semibold text-slate-600">Plant ID</label>
              <input value={plantId} onChange={(e) => setPlantId(e.target.value)} className="mt-1 w-full rounded border border-slate-300 px-2.5 py-1.5" />
            </div>
            <div>
              <label className="font-semibold text-slate-600">Source Key</label>
              <input value={sourceKey} onChange={(e) => setSourceKey(e.target.value)} className="mt-1 w-full rounded border border-slate-300 px-2.5 py-1.5" />
            </div>
            <div>
              <label className="font-semibold text-slate-600">Ambient (&deg;C)</label>
              <input type="number" step="0.1" value={ambientTemp} onChange={(e) => setAmbientTemp(Number(e.target.value))} className="font-mono-num mt-1 w-full rounded border border-slate-300 px-2.5 py-1.5" />
            </div>
            <div>
              <label className="font-semibold text-slate-600">Module (&deg;C)</label>
              <input type="number" step="0.1" value={moduleTemp} onChange={(e) => setModuleTemp(Number(e.target.value))} className="font-mono-num mt-1 w-full rounded border border-slate-300 px-2.5 py-1.5" />
            </div>
            <div>
              <label className="font-semibold text-slate-600">Irradiation (kW/m²)</label>
              <input type="number" step="0.01" value={irradiation} onChange={(e) => setIrradiation(Number(e.target.value))} className="font-mono-num mt-1 w-full rounded border border-slate-300 px-2.5 py-1.5" />
            </div>
            <div>
              <label className="font-semibold text-slate-600">AC Power (kW)</label>
              <input type="number" step="0.1" value={acPowerKw} onChange={(e) => setAcPowerKw(Number(e.target.value))} className="font-mono-num mt-1 w-full rounded border border-slate-300 px-2.5 py-1.5" />
            </div>
          </div>
          <button
            type="submit"
            disabled={busy}
            className="mt-4 w-full rounded-lg bg-[#0B1528] px-4 py-2 text-xs font-semibold text-white hover:bg-slate-800"
          >
            Send Live Reading
          </button>
        </form>

        {/* MQTT Broker */}
        <form onSubmit={handleMqttConnect} className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="mb-3 flex items-center justify-between">
            <div className="flex items-center gap-2 font-display text-sm font-bold text-slate-900">
              <Radio className="h-4 w-4 text-emerald-600" />
              <span>MQTT IoT Broker</span>
            </div>
            <span className="text-[11px] font-semibold uppercase text-slate-500">
              {status?.mqtt_connected ? 'CONNECTED' : 'DISCONNECTED'}
            </span>
          </div>
          <div className="space-y-2.5 text-xs">
            <div>
              <label className="font-semibold text-slate-600">Broker Host</label>
              <input value={brokerHost} onChange={(e) => setBrokerHost(e.target.value)} className="mt-1 w-full rounded border border-slate-300 px-2.5 py-1.5" />
            </div>
            <div className="grid grid-cols-2 gap-2">
              <div>
                <label className="font-semibold text-slate-600">Port</label>
                <input type="number" value={brokerPort} onChange={(e) => setBrokerPort(Number(e.target.value))} className="font-mono-num mt-1 w-full rounded border border-slate-300 px-2.5 py-1.5" />
              </div>
              <div>
                <label className="font-semibold text-slate-600">Topic</label>
                <input value={mqttTopic} onChange={(e) => setMqttTopic(e.target.value)} className="mt-1 w-full rounded border border-slate-300 px-2.5 py-1.5" />
              </div>
            </div>
          </div>
          <div className="mt-4 flex gap-2">
            <button type="submit" disabled={busy} className="flex-1 rounded-lg bg-emerald-600 px-3 py-2 text-xs font-semibold text-white hover:bg-emerald-700">
              Connect MQTT
            </button>
            {status?.mqtt_connected && (
              <button
                type="button"
                onClick={() => solarApi.disconnectMqtt().then(loadStatus)}
                className="rounded-lg border border-slate-300 px-3 py-2 text-xs font-semibold text-slate-700"
              >
                Disconnect
              </button>
            )}
          </div>
        </form>

        {/* Live Weather API & Explicit Simulation */}
        <div className="flex flex-col justify-between rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div>
            <div className="mb-3 flex items-center gap-2 font-display text-sm font-bold text-slate-900">
              <CloudSun className="h-4 w-4 text-amber-500" />
              <span>Open-Meteo Weather &amp; Simulator</span>
            </div>
            <div className="grid grid-cols-2 gap-2 text-xs">
              <div>
                <label className="font-semibold text-slate-600">Latitude</label>
                <input type="number" step="0.001" value={lat} onChange={(e) => setLat(Number(e.target.value))} className="font-mono-num mt-1 w-full rounded border border-slate-300 px-2 py-1.5" />
              </div>
              <div>
                <label className="font-semibold text-slate-600">Longitude</label>
                <input type="number" step="0.001" value={lon} onChange={(e) => setLon(Number(e.target.value))} className="font-mono-num mt-1 w-full rounded border border-slate-300 px-2 py-1.5" />
              </div>
            </div>
            <button
              type="button"
              onClick={handleWeatherFetch}
              disabled={busy}
              className="mt-3 w-full rounded-lg border border-sky-600 bg-sky-50 px-3 py-2 text-xs font-semibold text-sky-700 hover:bg-sky-100"
            >
              Fetch Open-Meteo Now (LIVE)
            </button>
          </div>

          <div className="mt-4 border-t border-slate-100 pt-3">
            <button
              type="button"
              onClick={handleSimToggle}
              disabled={busy}
              className={`inline-flex w-full items-center justify-center gap-2 rounded-lg px-3 py-2 text-xs font-semibold text-white ${
                status?.simulation_running ? 'bg-rose-600 hover:bg-rose-700' : 'bg-amber-600 hover:bg-amber-700'
              }`}
            >
              {status?.simulation_running ? <Square className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
              <span>{status?.simulation_running ? 'Stop Simulated Stream' : 'Start Demo Simulation (SIMULATED)'}</span>
            </button>
          </div>
        </div>
      </div>

      {/* Lookback Buffer Readiness & Stream Table */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <h3 className="font-display mb-3 text-sm font-bold text-slate-900">Rolling Lookback Buffers</h3>
          {buffers.length === 0 ? (
            <p className="text-xs text-slate-500">Send telemetry or start simulation to populate lookback buffers.</p>
          ) : (
            <div className="space-y-2.5">
              {buffers.map((b, idx) => (
                <div key={idx} className="rounded-lg border border-slate-100 bg-slate-50 p-3 text-xs">
                  <div className="flex justify-between font-semibold text-slate-900">
                    <span>{b.plant_id} / {b.source_key}</span>
                    <span className={b.ready ? 'text-emerald-700' : 'text-amber-700'}>
                      {b.ready ? 'READY' : 'WARMING UP'}
                    </span>
                  </div>
                  <div className="font-mono-num mt-1 text-slate-600">
                    {b.buffered_steps} / {b.required_steps} steps buffered
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs lg:col-span-2">
          <h3 className="font-display mb-3 text-sm font-bold text-slate-900">Recent Telemetry Stream</h3>
          <div className="max-h-72 overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-200 bg-slate-50 font-semibold uppercase text-slate-500">
                <tr>
                  <th className="px-3 py-2">Mode</th>
                  <th className="px-3 py-2">Source</th>
                  <th className="px-3 py-2">Timestamp</th>
                  <th className="px-3 py-2">Irrad</th>
                  <th className="px-3 py-2">Temp (&deg;C)</th>
                  <th className="px-3 py-2">AC (kW)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {recentMeas.map((m) => (
                  <tr key={m.id}>
                    <td className="px-3 py-2">
                      <span
                        className={`rounded px-1.5 py-0.5 text-[10px] font-bold ${
                          m.data_mode === 'LIVE' ? 'bg-emerald-100 text-emerald-800' : 'bg-amber-100 text-amber-800'
                        }`}
                      >
                        {m.data_mode}
                      </span>
                    </td>
                    <td className="px-3 py-2">{m.source_type}</td>
                    <td className="font-mono-num px-3 py-2">{m.timestamp}</td>
                    <td className="font-mono-num px-3 py-2">{m.irradiation ?? '—'}</td>
                    <td className="font-mono-num px-3 py-2">{m.module_temperature ?? '—'}</td>
                    <td className="font-mono-num px-3 py-2 font-semibold">{m.ac_power_kw ?? '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
