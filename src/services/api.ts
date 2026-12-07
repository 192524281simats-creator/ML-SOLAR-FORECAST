import axios from 'axios';
import type {
  AppSettings,
  ArchitectureDescriptor,
  ComparisonPayload,
  DatasetRecord,
  GeneratedReportRow,
  HealthCheckReport,
  HistoricalForecastResponse,
  ModelRunRecord,
  PredictionHistoryRow,
  RealtimeStatusPayload,
} from '../types/solar';

export const apiClient = axios.create({
  baseURL: '/api',
  timeout: 120000,
});

export function ensureArrayPayload<T>(value: unknown): T[] {
  return Array.isArray(value) ? (value as T[]) : [];
}

export function extractApiError(err: unknown, fallback = 'Request failed'): string {
  if (axios.isAxiosError(err)) {
    const detail = err.response?.data?.detail;
    if (typeof detail === 'string' && detail.trim()) return detail;
    if (err.message) return err.message;
  }
  if (err instanceof Error && err.message) return err.message;
  return fallback;
}

export const solarApi = {
  async getHealth() {
    const { data } = await apiClient.get('/health');
    return data;
  },

  async getDashboardSummary() {
    const { data } = await apiClient.get('/dashboard/summary');
    return data;
  },

  async listDatasets(): Promise<DatasetRecord[]> {
    const { data } = await apiClient.get('/datasets');
    return ensureArrayPayload<DatasetRecord>(data?.datasets);
  },

  async downloadKaggleDataset(datasetSlug: string, name?: string) {
    const { data } = await apiClient.post('/datasets/kaggle-download', {
      dataset_slug: datasetSlug,
      name,
    });
    return data;
  },

  async uploadDatasetFiles(files: File[], name?: string) {
    const formData = new FormData();
    files.forEach((f) => formData.append('files', f));
    if (name) formData.append('name', name);
    const { data } = await apiClient.post('/datasets/upload', formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
    });
    return data;
  },

  async deleteDataset(datasetId: number) {
    const { data } = await apiClient.delete(`/datasets/${datasetId}`);
    return data;
  },

  async getHealthCheck(datasetId: number): Promise<HealthCheckReport> {
    const { data } = await apiClient.get(`/datasets/${datasetId}/health-check`);
    return {
      ...data,
      plant_ids: ensureArrayPayload<string>(data?.plant_ids),
      detected_columns: ensureArrayPayload<string>(data?.detected_columns),
      checks: ensureArrayPayload(data?.checks),
      recommendations: ensureArrayPayload<string>(data?.recommendations),
      missing_values: data?.missing_values ?? {},
      outlier_summary: data?.outlier_summary ?? {},
    };
  },

  async preprocessDataset(datasetId: number, payload: Record<string, unknown>) {
    const { data } = await apiClient.post(`/datasets/${datasetId}/preprocess`, payload);
    return data;
  },

  async getDatasetAnalytics(datasetId: number, lowGenThresholdKw = 20) {
    const { data } = await apiClient.get(`/datasets/${datasetId}/analytics`, {
      params: { low_gen_threshold_kw: lowGenThresholdKw },
    });
    return {
      ...data,
      plant_comparison: ensureArrayPayload(data?.plant_comparison),
      hourly_profile: ensureArrayPayload(data?.hourly_profile),
      time_series_sample: ensureArrayPayload(data?.time_series_sample),
      low_generation_alerts: ensureArrayPayload(data?.low_generation_alerts),
    };
  },

  async getArchitectures(params?: Record<string, number>): Promise<{
    supported_algorithms: { key: string; label: string; full_name: string }[];
    architectures: Record<string, ArchitectureDescriptor>;
  }> {
    const { data } = await apiClient.get('/models/architecture', { params });
    return {
      supported_algorithms: ensureArrayPayload(data?.supported_algorithms),
      architectures: data?.architectures ?? {},
    };
  },

  async trainSingleAlgorithm(payload: Record<string, unknown>) {
    const { data } = await apiClient.post('/models/train', payload);
    return data;
  },

  async trainAllAlgorithms(payload: Record<string, unknown>) {
    const { data } = await apiClient.post('/models/train-all', payload);
    return data;
  },

  async getTrainingStatus(params?: { batch_id?: string; training_id?: number }): Promise<ModelRunRecord[]> {
    const { data } = await apiClient.get('/models/training-status', { params });
    return ensureArrayPayload<ModelRunRecord>(data?.runs);
  },

  async getModelsHistory(): Promise<ModelRunRecord[]> {
    const { data } = await apiClient.get('/models/history');
    return ensureArrayPayload<ModelRunRecord>(data?.models);
  },

  async getModelComparison(params?: { dataset_id?: number; batch_id?: string }): Promise<ComparisonPayload> {
    const { data } = await apiClient.get('/models/comparison', { params });
    return {
      ...data,
      has_runs: Boolean(data?.has_runs),
      evaluation_complete: Boolean(data?.evaluation_complete),
      algorithms: ensureArrayPayload(data?.algorithms),
      trade_off_notes: ensureArrayPayload<string>(data?.trade_off_notes),
      ann_gru_research: ensureArrayPayload(data?.ann_gru_research),
      aligned_predictions: ensureArrayPayload(data?.aligned_predictions),
    };
  },

  async selectActiveModel(modelId: number) {
    const { data } = await apiClient.post('/models/select', { model_id: modelId });
    return data;
  },

  async getEvaluationOverview(modelId?: number) {
    const { data } = await apiClient.get('/evaluation/overview', {
      params: modelId ? { model_id: modelId } : undefined,
    });
    return {
      selected_model: data?.selected_model ?? null,
      available_models: ensureArrayPayload<ModelRunRecord>(data?.available_models),
      live_metrics: data?.live_metrics ?? { count: 0, mae: null, rmse: null, r2: null },
    };
  },

  async runHistoricalForecast(payload: Record<string, unknown>): Promise<HistoricalForecastResponse> {
    const { data } = await apiClient.post('/forecast/historical', payload);
    return {
      ...data,
      predictions: ensureArrayPayload(data?.predictions),
    };
  },

  async getRealtimeStatus(): Promise<RealtimeStatusPayload> {
    const { data } = await apiClient.get('/realtime/status');
    return {
      ...data,
      connections: ensureArrayPayload(data?.connections),
      buffers: ensureArrayPayload(data?.buffers),
      recent_measurements: ensureArrayPayload(data?.recent_measurements),
      recent_predictions: ensureArrayPayload(data?.recent_predictions),
      live_metrics: data?.live_metrics ?? { count: 0, mae: null, rmse: null, r2: null },
    };
  },

  async ingestRealtimeMeasurement(payload: Record<string, unknown>) {
    const { data } = await apiClient.post('/realtime/ingest', payload);
    return data;
  },

  async connectMqtt(payload: Record<string, unknown>) {
    const { data } = await apiClient.post('/realtime/mqtt/connect', payload);
    return data;
  },

  async disconnectMqtt() {
    const { data } = await apiClient.post('/realtime/mqtt/disconnect');
    return data;
  },

  async fetchWeatherApiNow(payload: Record<string, unknown>) {
    const { data } = await apiClient.post('/realtime/weather-api/fetch-now', payload);
    return data;
  },

  async startSimulation(payload: Record<string, unknown>) {
    const { data } = await apiClient.post('/realtime/simulation/start', payload);
    return data;
  },

  async stopSimulation() {
    const { data } = await apiClient.post('/realtime/simulation/stop');
    return data;
  },

  async getPredictionHistory(mode?: string, limit = 150): Promise<PredictionHistoryRow[]> {
    const { data } = await apiClient.get('/predictions/history', {
      params: { mode, limit },
    });
    return ensureArrayPayload<PredictionHistoryRow>(data?.predictions);
  },

  async listReports(): Promise<GeneratedReportRow[]> {
    const { data } = await apiClient.get('/reports');
    return ensureArrayPayload<GeneratedReportRow>(data?.reports);
  },

  async generateReport(payload: Record<string, unknown>): Promise<GeneratedReportRow> {
    const { data } = await apiClient.post('/reports/generate', payload);
    return data?.report;
  },

  async getSettings(): Promise<{
    settings: AppSettings;
    kaggle_configured: boolean;
    default_kaggle_slug: string;
  }> {
    const { data } = await apiClient.get('/settings');
    return data;
  },

  async updateSettings(payload: Partial<AppSettings>): Promise<AppSettings> {
    const { data } = await apiClient.put('/settings', payload);
    return data?.settings;
  },
};
