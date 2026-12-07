export type AlgorithmKey = 'ann' | 'gru' | 'lstm' | 'cnn_lstm' | 'hybrid_ann_gru';

export interface DatasetRecord {
  id: number;
  name: string;
  source: string;
  data_mode: 'HISTORICAL' | 'LIVE' | string;
  file_role: string;
  plant_label: string | null;
  record_count: number;
  date_start: string | null;
  date_end: string | null;
  available_features: string[];
  missing_summary: Record<string, number>;
  status: string;
  created_at: string | null;
}

export interface HealthCheckReport {
  dataset_id: number;
  dataset_name: string;
  data_mode: string;
  overall_status: string;
  total_records: number;
  plant_ids: string[];
  inverter_count: number;
  date_start: string | null;
  date_end: string | null;
  sampling_interval_minutes: number | null;
  missing_values: Record<string, number>;
  duplicate_timestamps: number;
  negative_power_count: number;
  outlier_summary: Record<string, { count: number; lower_bound: number; upper_bound: number; min: number; max: number }>;
  detected_columns: string[];
  unsupported_columns_note: string;
  checks: { check: string; status: string; detail: string }[];
  recommendations: string[];
}

export interface ModelEvaluationMetrics {
  train_mae: number;
  train_rmse: number;
  train_r2: number;
  train_mape: number | null;
  val_mae: number;
  val_rmse: number;
  val_r2: number;
  val_mape: number | null;
  test_mae: number;
  test_rmse: number;
  test_r2: number;
  test_mape: number | null;
  r2_score_pct: number | null;
  mape_excluded_zero_count: number;
  mape_evaluated_count: number;
  inference_time_ms: number | null;
  error_distribution: { bin_label: string; bin_mid: number; count: number }[];
  samples: { timestamp: string; plant: string; actual_kw: number; predicted_kw: number; error_kw: number }[];
}

export interface ModelRunRecord {
  id: number;
  dataset_id: number;
  preprocessing_run_id: number | null;
  experiment_batch_id: string | null;
  algorithm_key: AlgorithmKey | string;
  algorithm_label: string;
  version_tag: string;
  model_name: string;
  architecture: string;
  status: 'waiting' | 'queued' | 'running' | 'completed' | 'failed' | string;
  is_active: boolean;
  current_epoch: number;
  total_epochs: number;
  progress_pct: number;
  lookback_steps: number;
  parameter_count: number | null;
  target_column: string;
  feature_order: string[];
  hyperparameters: Record<string, number>;
  architecture_summary: ArchitectureDescriptor | null;
  history: { epoch: number; loss: number; val_loss: number; mae: number; val_mae: number }[];
  logs_text: string;
  error_message: string | null;
  training_duration_sec: number | null;
  started_at: string | null;
  completed_at: string | null;
  evaluation: ModelEvaluationMetrics | null;
}

export interface ArchitectureLayer {
  name: string;
  type: string;
  shape: string;
  details: string;
}

export interface ArchitectureDescriptor {
  algorithm_key: string;
  architecture_name: string;
  input_shape: number[];
  output_shape: number[];
  optimizer: string;
  loss: string;
  default_batch_size: number;
  max_epochs: number;
  early_stopping: boolean;
  model_checkpointing: boolean;
  estimated_parameters: number;
  layers: ArchitectureLayer[];
}

export interface ComparisonAlgorithmRow {
  model_id: number;
  version_tag: string;
  algorithm_key: string;
  algorithm_label: string;
  algorithm_full_name: string;
  status: string;
  raw_status: string;
  is_active: boolean;
  progress_pct: number;
  current_epoch: number;
  total_epochs: number;
  training_time_sec: number | null;
  inference_time_ms: number | null;
  parameter_count: number | null;
  lookback_steps: number;
  error_message: string | null;
  rank: number | null;
  train_mae: number | null;
  train_rmse: number | null;
  train_r2: number | null;
  val_mae: number | null;
  val_rmse: number | null;
  val_r2: number | null;
  test_mae: number | null;
  test_rmse: number | null;
  test_r2: number | null;
  r2_score_pct: number | null;
  test_mape: number | null;
  mape_excluded_zero_count: number;
  mape_evaluated_count: number;
  error_distribution: { bin_label: string; bin_mid: number; count: number }[];
}

export interface BestAlgorithmSummary {
  model_id: number;
  version_tag: string;
  algorithm_key: string;
  algorithm_name: string;
  algorithm_short: string;
  test_mae: number;
  test_rmse: number;
  test_r2: number;
  r2_score_pct: number;
  test_mape: number | null;
  mape_excluded_zero_count: number;
  training_time_sec: number | null;
  inference_time_ms: number | null;
  metrics_agree: boolean;
  selection_reason: string;
}

export interface AnnGruResearchComparison {
  baseline_key: string;
  baseline_label: string;
  comparison_title: string;
  baseline_mae: number;
  hybrid_mae: number;
  mae_delta_kw: number;
  mae_improvement_pct: number;
  baseline_rmse: number;
  hybrid_rmse: number;
  rmse_delta_kw: number;
  rmse_improvement_pct: number;
  baseline_r2: number;
  hybrid_r2: number;
  r2_delta: number;
  verdict: 'improved' | 'deteriorated' | 'mixed';
  summary: string;
}

export interface ComparisonPayload {
  has_runs: boolean;
  evaluation_complete: boolean;
  pending_algorithms?: string[];
  batch_id: string | null;
  dataset: {
    id: number;
    name: string;
    source: string;
    record_count: number;
    date_start: string | null;
    date_end: string | null;
    plant_label: string | null;
  } | null;
  preprocessing: {
    id: number;
    aggregation_mode: string;
    lookback_steps: number;
    interval_minutes: number;
    target_column: string;
    feature_order: string[];
    split_summary: Record<string, unknown>;
  } | null;
  algorithms: ComparisonAlgorithmRow[];
  best_algorithm: BestAlgorithmSummary | null;
  trade_off_notes: string[];
  ann_gru_research: AnnGruResearchComparison[];
  aligned_predictions: Array<Record<string, string | number | null>>;
}

export interface HistoricalForecastResponse {
  data_mode: string;
  model_id: number;
  model_name: string;
  algorithm_key: string;
  architecture: string;
  version_tag: string;
  dataset_id: number;
  dataset_name: string;
  plant_id: string;
  source_key: string;
  horizon_steps: number;
  interval_minutes: number;
  peak_predicted_kw: number;
  total_predicted_energy_kwh: number;
  horizon_mae_kw: number | null;
  horizon_rmse_kw: number | null;
  low_generation_alert_count: number;
  predictions: {
    step: number;
    timestamp: string;
    predicted_power_kw: number;
    actual_power_kw: number | null;
    abs_error_kw: number | null;
    ambient_temperature: number;
    module_temperature: number;
    irradiation: number;
    low_generation_alert: boolean;
  }[];
}

export interface RealtimeStatusPayload {
  active_model: {
    id: number;
    model_name: string;
    version_tag: string;
    algorithm_key: string;
    architecture: string;
    lookback_steps: number;
    test_mae: number | null;
    test_rmse: number | null;
    test_r2: number | null;
  } | null;
  mqtt_connected: boolean;
  simulation_running: boolean;
  connections: {
    source_type: string;
    status: string;
    last_message_at: string | null;
    last_error: string | null;
  }[];
  buffers: {
    plant_id: string;
    source_key: string;
    buffered_steps: number;
    required_steps: number;
    ready: boolean;
  }[];
  recent_measurements: {
    id: number;
    data_mode: string;
    source_type: string;
    plant_id: string;
    source_key: string;
    timestamp: string;
    ambient_temperature: number | null;
    module_temperature: number | null;
    irradiation: number | null;
    ac_power_kw: number | null;
  }[];
  recent_predictions: {
    id: number;
    mode: string;
    source_label: string;
    plant_id: string;
    source_key: string;
    target_timestamp: string;
    predicted_power_kw: number;
    actual_power_kw: number | null;
    abs_error_kw: number | null;
    low_generation_alert: boolean;
  }[];
  live_metrics: {
    count: number;
    mae: number | null;
    rmse: number | null;
    r2: number | null;
  };
  settings: AppSettings;
}

export interface PredictionHistoryRow {
  id: number;
  training_run_id: number | null;
  dataset_id: number | null;
  mode: string;
  source_label: string;
  plant_id: string | null;
  source_key: string | null;
  target_timestamp: string;
  horizon_step: number;
  predicted_power_kw: number;
  actual_power_kw: number | null;
  abs_error_kw: number | null;
  low_generation_alert: boolean;
  metadata: Record<string, unknown>;
  created_at: string | null;
}

export interface GeneratedReportRow {
  id: number;
  report_type: string;
  file_format: string;
  title: string;
  download_url: string;
  created_at: string | null;
}

export interface AppSettings {
  default_lookback_steps: number;
  interval_minutes: number;
  low_generation_threshold_kw: number;
  weather_latitude: number;
  weather_longitude: number;
}
