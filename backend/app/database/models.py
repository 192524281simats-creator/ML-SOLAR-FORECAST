from datetime import datetime, timezone

from sqlalchemy import Boolean, Column, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import relationship

from app.database.db import Base


def _utcnow():
    return datetime.now(timezone.utc)


class Dataset(Base):
    __tablename__ = "datasets"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, nullable=False)
    source = Column(String, nullable=False, default="Manual Upload")
    data_mode = Column(String, nullable=False, default="HISTORICAL")
    file_role = Column(String, nullable=False, default="combined")
    plant_label = Column(String, nullable=True)
    raw_file_path = Column(String, nullable=False)
    weather_file_path = Column(String, nullable=True)
    processed_file_path = Column(String, nullable=True)
    record_count = Column(Integer, nullable=False, default=0)
    date_start = Column(String, nullable=True)
    date_end = Column(String, nullable=True)
    available_features_json = Column(Text, nullable=False, default="[]")
    missing_summary_json = Column(Text, nullable=False, default="{}")
    health_report_json = Column(Text, nullable=True)
    status = Column(String, nullable=False, default="uploaded")
    created_at = Column(DateTime, default=_utcnow)


class PreprocessingRun(Base):
    __tablename__ = "preprocessing_runs"

    id = Column(Integer, primary_key=True, index=True)
    dataset_id = Column(Integer, ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False)
    aggregation_mode = Column(String, nullable=False, default="plant_level")
    plant_filter = Column(String, nullable=True)
    source_key_filter = Column(String, nullable=True)
    lookback_steps = Column(Integer, nullable=False, default=24)
    interval_minutes = Column(Integer, nullable=False, default=15)
    target_column = Column(String, nullable=False, default="AC_POWER_KW")
    feature_order_json = Column(Text, nullable=False, default="[]")
    before_stats_json = Column(Text, nullable=False, default="{}")
    after_stats_json = Column(Text, nullable=False, default="{}")
    split_summary_json = Column(Text, nullable=False, default="{}")
    outlier_report_json = Column(Text, nullable=False, default="{}")
    processed_file_path = Column(String, nullable=False)
    scaler_bundle_path = Column(String, nullable=False)
    created_at = Column(DateTime, default=_utcnow)


class ModelTrainingRun(Base):
    __tablename__ = "model_training_runs"

    id = Column(Integer, primary_key=True, index=True)
    dataset_id = Column(Integer, ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False)
    preprocessing_run_id = Column(Integer, ForeignKey("preprocessing_runs.id"), nullable=True)
    experiment_batch_id = Column(String, nullable=True, index=True)
    algorithm_key = Column(String, nullable=False, default="hybrid_ann_gru")
    version_tag = Column(String, nullable=False)
    model_name = Column(String, nullable=False)
    architecture = Column(String, nullable=False, default="Hybrid ANN-GRU")
    status = Column(String, nullable=False, default="waiting")
    is_active = Column(Boolean, nullable=False, default=False)
    current_epoch = Column(Integer, nullable=False, default=0)
    total_epochs = Column(Integer, nullable=False, default=50)
    progress_pct = Column(Float, nullable=False, default=0.0)
    lookback_steps = Column(Integer, nullable=False, default=24)
    parameter_count = Column(Integer, nullable=True)
    target_column = Column(String, nullable=False, default="AC_POWER_KW")
    feature_order_json = Column(Text, nullable=False, default="[]")
    hyperparameters_json = Column(Text, nullable=False, default="{}")
    architecture_summary_json = Column(Text, nullable=True)
    history_json = Column(Text, nullable=False, default="[]")
    logs_text = Column(Text, nullable=False, default="")
    error_message = Column(Text, nullable=True)
    model_file_path = Column(String, nullable=True)
    scaler_file_path = Column(String, nullable=True)
    training_duration_sec = Column(Float, nullable=True)
    started_at = Column(DateTime, default=_utcnow)
    completed_at = Column(DateTime, nullable=True)

    evaluation = relationship("ModelEvaluation", back_populates="training_run", uselist=False, cascade="all, delete-orphan")


class ModelEvaluation(Base):
    __tablename__ = "model_evaluations"

    id = Column(Integer, primary_key=True, index=True)
    training_run_id = Column(Integer, ForeignKey("model_training_runs.id", ondelete="CASCADE"), nullable=False, unique=True)
    train_mae = Column(Float, nullable=False)
    train_rmse = Column(Float, nullable=False)
    train_r2 = Column(Float, nullable=False)
    train_mape = Column(Float, nullable=True)
    val_mae = Column(Float, nullable=False)
    val_rmse = Column(Float, nullable=False)
    val_r2 = Column(Float, nullable=False)
    val_mape = Column(Float, nullable=True)
    test_mae = Column(Float, nullable=False)
    test_rmse = Column(Float, nullable=False)
    test_r2 = Column(Float, nullable=False)
    test_mape = Column(Float, nullable=True)
    mape_excluded_zero_count = Column(Integer, nullable=False, default=0)
    mape_evaluated_count = Column(Integer, nullable=False, default=0)
    r2_score_pct = Column(Float, nullable=True)
    inference_time_ms = Column(Float, nullable=True)
    error_distribution_json = Column(Text, nullable=False, default="[]")
    samples_json = Column(Text, nullable=False, default="[]")
    evaluated_at = Column(DateTime, default=_utcnow)

    training_run = relationship("ModelTrainingRun", back_populates="evaluation")


class PredictionHistory(Base):
    __tablename__ = "prediction_history"

    id = Column(Integer, primary_key=True, index=True)
    training_run_id = Column(Integer, ForeignKey("model_training_runs.id"), nullable=True)
    dataset_id = Column(Integer, ForeignKey("datasets.id"), nullable=True)
    mode = Column(String, nullable=False, index=True)
    source_label = Column(String, nullable=False)
    plant_id = Column(String, nullable=True)
    source_key = Column(String, nullable=True)
    target_timestamp = Column(String, nullable=False)
    horizon_step = Column(Integer, nullable=False, default=1)
    predicted_power_kw = Column(Float, nullable=False)
    actual_power_kw = Column(Float, nullable=True)
    abs_error_kw = Column(Float, nullable=True)
    low_generation_alert = Column(Boolean, nullable=False, default=False)
    metadata_json = Column(Text, nullable=False, default="{}")
    created_at = Column(DateTime, default=_utcnow)


class RealtimeConnection(Base):
    __tablename__ = "realtime_connections"

    id = Column(Integer, primary_key=True, index=True)
    source_type = Column(String, nullable=False, unique=True)
    status = Column(String, nullable=False, default="disconnected")
    config_json = Column(Text, nullable=False, default="{}")
    last_message_at = Column(DateTime, nullable=True)
    last_error = Column(Text, nullable=True)
    updated_at = Column(DateTime, default=_utcnow)


class RealtimeMeasurement(Base):
    __tablename__ = "realtime_measurements"

    id = Column(Integer, primary_key=True, index=True)
    data_mode = Column(String, nullable=False, default="LIVE")
    source_type = Column(String, nullable=False)
    plant_id = Column(String, nullable=False)
    source_key = Column(String, nullable=False)
    timestamp = Column(String, nullable=False)
    ambient_temperature = Column(Float, nullable=True)
    module_temperature = Column(Float, nullable=True)
    irradiation = Column(Float, nullable=True)
    ac_power_kw = Column(Float, nullable=True)
    created_at = Column(DateTime, default=_utcnow)


class GeneratedReport(Base):
    __tablename__ = "generated_reports"

    id = Column(Integer, primary_key=True, index=True)
    report_type = Column(String, nullable=False)
    file_format = Column(String, nullable=False)
    title = Column(String, nullable=False)
    file_path = Column(String, nullable=False)
    created_at = Column(DateTime, default=_utcnow)
