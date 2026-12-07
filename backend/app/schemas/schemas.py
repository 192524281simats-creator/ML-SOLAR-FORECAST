from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, field_validator


class KaggleDownloadRequest(BaseModel):
    dataset_slug: str = "anikannal/solar-power-generation-data"
    name: Optional[str] = "Kaggle Solar Power Generation (Plant 1 & Plant 2)"


class HealthCheckResponse(BaseModel):
    dataset_id: int
    dataset_name: str
    data_mode: str = "HISTORICAL"
    overall_status: str
    total_records: int
    plant_ids: List[str]
    inverter_count: int
    date_start: Optional[str] = None
    date_end: Optional[str] = None
    sampling_interval_minutes: Optional[float] = None
    missing_values: Dict[str, int]
    duplicate_timestamps: int
    negative_power_count: int
    outlier_summary: Dict[str, Any]
    detected_columns: List[str]
    unsupported_columns_note: str
    checks: List[Dict[str, Any]]
    recommendations: List[str]


class PreprocessRequest(BaseModel):
    aggregation_mode: str = Field(default="plant_level", pattern="^(plant_level|inverter_level)$")
    plant_filter: Optional[str] = None
    source_key_filter: Optional[str] = None
    target_column: str = Field(default="AC_POWER_KW")
    power_unit: str = Field(default="kW", pattern="^(kW|W)$")
    lookback_steps: int = Field(default=24, ge=4, le=96)
    interval_minutes: int = Field(default=15, ge=5, le=60)
    lag_steps: List[int] = Field(default_factory=lambda: [1, 2, 4, 24])
    missing_strategy: str = Field(default="interpolate_short", pattern="^(interpolate_short|forward_fill|drop)$")
    outlier_method: str = Field(default="iqr_clip", pattern="^(iqr_clip|none)$")
    iqr_multiplier: float = Field(default=3.0, ge=1.5, le=6.0)
    selected_features: Optional[List[str]] = None

    @field_validator("lag_steps")
    @classmethod
    def validate_lags(cls, v: List[int]) -> List[int]:
        clean = sorted({int(x) for x in v if int(x) >= 1 and int(x) <= 192})
        return clean or [1, 2, 4]


class TrainingRequest(BaseModel):
    dataset_id: int
    preprocessing_run_id: Optional[int] = None
    algorithm: str = Field(default="hybrid_ann_gru")
    model_name: Optional[str] = None
    lookback_steps: int = Field(default=24, ge=4, le=96)
    epochs: int = Field(default=50, ge=1, le=50)
    batch_size: int = Field(default=32, ge=8, le=256)
    learning_rate: float = Field(default=0.001, gt=0.0, le=0.1)
    gru_units: int = Field(default=64, ge=16, le=256)
    dropout_rate: float = Field(default=0.2, ge=0.0, le=0.6)
    ann_units: int = Field(default=32, ge=8, le=256)
    early_stopping_patience: int = Field(default=8, ge=2, le=30)
    selected_features: Optional[List[str]] = None


class TrainAllRequest(BaseModel):
    dataset_id: int
    preprocessing_run_id: Optional[int] = None
    lookback_steps: int = Field(default=24, ge=4, le=96)
    epochs: int = Field(default=50, ge=1, le=50)
    batch_size: int = Field(default=32, ge=8, le=256)
    learning_rate: float = Field(default=0.001, gt=0.0, le=0.1)
    gru_units: int = Field(default=64, ge=16, le=256)
    dropout_rate: float = Field(default=0.2, ge=0.0, le=0.6)
    ann_units: int = Field(default=32, ge=8, le=256)
    early_stopping_patience: int = Field(default=8, ge=2, le=30)
    selected_features: Optional[List[str]] = None


class ModelSelectRequest(BaseModel):
    model_id: int


class HistoricalForecastRequest(BaseModel):
    model_id: Optional[int] = None
    dataset_id: Optional[int] = None
    plant_id: Optional[str] = None
    source_key: Optional[str] = None
    start_timestamp: Optional[str] = None
    horizon_steps: int = Field(default=24, ge=1, le=192)
    low_generation_threshold_kw: float = Field(default=20.0, ge=0.0)


class RealtimeIngestPayload(BaseModel):
    timestamp: str
    plant_id: str = "Plant_1"
    source_key: str = "Inverter_1"
    ambient_temperature: float
    module_temperature: float
    irradiation: float
    ac_power_kw: Optional[float] = None
    dc_power_kw: Optional[float] = None
    source_type: str = Field(default="REST", pattern="^(REST|MQTT|WEATHER_API|SIMULATION)$")
    data_mode: str = Field(default="LIVE", pattern="^(LIVE|SIMULATED)$")


class MqttConfigRequest(BaseModel):
    broker_host: str
    broker_port: int = Field(default=1883, ge=1, le=65535)
    topic: str = "solar/plant1/telemetry"
    username: Optional[str] = None
    password: Optional[str] = None
    use_tls: bool = False
    plant_id: str = "Plant_1"
    source_key: str = "Inverter_1"


class WeatherApiConfigRequest(BaseModel):
    latitude: float = Field(default=13.0827, ge=-90.0, le=90.0)
    longitude: float = Field(default=80.2707, ge=-180.0, le=180.0)
    plant_id: str = "Plant_1"
    source_key: str = "Weather_API_Station"
    panel_temp_offset_c: float = Field(default=12.0, ge=0.0, le=45.0)
    rated_capacity_kw: float = Field(default=500.0, gt=0.0)


class SimulationRequest(BaseModel):
    dataset_id: Optional[int] = None
    plant_id: str = "Plant_1"
    source_key: str = "Simulated_Inverter"
    interval_seconds: float = Field(default=2.0, ge=0.5, le=60.0)
    steps_per_tick: int = Field(default=1, ge=1, le=24)
    seed_lookback: bool = True


class ReportGenerateRequest(BaseModel):
    report_type: str = Field(..., pattern="^(evaluation|comparison|historical_forecast|live_monitoring|preprocessing)$")
    file_format: str = Field(..., pattern="^(csv|pdf|xlsx)$")
    title: Optional[str] = None
    model_id: Optional[int] = None
    dataset_id: Optional[int] = None
    batch_id: Optional[str] = None
    mode_filter: Optional[str] = None


class SettingsUpdateRequest(BaseModel):
    default_lookback_steps: Optional[int] = Field(default=None, ge=4, le=96)
    interval_minutes: Optional[int] = Field(default=None, ge=5, le=60)
    low_generation_threshold_kw: Optional[float] = Field(default=None, ge=0.0)
    weather_latitude: Optional[float] = Field(default=None, ge=-90.0, le=90.0)
    weather_longitude: Optional[float] = Field(default=None, ge=-180.0, le=180.0)
