import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.core.config import KAGGLE_DATASET_SLUG, RAW_DATA_DIR, is_kaggle_configured
from app.database.db import get_db
from app.database.models import (
    Dataset,
    GeneratedReport,
    ModelTrainingRun,
    PredictionHistory,
    PreprocessingRun,
    RealtimeMeasurement,
)
from app.ml.ann_gru_model import (
    ALGORITHM_DISPLAY_MAP,
    ALGORITHM_SHORT_MAP,
    SUPPORTED_ALGORITHMS,
    get_architecture_descriptor,
    normalize_algorithm_key,
)
from app.ml.comparison_engine import build_comparison_payload
from app.ml.historical_forecasting import run_historical_forecast
from app.ml.kaggle_loader import (
    download_kaggle_dataset,
    inspect_tabular_bundle,
    safe_extract_zip,
    safe_resolve_child,
)
from app.ml.kaggle_preprocessing import (
    compute_historical_analytics,
    run_12_step_preprocessing,
    run_dataset_health_check,
)
from app.ml.realtime_engine import realtime_engine, ws_manager
from app.ml.training_pipeline import train_algorithm_job, train_all_algorithms_job
from app.reports.report_generator import _safe_report_path, generate_report_file
from app.schemas.schemas import (
    HistoricalForecastRequest,
    KaggleDownloadRequest,
    ModelSelectRequest,
    MqttConfigRequest,
    PreprocessRequest,
    RealtimeIngestPayload,
    ReportGenerateRequest,
    SettingsUpdateRequest,
    SimulationRequest,
    TrainAllRequest,
    TrainingRequest,
    WeatherApiConfigRequest,
)

router = APIRouter(prefix="/api")


def _serialize_dataset(d: Dataset) -> Dict[str, Any]:
    return {
        "id": d.id,
        "name": d.name,
        "source": d.source,
        "data_mode": d.data_mode,
        "file_role": d.file_role,
        "plant_label": d.plant_label,
        "record_count": d.record_count,
        "date_start": d.date_start,
        "date_end": d.date_end,
        "available_features": json.loads(d.available_features_json or "[]"),
        "missing_summary": json.loads(d.missing_summary_json or "{}"),
        "status": d.status,
        "created_at": d.created_at.isoformat() if d.created_at else None,
    }


def _serialize_training_run(r: ModelTrainingRun) -> Dict[str, Any]:
    ev = r.evaluation
    return {
        "id": r.id,
        "dataset_id": r.dataset_id,
        "preprocessing_run_id": r.preprocessing_run_id,
        "experiment_batch_id": r.experiment_batch_id,
        "algorithm_key": r.algorithm_key,
        "algorithm_label": ALGORITHM_SHORT_MAP.get(r.algorithm_key, r.architecture),
        "version_tag": r.version_tag,
        "model_name": r.model_name,
        "architecture": r.architecture,
        "status": r.status,
        "is_active": r.is_active,
        "current_epoch": r.current_epoch,
        "total_epochs": r.total_epochs,
        "progress_pct": r.progress_pct,
        "lookback_steps": r.lookback_steps,
        "parameter_count": r.parameter_count,
        "target_column": r.target_column,
        "feature_order": json.loads(r.feature_order_json or "[]"),
        "hyperparameters": json.loads(r.hyperparameters_json or "{}"),
        "architecture_summary": json.loads(r.architecture_summary_json or "{}") if r.architecture_summary_json else None,
        "history": json.loads(r.history_json or "[]"),
        "logs_text": r.logs_text,
        "error_message": r.error_message,
        "training_duration_sec": r.training_duration_sec,
        "started_at": r.started_at.isoformat() if r.started_at else None,
        "completed_at": r.completed_at.isoformat() if r.completed_at else None,
        "evaluation": {
            "train_mae": ev.train_mae,
            "train_rmse": ev.train_rmse,
            "train_r2": ev.train_r2,
            "train_mape": ev.train_mape,
            "val_mae": ev.val_mae,
            "val_rmse": ev.val_rmse,
            "val_r2": ev.val_r2,
            "val_mape": ev.val_mape,
            "test_mae": ev.test_mae,
            "test_rmse": ev.test_rmse,
            "test_r2": ev.test_r2,
            "test_mape": ev.test_mape,
            "r2_score_pct": ev.r2_score_pct,
            "mape_excluded_zero_count": ev.mape_excluded_zero_count,
            "mape_evaluated_count": ev.mape_evaluated_count,
            "inference_time_ms": ev.inference_time_ms,
            "error_distribution": json.loads(ev.error_distribution_json or "[]"),
            "samples": json.loads(ev.samples_json or "[]"),
        }
        if ev
        else None,
    }


@router.get("/health")
def health_check():
    return {
        "status": "ok",
        "service": "SOLAR FORECAST AI FastAPI",
        "kaggle_configured": is_kaggle_configured(),
        "default_kaggle_slug": KAGGLE_DATASET_SLUG,
    }


@router.get("/dashboard/summary")
def dashboard_summary(db: Session = Depends(get_db)):
    datasets = db.query(Dataset).order_by(Dataset.id.desc()).all()
    models = db.query(ModelTrainingRun).order_by(ModelTrainingRun.id.desc()).all()
    active_model = next((m for m in models if m.is_active and m.status == "completed"), None)
    comparison = build_comparison_payload(db)
    rt = realtime_engine.get_realtime_status(db)
    total_predictions = db.query(PredictionHistory).count()
    total_reports = db.query(GeneratedReport).count()

    return {
        "dataset_count": len(datasets),
        "latest_dataset": _serialize_dataset(datasets[0]) if datasets else None,
        "model_count": len(models),
        "completed_model_count": sum(1 for m in models if m.status == "completed"),
        "active_model": _serialize_training_run(active_model) if active_model else None,
        "best_algorithm": comparison.get("best_algorithm"),
        "total_predictions": total_predictions,
        "total_reports": total_reports,
        "realtime_status": rt,
        "kaggle_configured": is_kaggle_configured(),
    }


# ---------------------------------------------------------------------------
# Datasets & Preprocessing
# ---------------------------------------------------------------------------

@router.get("/datasets")
def list_datasets(db: Session = Depends(get_db)):
    rows = db.query(Dataset).order_by(Dataset.id.desc()).all()
    return {"datasets": [_serialize_dataset(r) for r in rows]}


@router.post("/datasets/kaggle-download")
def kaggle_download(req: KaggleDownloadRequest, db: Session = Depends(get_db)):
    try:
        meta = download_kaggle_dataset(dataset_slug=req.dataset_slug, custom_name=req.name)
    except PermissionError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Kaggle download failed: {exc}")

    ds = Dataset(
        name=meta["name"],
        source=meta["source"],
        data_mode="HISTORICAL",
        file_role=meta["file_role"],
        plant_label=meta["plant_label"],
        raw_file_path=meta["raw_file_path"],
        weather_file_path=meta["weather_file_path"],
        record_count=meta["record_count"],
        date_start=meta["date_start"],
        date_end=meta["date_end"],
        available_features_json=json.dumps(meta["available_features"]),
        missing_summary_json=json.dumps(meta["missing_summary"]),
        status="uploaded",
    )
    db.add(ds)
    db.commit()
    db.refresh(ds)
    return {"dataset": _serialize_dataset(ds), "file_manifests": meta["file_manifests"]}


@router.post("/datasets/upload")
async def upload_dataset(
    files: List[UploadFile] = File(...),
    name: Optional[str] = Form(default=None),
    db: Session = Depends(get_db),
):
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")

    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    bundle_dir = RAW_DATA_DIR / f"upload_{ts_tag}"
    bundle_dir.mkdir(parents=True, exist_ok=True)

    tabular_paths: List[Path] = []
    try:
        for upload in files:
            filename = Path(upload.filename or "upload.csv").name
            dest = safe_resolve_child(bundle_dir, filename)
            content = await upload.read()
            dest.write_bytes(content)

            if dest.suffix.lower() == ".zip":
                tabular_paths.extend(safe_extract_zip(dest, bundle_dir))
            elif dest.suffix.lower() in {".csv", ".xlsx", ".xls"}:
                tabular_paths.append(dest)
            else:
                raise HTTPException(status_code=400, detail=f"Unsupported file format: {dest.suffix}")

        dataset_title = name or (files[0].filename if len(files) == 1 else "Uploaded Solar Dataset Bundle")
        meta = inspect_tabular_bundle(tabular_paths, dataset_name=dataset_title, source_label="Manual Upload")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse uploaded dataset: {exc}")

    ds = Dataset(
        name=meta["name"],
        source=meta["source"],
        data_mode="HISTORICAL",
        file_role=meta["file_role"],
        plant_label=meta["plant_label"],
        raw_file_path=meta["raw_file_path"],
        weather_file_path=meta["weather_file_path"],
        record_count=meta["record_count"],
        date_start=meta["date_start"],
        date_end=meta["date_end"],
        available_features_json=json.dumps(meta["available_features"]),
        missing_summary_json=json.dumps(meta["missing_summary"]),
        status="uploaded",
    )
    db.add(ds)
    db.commit()
    db.refresh(ds)
    return {"dataset": _serialize_dataset(ds), "file_manifests": meta["file_manifests"]}


@router.get("/datasets/{dataset_id}/health-check")
def dataset_health_check(dataset_id: int, db: Session = Depends(get_db)):
    ds = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    report = run_dataset_health_check(ds.id, ds.name, ds.raw_file_path, ds.weather_file_path)
    ds.health_report_json = json.dumps(report)
    db.commit()
    return report


@router.post("/datasets/{dataset_id}/preprocess")
def preprocess_dataset(dataset_id: int, req: PreprocessRequest, db: Session = Depends(get_db)):
    ds = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found.")

    try:
        res = run_12_step_preprocessing(
            dataset_id=ds.id,
            raw_file_path=ds.raw_file_path,
            weather_file_path=ds.weather_file_path,
            aggregation_mode=req.aggregation_mode,
            plant_filter=req.plant_filter,
            source_key_filter=req.source_key_filter,
            target_column=req.target_column,
            power_unit=req.power_unit,
            lookback_steps=req.lookback_steps,
            interval_minutes=req.interval_minutes,
            lag_steps=req.lag_steps,
            missing_strategy=req.missing_strategy,
            outlier_method=req.outlier_method,
            iqr_multiplier=req.iqr_multiplier,
            selected_features=req.selected_features,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    prep_run = PreprocessingRun(
        dataset_id=ds.id,
        aggregation_mode=req.aggregation_mode,
        plant_filter=req.plant_filter,
        source_key_filter=req.source_key_filter,
        lookback_steps=req.lookback_steps,
        interval_minutes=req.interval_minutes,
        target_column=res["target_column"],
        feature_order_json=json.dumps(res["feature_order"]),
        before_stats_json=json.dumps(res["before_stats"]),
        after_stats_json=json.dumps(res["after_stats"]),
        split_summary_json=json.dumps(res["split_summary"]),
        outlier_report_json=json.dumps(res["outlier_report"]),
        processed_file_path=res["processed_file_path"],
        scaler_bundle_path=res["scaler_bundle_path"],
    )
    db.add(prep_run)
    ds.processed_file_path = res["processed_file_path"]
    ds.status = "preprocessed"
    db.commit()
    db.refresh(prep_run)

    return {
        "preprocessing_run_id": prep_run.id,
        "dataset_id": ds.id,
        **res,
    }


@router.get("/datasets/{dataset_id}/analytics")
def dataset_analytics(
    dataset_id: int,
    low_gen_threshold_kw: float = Query(default=20.0, ge=0.0),
    db: Session = Depends(get_db),
):
    ds = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    return compute_historical_analytics(
        raw_file_path=ds.raw_file_path,
        weather_file_path=ds.weather_file_path,
        processed_file_path=ds.processed_file_path,
        low_gen_threshold_kw=low_gen_threshold_kw,
    )


@router.delete("/datasets/{dataset_id}")
def delete_dataset(dataset_id: int, db: Session = Depends(get_db)):
    ds = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    db.delete(ds)
    db.commit()
    return {"deleted": True, "dataset_id": dataset_id}


# ---------------------------------------------------------------------------
# Multi-Algorithm Models (Static Routes MUST come BEFORE /models/{model_id})
# ---------------------------------------------------------------------------

@router.get("/models/architecture")
def models_architecture(
    lookback_steps: int = Query(default=24, ge=4, le=96),
    n_features: int = Query(default=13, ge=1, le=64),
    gru_units: int = Query(default=64, ge=16, le=256),
    dropout_rate: float = Query(default=0.2, ge=0.0, le=0.6),
    ann_units: int = Query(default=32, ge=8, le=256),
):
    architectures = {
        a["key"]: get_architecture_descriptor(
            lookback_steps=lookback_steps,
            n_features=n_features,
            gru_units=gru_units,
            dropout_rate=dropout_rate,
            ann_units=ann_units,
            algorithm_key=a["key"],
        )
        for a in SUPPORTED_ALGORITHMS
    }
    return {
        "supported_algorithms": SUPPORTED_ALGORITHMS,
        "architectures": architectures,
        "hybrid_ann_gru": architectures["hybrid_ann_gru"],
    }


def _create_training_run_record(
    db: Session,
    ds: Dataset,
    algo_key: str,
    req_dict: Dict[str, Any],
    batch_id: str,
    model_name: Optional[str] = None,
) -> ModelTrainingRun:
    version_tag = f"v_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}"
    algo_label = ALGORITHM_DISPLAY_MAP[algo_key]
    run = ModelTrainingRun(
        dataset_id=ds.id,
        preprocessing_run_id=req_dict.get("preprocessing_run_id"),
        experiment_batch_id=batch_id,
        algorithm_key=algo_key,
        version_tag=version_tag,
        model_name=model_name or f"{ALGORITHM_SHORT_MAP[algo_key]} Solar Forecaster ({version_tag})",
        architecture=algo_label,
        status="waiting",
        is_active=False,
        total_epochs=min(50, int(req_dict.get("epochs", 50))),
        lookback_steps=int(req_dict.get("lookback_steps", 24)),
        feature_order_json=json.dumps(req_dict.get("selected_features") or []),
        hyperparameters_json=json.dumps({
            "epochs": min(50, int(req_dict.get("epochs", 50))),
            "batch_size": int(req_dict.get("batch_size", 32)),
            "learning_rate": float(req_dict.get("learning_rate", 0.001)),
            "gru_units": int(req_dict.get("gru_units", 64)),
            "dropout_rate": float(req_dict.get("dropout_rate", 0.2)),
            "ann_units": int(req_dict.get("ann_units", 32)),
            "early_stopping_patience": int(req_dict.get("early_stopping_patience", 8)),
        }),
    )
    db.add(run)
    db.commit()
    db.refresh(run)
    return run


@router.post("/models/train")
def train_single_model(req: TrainingRequest, background_tasks: BackgroundTasks, db: Session = Depends(get_db)):
    ds = db.query(Dataset).filter(Dataset.id == req.dataset_id).first()
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    try:
        algo_key = normalize_algorithm_key(req.algorithm)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    batch_id = f"single_{uuid.uuid4().hex[:8]}"
    run = _create_training_run_record(db, ds, algo_key, req.model_dump(), batch_id=batch_id, model_name=req.model_name)

    def _on_log(payload: Dict[str, Any]):
        ws_manager.broadcast_sync({"event": "training_progress", **payload})

    background_tasks.add_task(train_algorithm_job, run.id, _on_log, True)
    return {
        "training_id": run.id,
        "batch_id": batch_id,
        "algorithm_key": algo_key,
        "status": run.status,
        "model": _serialize_training_run(run),
    }


@router.post("/models/train-all")
def train_all_models(req: TrainAllRequest, background_tasks: BackgroundTasks, db: Session = Depends(get_db)):
    ds = db.query(Dataset).filter(Dataset.id == req.dataset_id).first()
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found.")

    batch_id = f"bench_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    runs: List[ModelTrainingRun] = []
    req_dict = req.model_dump()

    for algo in SUPPORTED_ALGORITHMS:
        runs.append(_create_training_run_record(db, ds, algo["key"], req_dict, batch_id=batch_id))

    run_ids = [r.id for r in runs]

    def _on_log(payload: Dict[str, Any]):
        ws_manager.broadcast_sync({"event": "training_progress", "batch_id": batch_id, **payload})

    background_tasks.add_task(train_all_algorithms_job, run_ids, _on_log)
    return {
        "batch_id": batch_id,
        "training_ids": run_ids,
        "algorithms": [_serialize_training_run(r) for r in runs],
    }


@router.post("/models/train/{algorithm}")
def train_algorithm_by_path(
    algorithm: str,
    req: TrainingRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
):
    req_copy = req.model_copy(update={"algorithm": algorithm})
    return train_single_model(req_copy, background_tasks, db)


@router.get("/models/training-status")
def models_training_status(
    batch_id: Optional[str] = Query(default=None),
    training_id: Optional[int] = Query(default=None),
    db: Session = Depends(get_db),
):
    if training_id:
        run = db.query(ModelTrainingRun).filter(ModelTrainingRun.id == training_id).first()
        if not run:
            raise HTTPException(status_code=404, detail="Training run not found.")
        return {"runs": [_serialize_training_run(run)]}

    q = db.query(ModelTrainingRun)
    if batch_id:
        q = q.filter(ModelTrainingRun.experiment_batch_id == batch_id).order_by(ModelTrainingRun.id.asc())
        runs = q.all()
    else:
        latest = q.order_by(ModelTrainingRun.id.desc()).first()
        if latest and latest.experiment_batch_id:
            runs = (
                db.query(ModelTrainingRun)
                .filter(ModelTrainingRun.experiment_batch_id == latest.experiment_batch_id)
                .order_by(ModelTrainingRun.id.asc())
                .all()
            )
        else:
            runs = q.order_by(ModelTrainingRun.id.desc()).limit(5).all()

    return {"runs": [_serialize_training_run(r) for r in runs]}


@router.get("/models/comparison")
def models_comparison(
    dataset_id: Optional[int] = Query(default=None),
    batch_id: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
):
    return build_comparison_payload(db, dataset_id=dataset_id, batch_id=batch_id)


@router.get("/models/best")
def models_best(
    dataset_id: Optional[int] = Query(default=None),
    batch_id: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
):
    payload = build_comparison_payload(db, dataset_id=dataset_id, batch_id=batch_id)
    return {
        "evaluation_complete": payload.get("evaluation_complete", False),
        "best_algorithm": payload.get("best_algorithm"),
        "trade_off_notes": payload.get("trade_off_notes", []),
        "ann_gru_research": payload.get("ann_gru_research", []),
    }


@router.get("/models/predictions")
def models_predictions(
    dataset_id: Optional[int] = Query(default=None),
    batch_id: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
):
    payload = build_comparison_payload(db, dataset_id=dataset_id, batch_id=batch_id)
    return {
        "aligned_predictions": payload.get("aligned_predictions", []),
        "algorithms": payload.get("algorithms", []),
    }


@router.get("/models/history")
def models_history(db: Session = Depends(get_db)):
    runs = db.query(ModelTrainingRun).order_by(ModelTrainingRun.id.desc()).all()
    return {"models": [_serialize_training_run(r) for r in runs]}


@router.post("/models/select")
def select_active_model(req: ModelSelectRequest, db: Session = Depends(get_db)):
    target = db.query(ModelTrainingRun).filter(ModelTrainingRun.id == req.model_id).first()
    if not target:
        raise HTTPException(status_code=404, detail="Model not found.")
    if target.status != "completed":
        raise HTTPException(status_code=400, detail="Only completed models can be activated for forecasting.")
    db.query(ModelTrainingRun).update({ModelTrainingRun.is_active: False})
    target.is_active = True
    db.commit()
    db.refresh(target)
    return {"active_model": _serialize_training_run(target)}


@router.post("/models/{model_id}/activate")
def activate_model(model_id: int, db: Session = Depends(get_db)):
    return select_active_model(ModelSelectRequest(model_id=model_id), db)


@router.get("/models/{model_id}")
def get_model_detail(model_id: int, db: Session = Depends(get_db)):
    run = db.query(ModelTrainingRun).filter(ModelTrainingRun.id == model_id).first()
    if not run:
        raise HTTPException(status_code=404, detail="Model run not found.")
    return _serialize_training_run(run)


# ---------------------------------------------------------------------------
# Evaluation, Historical Forecasting & Live Monitoring
# ---------------------------------------------------------------------------

@router.get("/evaluation/overview")
def evaluation_overview(model_id: Optional[int] = Query(default=None), db: Session = Depends(get_db)):
    if model_id:
        run = db.query(ModelTrainingRun).filter(ModelTrainingRun.id == model_id).first()
    else:
        run = (
            db.query(ModelTrainingRun)
            .filter(ModelTrainingRun.is_active.is_(True), ModelTrainingRun.status == "completed")
            .order_by(ModelTrainingRun.id.desc())
            .first()
        )
        if not run:
            run = (
                db.query(ModelTrainingRun)
                .filter(ModelTrainingRun.status == "completed")
                .order_by(ModelTrainingRun.id.desc())
                .first()
            )

    completed_models = (
        db.query(ModelTrainingRun)
        .filter(ModelTrainingRun.status == "completed")
        .order_by(ModelTrainingRun.id.desc())
        .all()
    )

    return {
        "selected_model": _serialize_training_run(run) if run else None,
        "available_models": [_serialize_training_run(m) for m in completed_models],
        "live_metrics": realtime_engine.compute_live_metrics(db),
    }


@router.post("/forecast/historical")
def historical_forecast(req: HistoricalForecastRequest, db: Session = Depends(get_db)):
    if req.model_id:
        model_run = db.query(ModelTrainingRun).filter(ModelTrainingRun.id == req.model_id).first()
    else:
        model_run = (
            db.query(ModelTrainingRun)
            .filter(ModelTrainingRun.is_active.is_(True), ModelTrainingRun.status == "completed")
            .order_by(ModelTrainingRun.id.desc())
            .first()
        )
        if not model_run:
            model_run = (
                db.query(ModelTrainingRun)
                .filter(ModelTrainingRun.status == "completed")
                .order_by(ModelTrainingRun.id.desc())
                .first()
            )

    if not model_run or model_run.status != "completed":
        raise HTTPException(status_code=400, detail="No trained model available. Please train a model first.")

    ds_id = req.dataset_id or model_run.dataset_id
    dataset = db.query(Dataset).filter(Dataset.id == ds_id).first()
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found.")

    try:
        return run_historical_forecast(
            db=db,
            model_run=model_run,
            dataset=dataset,
            plant_id=req.plant_id,
            source_key=req.source_key,
            start_timestamp=req.start_timestamp,
            horizon_steps=req.horizon_steps,
            low_generation_threshold_kw=req.low_generation_threshold_kw,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/realtime/status")
def realtime_status(db: Session = Depends(get_db)):
    return realtime_engine.get_realtime_status(db)


@router.post("/realtime/ingest")
def realtime_ingest(payload: RealtimeIngestPayload, db: Session = Depends(get_db)):
    try:
        return realtime_engine.ingest_measurement(db, payload)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/realtime/mqtt/connect")
def mqtt_connect(req: MqttConfigRequest, db: Session = Depends(get_db)):
    try:
        return realtime_engine.connect_mqtt(db, req)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/realtime/mqtt/disconnect")
def mqtt_disconnect(db: Session = Depends(get_db)):
    return realtime_engine.disconnect_mqtt(db)


@router.post("/realtime/weather-api/fetch-now")
def weather_api_fetch(req: WeatherApiConfigRequest, db: Session = Depends(get_db)):
    try:
        return realtime_engine.fetch_weather_api_now(db, req)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Weather API fetch failed: {exc}")


@router.post("/realtime/simulation/start")
def simulation_start(req: SimulationRequest, db: Session = Depends(get_db)):
    return realtime_engine.start_simulation(db, req)


@router.post("/realtime/simulation/stop")
def simulation_stop(db: Session = Depends(get_db)):
    return realtime_engine.stop_simulation(db)


@router.websocket("/ws/live")
async def websocket_live(websocket: WebSocket):
    await ws_manager.connect(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        ws_manager.disconnect(websocket)
    except Exception:
        ws_manager.disconnect(websocket)


# ---------------------------------------------------------------------------
# Prediction History, Reports & Settings
# ---------------------------------------------------------------------------

@router.get("/predictions/history")
def predictions_history(
    mode: Optional[str] = Query(default=None),
    limit: int = Query(default=150, ge=1, le=1000),
    db: Session = Depends(get_db),
):
    q = db.query(PredictionHistory)
    if mode and mode != "ALL":
        q = q.filter(PredictionHistory.mode == mode)
    rows = q.order_by(PredictionHistory.id.desc()).limit(limit).all()
    return {
        "predictions": [
            {
                "id": p.id,
                "training_run_id": p.training_run_id,
                "dataset_id": p.dataset_id,
                "mode": p.mode,
                "source_label": p.source_label,
                "plant_id": p.plant_id,
                "source_key": p.source_key,
                "target_timestamp": p.target_timestamp,
                "horizon_step": p.horizon_step,
                "predicted_power_kw": p.predicted_power_kw,
                "actual_power_kw": p.actual_power_kw,
                "abs_error_kw": p.abs_error_kw,
                "low_generation_alert": p.low_generation_alert,
                "metadata": json.loads(p.metadata_json or "{}"),
                "created_at": p.created_at.isoformat() if p.created_at else None,
            }
            for p in rows
        ]
    }


@router.get("/reports")
def list_reports(db: Session = Depends(get_db)):
    rows = db.query(GeneratedReport).order_by(GeneratedReport.id.desc()).all()
    return {
        "reports": [
            {
                "id": r.id,
                "report_type": r.report_type,
                "file_format": r.file_format,
                "title": r.title,
                "download_url": f"/api/reports/{r.id}/download",
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in rows
        ]
    }


@router.post("/reports/generate")
def generate_report(req: ReportGenerateRequest, db: Session = Depends(get_db)):
    try:
        rec = generate_report_file(
            db,
            report_type=req.report_type,
            file_format=req.file_format,
            title=req.title,
            model_id=req.model_id,
            dataset_id=req.dataset_id,
            batch_id=req.batch_id,
            mode_filter=req.mode_filter,
        )
        return {
            "report": {
                "id": rec.id,
                "report_type": rec.report_type,
                "file_format": rec.file_format,
                "title": rec.title,
                "download_url": f"/api/reports/{rec.id}/download",
                "created_at": rec.created_at.isoformat() if rec.created_at else None,
            }
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/reports/comparison")
def download_comparison_report(
    file_format: str = Query(default="xlsx", pattern="^(csv|pdf|xlsx)$"),
    dataset_id: Optional[int] = Query(default=None),
    batch_id: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
):
    rec = generate_report_file(
        db,
        report_type="comparison",
        file_format=file_format,
        dataset_id=dataset_id,
        batch_id=batch_id,
    )
    safe_path = _safe_report_path(rec.file_path)
    media_map = {
        "csv": "text/csv",
        "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "pdf": "application/pdf",
    }
    return FileResponse(path=str(safe_path), filename=safe_path.name, media_type=media_map[file_format])


@router.get("/reports/{report_id}/download")
def download_report_by_id(report_id: int, db: Session = Depends(get_db)):
    rec = db.query(GeneratedReport).filter(GeneratedReport.id == report_id).first()
    if not rec:
        raise HTTPException(status_code=404, detail="Report not found.")
    safe_path = _safe_report_path(rec.file_path)
    if not safe_path.exists():
        raise HTTPException(status_code=404, detail="Report file missing from disk.")
    media_map = {
        "csv": "text/csv",
        "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "pdf": "application/pdf",
    }
    return FileResponse(path=str(safe_path), filename=safe_path.name, media_type=media_map.get(rec.file_format, "application/octet-stream"))


@router.get("/settings")
def get_settings():
    return {
        "settings": realtime_engine.get_settings(),
        "kaggle_configured": is_kaggle_configured(),
        "default_kaggle_slug": KAGGLE_DATASET_SLUG,
    }


@router.put("/settings")
def put_settings(req: SettingsUpdateRequest):
    return {"settings": realtime_engine.update_settings(req)}
