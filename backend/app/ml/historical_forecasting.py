import json
import math
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from app.core.config import logger
from app.database.models import Dataset, ModelTrainingRun, PredictionHistory, PreprocessingRun

_MODEL_CACHE: Dict[Tuple[str, str], Tuple[Any, Dict[str, Any]]] = {}


def load_saved_model_and_bundle(model_file_path: str, scaler_file_path: str) -> Tuple[Any, Dict[str, Any]]:
    cache_key = (model_file_path, scaler_file_path)
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    from tensorflow import keras

    if not Path(model_file_path).exists():
        raise FileNotFoundError(f"Saved model file not found: {model_file_path}")
    if not Path(scaler_file_path).exists():
        raise FileNotFoundError(f"Saved preprocessing bundle not found: {scaler_file_path}")

    model = keras.models.load_model(model_file_path)
    bundle = joblib.load(scaler_file_path)
    _MODEL_CACHE[cache_key] = (model, bundle)
    return model, bundle


def clear_model_cache() -> None:
    _MODEL_CACHE.clear()


def run_historical_forecast(
    db,
    model_run: ModelTrainingRun,
    dataset: Dataset,
    plant_id: Optional[str] = None,
    source_key: Optional[str] = None,
    start_timestamp: Optional[str] = None,
    horizon_steps: int = 24,
    low_generation_threshold_kw: float = 20.0,
) -> Dict[str, Any]:
    if not model_run.model_file_path or not model_run.scaler_file_path:
        raise ValueError("Selected model does not have saved weights or scaler bundle yet.")

    model, bundle = load_saved_model_and_bundle(model_run.model_file_path, model_run.scaler_file_path)
    feature_scaler = bundle["feature_scaler"]
    target_scaler = bundle["target_scaler"]
    feature_order: List[str] = list(bundle["feature_order"])
    target_column: str = bundle["target_column"]
    lookback_steps: int = int(bundle["lookback_steps"])
    interval_minutes: int = int(bundle.get("interval_minutes", 15))
    lag_steps: List[int] = list(bundle.get("lag_steps", [1, 2, 4, 24]))

    processed_path = None
    if model_run.preprocessing_run_id:
        prep = db.query(PreprocessingRun).filter(PreprocessingRun.id == model_run.preprocessing_run_id).first()
        if prep and Path(prep.processed_file_path).exists():
            processed_path = prep.processed_file_path
    if not processed_path and dataset.processed_file_path and Path(dataset.processed_file_path).exists():
        processed_path = dataset.processed_file_path
    if not processed_path:
        raise ValueError("No preprocessed file found for this dataset. Run preprocessing or training first.")

    df = pd.read_csv(processed_path)
    df["DATE_TIME_PARSED"] = pd.to_datetime(df["DATE_TIME"], errors="coerce")
    df = df.dropna(subset=["DATE_TIME_PARSED"]).sort_values("DATE_TIME_PARSED").reset_index(drop=True)

    if plant_id and plant_id != "All" and "PLANT_NAME" in df.columns:
        filtered = df[df["PLANT_NAME"] == plant_id].copy()
        if not filtered.empty:
            df = filtered.reset_index(drop=True)
    elif "PLANT_NAME" in df.columns and df["PLANT_NAME"].nunique() > 1:
        first_plant = df["PLANT_NAME"].iloc[0]
        df = df[df["PLANT_NAME"] == first_plant].reset_index(drop=True)

    if source_key and "SOURCE_KEY" in df.columns:
        filtered_src = df[df["SOURCE_KEY"].astype(str) == source_key].copy()
        if not filtered_src.empty:
            df = filtered_src.reset_index(drop=True)

    if len(df) <= lookback_steps:
        raise ValueError(f"Insufficient historical rows ({len(df)}) for lookback window ({lookback_steps}).")

    start_idx = max(lookback_steps, len(df) - min(len(df) - lookback_steps, max(horizon_steps, 48)))
    if start_timestamp:
        target_dt = pd.to_datetime(start_timestamp, errors="coerce")
        if pd.notna(target_dt):
            diffs = (df["DATE_TIME_PARSED"] - target_dt).abs()
            nearest = int(diffs.idxmin())
            start_idx = max(lookback_steps, nearest)

    for col in feature_order:
        if col not in df.columns:
            df[col] = 0.0

    # Prepare rolling history window for lookback
    window_df = df.iloc[start_idx - lookback_steps : start_idx].copy()
    history_rows: List[Dict[str, Any]] = window_df.to_dict(orient="records")
    last_dt: datetime = pd.to_datetime(window_df["DATE_TIME_PARSED"].iloc[-1]).to_pydatetime()

    predictions: List[Dict[str, Any]] = []
    abs_errors: List[float] = []
    sq_errors: List[float] = []
    low_gen_alerts = 0

    selected_plant = str(df["PLANT_NAME"].iloc[0]) if "PLANT_NAME" in df.columns else (plant_id or "Plant 1")
    selected_source = source_key or (str(df["SOURCE_KEY"].iloc[0]) if "SOURCE_KEY" in df.columns else "PLANT_AGGREGATE")

    for step in range(1, horizon_steps + 1):
        seq_matrix = np.array([[float(r.get(c, 0.0)) for c in feature_order] for r in history_rows[-lookback_steps:]], dtype=np.float32)
        scaled_seq = feature_scaler.transform(seq_matrix).reshape(1, lookback_steps, len(feature_order))
        pred_scaled = model.predict(scaled_seq, verbose=0).reshape(-1, 1)
        pred_kw = float(np.clip(target_scaler.inverse_transform(pred_scaled).reshape(-1)[0], 0.0, None))

        df_idx = start_idx + step - 1
        if df_idx < len(df):
            gt_row = df.iloc[df_idx].to_dict()
            target_dt = pd.to_datetime(gt_row["DATE_TIME_PARSED"]).to_pydatetime()
            target_ts_str = str(gt_row["DATE_TIME"])
            actual_kw: Optional[float] = float(gt_row.get(target_column, gt_row.get("AC_POWER_KW", 0.0)))
            abs_err: Optional[float] = round(abs(pred_kw - actual_kw), 4)
            abs_errors.append(abs(pred_kw - actual_kw))
            sq_errors.append((pred_kw - actual_kw) ** 2)
            next_hist_row = dict(gt_row)
        else:
            target_dt = last_dt + timedelta(minutes=interval_minutes * step)
            target_ts_str = target_dt.strftime("%Y-%m-%d %H:%M:%S")
            actual_kw = None
            abs_err = None
            hour_dec = target_dt.hour + target_dt.minute / 60.0
            is_day = 1.0 if 5.5 <= hour_dec <= 18.5 else 0.0
            prev_row = history_rows[-1]
            irrad_est = float(prev_row.get("IRRADIATION", 0.0)) if is_day else 0.0
            next_hist_row = {
                "DATE_TIME": target_ts_str,
                "DATE_TIME_PARSED": target_dt,
                "PLANT_NAME": selected_plant,
                "SOURCE_KEY": selected_source,
                "AC_POWER_KW": pred_kw,
                "DC_POWER_KW": round(pred_kw * 1.03, 4),
                "DAILY_YIELD": float(prev_row.get("DAILY_YIELD", 0.0)),
                "TOTAL_YIELD": float(prev_row.get("TOTAL_YIELD", 0.0)),
                "AMBIENT_TEMPERATURE": float(prev_row.get("AMBIENT_TEMPERATURE", 25.0)),
                "MODULE_TEMPERATURE": float(prev_row.get("MODULE_TEMPERATURE", 32.0)),
                "IRRADIATION": irrad_est,
                "HOUR_SIN": math.sin(2.0 * math.pi * hour_dec / 24.0),
                "HOUR_COS": math.cos(2.0 * math.pi * hour_dec / 24.0),
                "DAY_OF_YEAR": float(target_dt.timetuple().tm_yday),
                "MONTH": float(target_dt.month),
                "IS_DAYLIGHT": is_day,
            }
            for lag in lag_steps:
                idx_back = len(history_rows) - lag
                next_hist_row[f"LAG_{lag}"] = float(history_rows[idx_back].get("AC_POWER_KW", pred_kw)) if idx_back >= 0 else pred_kw

        hour_val = target_dt.hour + target_dt.minute / 60.0
        is_low_alert = bool(5.5 <= hour_val <= 18.5 and pred_kw < low_generation_threshold_kw)
        if is_low_alert:
            low_gen_alerts += 1

        history_rows.append(next_hist_row)

        pred_entry = {
            "step": step,
            "timestamp": target_ts_str,
            "predicted_power_kw": round(pred_kw, 3),
            "actual_power_kw": round(actual_kw, 3) if actual_kw is not None else None,
            "abs_error_kw": round(abs_err, 3) if abs_err is not None else None,
            "ambient_temperature": round(float(next_hist_row.get("AMBIENT_TEMPERATURE", 0.0)), 2),
            "module_temperature": round(float(next_hist_row.get("MODULE_TEMPERATURE", 0.0)), 2),
            "irradiation": round(float(next_hist_row.get("IRRADIATION", 0.0)), 4),
            "low_generation_alert": is_low_alert,
        }
        predictions.append(pred_entry)

        db.add(
            PredictionHistory(
                training_run_id=model_run.id,
                dataset_id=dataset.id,
                mode="HISTORICAL",
                source_label=f"Historical Forecast ({model_run.architecture})",
                plant_id=selected_plant,
                source_key=selected_source,
                target_timestamp=target_ts_str,
                horizon_step=step,
                predicted_power_kw=round(pred_kw, 4),
                actual_power_kw=round(actual_kw, 4) if actual_kw is not None else None,
                abs_error_kw=round(abs_err, 4) if abs_err is not None else None,
                low_generation_alert=is_low_alert,
                metadata_json=json.dumps({
                    "algorithm_key": model_run.algorithm_key,
                    "version_tag": model_run.version_tag,
                }),
            )
        )

    db.commit()

    pred_values = [p["predicted_power_kw"] for p in predictions]
    peak_kw = max(pred_values) if pred_values else 0.0
    total_kwh = sum(pred_values) * (interval_minutes / 60.0)
    horizon_mae = float(np.mean(abs_errors)) if abs_errors else None
    horizon_rmse = float(np.sqrt(np.mean(sq_errors))) if sq_errors else None

    logger.info(
        f"Historical forecast completed: model={model_run.id} ({model_run.algorithm_key}), steps={horizon_steps}, peak={peak_kw:.2f} kW"
    )

    return {
        "data_mode": "HISTORICAL",
        "model_id": model_run.id,
        "model_name": model_run.model_name,
        "algorithm_key": model_run.algorithm_key,
        "architecture": model_run.architecture,
        "version_tag": model_run.version_tag,
        "dataset_id": dataset.id,
        "dataset_name": dataset.name,
        "plant_id": selected_plant,
        "source_key": selected_source,
        "horizon_steps": horizon_steps,
        "interval_minutes": interval_minutes,
        "peak_predicted_kw": round(peak_kw, 3),
        "total_predicted_energy_kwh": round(total_kwh, 3),
        "horizon_mae_kw": round(horizon_mae, 4) if horizon_mae is not None else None,
        "horizon_rmse_kw": round(horizon_rmse, 4) if horizon_rmse is not None else None,
        "low_generation_alert_count": low_gen_alerts,
        "predictions": predictions,
    }
