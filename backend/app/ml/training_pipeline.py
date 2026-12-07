import json
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from app.core.config import SAVED_MODELS_DIR, logger
from app.database.db import SessionLocal
from app.database.models import Dataset, ModelEvaluation, ModelTrainingRun, PreprocessingRun
from app.ml.ann_gru_model import (
    ALGORITHM_DISPLAY_MAP,
    build_model_for_algorithm,
    get_architecture_descriptor,
    normalize_algorithm_key,
)
from app.ml.kaggle_preprocessing import build_sliding_windows, run_12_step_preprocessing


def _compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    y_t = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_p = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    n = max(1, len(y_t))
    diff = y_t - y_p

    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(np.square(diff))))

    ss_res = float(np.sum(np.square(diff)))
    mean_true = float(np.mean(y_t))
    ss_tot = float(np.sum(np.square(y_t - mean_true)))
    r2 = float(1.0 - (ss_res / ss_tot)) if ss_tot > 1e-9 else 0.0

    non_zero_mask = np.abs(y_t) > 1e-3
    evaluated_cnt = int(np.sum(non_zero_mask))
    excluded_cnt = int(len(y_t) - evaluated_cnt)
    if evaluated_cnt > 0:
        mape = float(np.mean(np.abs(diff[non_zero_mask] / y_t[non_zero_mask])) * 100.0)
        mape_rounded: Optional[float] = round(mape, 4)
    else:
        mape_rounded = None

    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "r2_score_pct": round(r2 * 100.0, 2),
        "mape": mape_rounded,
        "mape_excluded_zero_count": excluded_cnt,
        "mape_evaluated_count": evaluated_cnt,
        "n_samples": n,
    }


def _compute_error_distribution(y_true: np.ndarray, y_pred: np.ndarray, bins: int = 10) -> List[Dict[str, Any]]:
    residuals = np.asarray(y_pred, dtype=np.float64).reshape(-1) - np.asarray(y_true, dtype=np.float64).reshape(-1)
    if len(residuals) == 0:
        return []
    counts, edges = np.histogram(residuals, bins=bins)
    dist = []
    for i in range(len(counts)):
        dist.append({
            "bin_label": f"{edges[i]:.1f} to {edges[i + 1]:.1f}",
            "bin_mid": round(float((edges[i] + edges[i + 1]) / 2.0), 2),
            "count": int(counts[i]),
        })
    return dist


def ensure_shared_preprocessing_run(
    db,
    dataset: Dataset,
    lookback_steps: int,
    selected_features: Optional[List[str]] = None,
    requested_prep_id: Optional[int] = None,
) -> PreprocessingRun:
    prep_run = None
    if requested_prep_id:
        prep_run = db.query(PreprocessingRun).filter(PreprocessingRun.id == requested_prep_id).first()

    if prep_run is None:
        latest = (
            db.query(PreprocessingRun)
            .filter(PreprocessingRun.dataset_id == dataset.id)
            .order_by(PreprocessingRun.id.desc())
            .first()
        )
        if latest and latest.lookback_steps == lookback_steps:
            if not selected_features or json.loads(latest.feature_order_json or "[]") == selected_features:
                prep_run = latest

    if (
        prep_run is None
        or prep_run.lookback_steps != lookback_steps
        or (selected_features and json.loads(prep_run.feature_order_json or "[]") != selected_features)
    ):
        prep_res = run_12_step_preprocessing(
            dataset_id=dataset.id,
            raw_file_path=dataset.raw_file_path,
            weather_file_path=dataset.weather_file_path,
            lookback_steps=lookback_steps,
            selected_features=selected_features,
        )
        prep_run = PreprocessingRun(
            dataset_id=dataset.id,
            aggregation_mode="plant_level",
            lookback_steps=lookback_steps,
            interval_minutes=prep_res["after_stats"]["interval_minutes"],
            target_column=prep_res["target_column"],
            feature_order_json=json.dumps(prep_res["feature_order"]),
            before_stats_json=json.dumps(prep_res["before_stats"]),
            after_stats_json=json.dumps(prep_res["after_stats"]),
            split_summary_json=json.dumps(prep_res["split_summary"]),
            outlier_report_json=json.dumps(prep_res["outlier_report"]),
            processed_file_path=prep_res["processed_file_path"],
            scaler_bundle_path=prep_res["scaler_bundle_path"],
        )
        db.add(prep_run)
        dataset.processed_file_path = prep_res["processed_file_path"]
        dataset.status = "preprocessed"
        db.commit()
        db.refresh(prep_run)

    return prep_run


def train_algorithm_job(
    training_run_id: int,
    on_epoch_log: Optional[Callable[[Dict[str, Any]], None]] = None,
    activate_on_complete: bool = True,
) -> None:
    from tensorflow import keras

    db = SessionLocal()
    try:
        run = db.query(ModelTrainingRun).filter(ModelTrainingRun.id == training_run_id).first()
        if not run:
            return
        dataset = db.query(Dataset).filter(Dataset.id == run.dataset_id).first()
        if not dataset:
            run.status = "failed"
            run.error_message = "Associated dataset not found."
            db.commit()
            return

        algo_key = normalize_algorithm_key(run.algorithm_key or "hybrid_ann_gru")
        algo_label = ALGORITHM_DISPLAY_MAP[algo_key]
        run.algorithm_key = algo_key
        run.architecture = algo_label
        run.status = "running"
        run.logs_text += f"[{datetime.now(timezone.utc).isoformat()}] Starting {algo_label} training pipeline...\n"
        db.commit()

        hparams = json.loads(run.hyperparameters_json or "{}")
        selected_features = json.loads(run.feature_order_json or "[]") or None

        prep_run = ensure_shared_preprocessing_run(
            db,
            dataset=dataset,
            lookback_steps=run.lookback_steps,
            selected_features=selected_features,
            requested_prep_id=run.preprocessing_run_id,
        )
        run.preprocessing_run_id = prep_run.id

        df = pd.read_csv(prep_run.processed_file_path)
        scaler_bundle = joblib.load(prep_run.scaler_bundle_path)
        feature_scaler = scaler_bundle["feature_scaler"]
        target_scaler = scaler_bundle["target_scaler"]
        feature_order = scaler_bundle["feature_order"]
        target_column = scaler_bundle["target_column"]
        lookback_steps = int(scaler_bundle["lookback_steps"])
        train_end = int(scaler_bundle["train_end_idx"])
        val_end = int(scaler_bundle["val_end_idx"])

        run.feature_order_json = json.dumps(feature_order)
        run.target_column = target_column

        train_df = df.iloc[:train_end].copy()
        val_df = df.iloc[train_end:val_end].copy()
        test_df = df.iloc[val_end:].copy()

        X_train, y_train, _, _ = build_sliding_windows(
            train_df, feature_scaler, target_scaler, feature_order, target_column, lookback_steps
        )
        X_val, y_val, _, _ = build_sliding_windows(
            val_df, feature_scaler, target_scaler, feature_order, target_column, lookback_steps
        )
        X_test, y_test, ts_test, plants_test = build_sliding_windows(
            test_df, feature_scaler, target_scaler, feature_order, target_column, lookback_steps
        )

        gru_units = int(hparams.get("gru_units", 64))
        dropout_rate = float(hparams.get("dropout_rate", 0.2))
        ann_units = int(hparams.get("ann_units", 32))
        learning_rate = float(hparams.get("learning_rate", 0.001))
        batch_size = int(hparams.get("batch_size", 32))
        epochs = min(50, int(hparams.get("epochs", 50)))
        patience = int(hparams.get("early_stopping_patience", 8))

        arch_desc = get_architecture_descriptor(
            lookback_steps=lookback_steps,
            n_features=len(feature_order),
            gru_units=gru_units,
            dropout_rate=dropout_rate,
            ann_units=ann_units,
            algorithm_key=algo_key,
        )
        run.architecture_summary_json = json.dumps(arch_desc)
        run.logs_text += (
            f"Shared split sequences: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}, "
            f"Features={len(feature_order)}, Lookback={lookback_steps}\n"
        )
        db.commit()

        keras.utils.set_random_seed(42)
        model = build_model_for_algorithm(
            algorithm_key=algo_key,
            lookback_steps=lookback_steps,
            n_features=len(feature_order),
            gru_units=gru_units,
            dropout_rate=dropout_rate,
            ann_units=ann_units,
            learning_rate=learning_rate,
        )
        param_count = int(model.count_params())
        run.parameter_count = param_count

        model_dir = SAVED_MODELS_DIR / f"model_{run.id}_{algo_key}_{run.version_tag}"
        model_dir.mkdir(parents=True, exist_ok=True)
        model_file_path = model_dir / f"{algo_key}.keras"
        scaler_file_path = model_dir / "preprocessing_bundle.joblib"

        scaler_bundle["dataset_id"] = dataset.id
        scaler_bundle["preprocessing_run_id"] = prep_run.id
        scaler_bundle["training_run_id"] = run.id
        scaler_bundle["algorithm_key"] = algo_key
        joblib.dump(scaler_bundle, scaler_file_path)

        history_records: List[Dict[str, Any]] = []
        t0 = time.perf_counter()

        class DBProgressCallback(keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                logs = logs or {}
                ep = int(epoch + 1)
                loss_val = float(logs.get("loss", 0.0))
                val_loss_val = float(logs.get("val_loss", 0.0))
                mae_val = float(logs.get("mae", 0.0))
                val_mae_val = float(logs.get("val_mae", 0.0))
                entry = {
                    "epoch": ep,
                    "loss": round(loss_val, 6),
                    "val_loss": round(val_loss_val, 6),
                    "mae": round(mae_val, 6),
                    "val_mae": round(val_mae_val, 6),
                }
                history_records.append(entry)

                run.current_epoch = ep
                run.progress_pct = round(min(98.0, (ep / max(epochs, 1)) * 100.0), 1)
                run.history_json = json.dumps(history_records)
                run.logs_text += f"Epoch {ep}/{epochs} - loss: {loss_val:.5f} - val_loss: {val_loss_val:.5f}\n"
                db.commit()
                if on_epoch_log:
                    on_epoch_log({
                        "training_id": run.id,
                        "algorithm_key": algo_key,
                        "status": "running",
                        **entry,
                        "progress_pct": run.progress_pct,
                    })

        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=patience,
                restore_best_weights=True,
            ),
            keras.callbacks.ModelCheckpoint(
                filepath=str(model_file_path),
                monitor="val_loss",
                save_best_only=True,
            ),
            DBProgressCallback(),
        ]

        model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=0,
            shuffle=False,
        )

        model.save(model_file_path)
        duration_sec = round(time.perf_counter() - t0, 2)

        def _eval_split(X_arr: np.ndarray, y_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any], float]:
            inf_t0 = time.perf_counter()
            pred_scaled = model.predict(X_arr, verbose=0).reshape(-1, 1)
            inf_ms = round((time.perf_counter() - inf_t0) * 1000.0, 2)
            pred_kw = np.clip(target_scaler.inverse_transform(pred_scaled).reshape(-1), 0.0, None)
            true_kw = np.clip(target_scaler.inverse_transform(y_arr.reshape(-1, 1)).reshape(-1), 0.0, None)
            return true_kw, pred_kw, _compute_regression_metrics(true_kw, pred_kw), inf_ms

        _, _, train_metrics, _ = _eval_split(X_train, y_train)
        _, _, val_metrics, _ = _eval_split(X_val, y_val)
        test_true_kw, test_pred_kw, test_metrics, test_inf_ms = _eval_split(X_test, y_test)
        error_dist = _compute_error_distribution(test_true_kw, test_pred_kw, bins=10)

        sample_step = max(1, len(test_true_kw) // 160)
        samples = []
        for idx in range(0, len(test_true_kw), sample_step):
            samples.append({
                "timestamp": ts_test[idx],
                "plant": plants_test[idx],
                "actual_kw": round(float(test_true_kw[idx]), 3),
                "predicted_kw": round(float(test_pred_kw[idx]), 3),
                "error_kw": round(float(test_pred_kw[idx] - test_true_kw[idx]), 3),
            })

        if activate_on_complete:
            db.query(ModelTrainingRun).update({ModelTrainingRun.is_active: False})
            run.is_active = True
        else:
            has_any_active = (
                db.query(ModelTrainingRun)
                .filter(ModelTrainingRun.is_active.is_(True), ModelTrainingRun.status == "completed")
                .count()
                > 0
            )
            if not has_any_active:
                run.is_active = True

        run.status = "completed"
        run.progress_pct = 100.0
        run.model_file_path = str(model_file_path)
        run.scaler_file_path = str(scaler_file_path)
        run.training_duration_sec = duration_sec
        run.completed_at = datetime.now(timezone.utc)
        run.history_json = json.dumps(history_records)
        run.logs_text += (
            f"Completed in {duration_sec}s | Params={param_count} | Inference={test_inf_ms}ms | "
            f"Test MAE={test_metrics['mae']} kW, RMSE={test_metrics['rmse']} kW, R²={test_metrics['r2']} ({test_metrics['r2_score_pct']}%)\n"
        )

        existing_eval = db.query(ModelEvaluation).filter(ModelEvaluation.training_run_id == run.id).first()
        if existing_eval:
            db.delete(existing_eval)
            db.flush()

        evaluation = ModelEvaluation(
            training_run_id=run.id,
            train_mae=train_metrics["mae"],
            train_rmse=train_metrics["rmse"],
            train_r2=train_metrics["r2"],
            train_mape=train_metrics["mape"],
            val_mae=val_metrics["mae"],
            val_rmse=val_metrics["rmse"],
            val_r2=val_metrics["r2"],
            val_mape=val_metrics["mape"],
            test_mae=test_metrics["mae"],
            test_rmse=test_metrics["rmse"],
            test_r2=test_metrics["r2"],
            test_mape=test_metrics["mape"],
            mape_excluded_zero_count=test_metrics["mape_excluded_zero_count"],
            mape_evaluated_count=test_metrics["mape_evaluated_count"],
            r2_score_pct=test_metrics["r2_score_pct"],
            inference_time_ms=test_inf_ms,
            error_distribution_json=json.dumps(error_dist),
            samples_json=json.dumps(samples),
        )
        db.add(evaluation)
        db.commit()

        keras.backend.clear_session()

        if on_epoch_log:
            on_epoch_log({
                "training_id": run.id,
                "algorithm_key": algo_key,
                "status": "completed",
                "progress_pct": 100.0,
            })
    except Exception as exc:
        logger.exception(f"Training run {training_run_id} failed: {exc}")
        run = db.query(ModelTrainingRun).filter(ModelTrainingRun.id == training_run_id).first()
        if run:
            run.status = "failed"
            run.error_message = str(exc)
            run.logs_text += f"ERROR: {exc}\n"
            db.commit()
            if on_epoch_log:
                on_epoch_log({
                    "training_id": run.id,
                    "algorithm_key": run.algorithm_key,
                    "status": "failed",
                    "error_message": str(exc),
                })
    finally:
        db.close()


def train_hybrid_ann_gru_job(
    training_run_id: int,
    on_epoch_log: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> None:
    train_algorithm_job(training_run_id, on_epoch_log=on_epoch_log, activate_on_complete=True)


def train_all_algorithms_job(
    run_ids: List[int],
    on_epoch_log: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> None:
    for rid in run_ids:
        train_algorithm_job(rid, on_epoch_log=on_epoch_log, activate_on_complete=False)

    db = SessionLocal()
    try:
        completed = (
            db.query(ModelTrainingRun)
            .filter(ModelTrainingRun.id.in_(run_ids), ModelTrainingRun.status == "completed")
            .all()
        )
        with_eval = [m for m in completed if m.evaluation is not None]
        if with_eval:
            winner = sorted(
                with_eval,
                key=lambda m: (m.evaluation.test_mae, m.evaluation.test_rmse, -m.evaluation.test_r2),
            )[0]
            db.query(ModelTrainingRun).update({ModelTrainingRun.is_active: False})
            winner.is_active = True
            db.commit()
    finally:
        db.close()
