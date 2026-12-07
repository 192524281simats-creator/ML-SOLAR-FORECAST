import json
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from app.database.models import Dataset, ModelTrainingRun, PreprocessingRun
from app.ml.ann_gru_model import ALGORITHM_DISPLAY_MAP, ALGORITHM_SHORT_MAP, SUPPORTED_ALGORITHMS


def _status_display(raw_status: str) -> str:
    mapping = {
        "waiting": "Waiting",
        "queued": "Waiting",
        "running": "Training",
        "completed": "Completed",
        "failed": "Failed",
    }
    return mapping.get(raw_status, raw_status.title())


def _select_comparable_runs(
    db: Session,
    dataset_id: Optional[int] = None,
    batch_id: Optional[str] = None,
) -> List[ModelTrainingRun]:
    if batch_id:
        return (
            db.query(ModelTrainingRun)
            .filter(ModelTrainingRun.experiment_batch_id == batch_id)
            .order_by(ModelTrainingRun.id.asc())
            .all()
        )

    q = db.query(ModelTrainingRun)
    if dataset_id:
        q = q.filter(ModelTrainingRun.dataset_id == dataset_id)
    latest_run = q.order_by(ModelTrainingRun.id.desc()).first()
    if not latest_run:
        return []

    candidates = (
        db.query(ModelTrainingRun)
        .filter(ModelTrainingRun.dataset_id == latest_run.dataset_id)
        .order_by(ModelTrainingRun.id.desc())
        .all()
    )
    if latest_run.preprocessing_run_id:
        candidates = [c for c in candidates if c.preprocessing_run_id == latest_run.preprocessing_run_id]
    elif latest_run.experiment_batch_id:
        candidates = [c for c in candidates if c.experiment_batch_id == latest_run.experiment_batch_id]

    seen_algos = {}
    for run in candidates:
        if run.algorithm_key not in seen_algos:
            seen_algos[run.algorithm_key] = run

    order = [a["key"] for a in SUPPORTED_ALGORITHMS]
    return sorted(seen_algos.values(), key=lambda r: order.index(r.algorithm_key) if r.algorithm_key in order else 99)


def build_comparison_payload(
    db: Session,
    dataset_id: Optional[int] = None,
    batch_id: Optional[str] = None,
) -> Dict[str, Any]:
    runs = _select_comparable_runs(db, dataset_id=dataset_id, batch_id=batch_id)
    if not runs:
        return {
            "has_runs": False,
            "evaluation_complete": False,
            "dataset": None,
            "preprocessing": None,
            "batch_id": batch_id,
            "algorithms": [],
            "best_algorithm": None,
            "trade_off_notes": [],
            "ann_gru_research": [],
            "aligned_predictions": [],
        }

    ds = db.query(Dataset).filter(Dataset.id == runs[0].dataset_id).first()
    prep = (
        db.query(PreprocessingRun).filter(PreprocessingRun.id == runs[0].preprocessing_run_id).first()
        if runs[0].preprocessing_run_id
        else None
    )

    pending = [r for r in runs if r.status in {"waiting", "queued", "running"}]
    completed_with_eval = [r for r in runs if r.status == "completed" and r.evaluation is not None]

    ranked = sorted(
        completed_with_eval,
        key=lambda r: (r.evaluation.test_mae, r.evaluation.test_rmse, -r.evaluation.test_r2),
    )
    rank_map = {r.id: idx + 1 for idx, r in enumerate(ranked)}

    algo_rows: List[Dict[str, Any]] = []
    for r in runs:
        ev = r.evaluation
        algo_rows.append({
            "model_id": r.id,
            "version_tag": r.version_tag,
            "algorithm_key": r.algorithm_key,
            "algorithm_label": ALGORITHM_SHORT_MAP.get(r.algorithm_key, r.architecture),
            "algorithm_full_name": ALGORITHM_DISPLAY_MAP.get(r.algorithm_key, r.architecture),
            "status": _status_display(r.status),
            "raw_status": r.status,
            "is_active": r.is_active,
            "progress_pct": r.progress_pct,
            "current_epoch": r.current_epoch,
            "total_epochs": r.total_epochs,
            "training_time_sec": r.training_duration_sec,
            "inference_time_ms": ev.inference_time_ms if ev else None,
            "parameter_count": r.parameter_count,
            "lookback_steps": r.lookback_steps,
            "error_message": r.error_message,
            "rank": rank_map.get(r.id),
            "train_mae": ev.train_mae if ev else None,
            "train_rmse": ev.train_rmse if ev else None,
            "train_r2": ev.train_r2 if ev else None,
            "val_mae": ev.val_mae if ev else None,
            "val_rmse": ev.val_rmse if ev else None,
            "val_r2": ev.val_r2 if ev else None,
            "test_mae": ev.test_mae if ev else None,
            "test_rmse": ev.test_rmse if ev else None,
            "test_r2": ev.test_r2 if ev else None,
            "r2_score_pct": ev.r2_score_pct if ev and ev.r2_score_pct is not None else (round(ev.test_r2 * 100.0, 2) if ev else None),
            "test_mape": ev.test_mape if ev else None,
            "mape_excluded_zero_count": ev.mape_excluded_zero_count if ev else 0,
            "mape_evaluated_count": ev.mape_evaluated_count if ev else 0,
            "error_distribution": json.loads(ev.error_distribution_json or "[]") if ev else [],
        })

    evaluation_complete = len(pending) == 0 and len(ranked) > 0
    best_algorithm = None
    trade_off_notes: List[str] = []

    if evaluation_complete:
        winner = ranked[0]
        wev = winner.evaluation
        best_rmse_run = min(ranked, key=lambda r: r.evaluation.test_rmse)
        best_r2_run = max(ranked, key=lambda r: r.evaluation.test_r2)

        metrics_agree = (best_rmse_run.id == winner.id) and (best_r2_run.id == winner.id)
        if not metrics_agree:
            if best_rmse_run.id != winner.id:
                trade_off_notes.append(
                    f"{ALGORITHM_SHORT_MAP.get(winner.algorithm_key)} achieved the lowest primary MAE ({wev.test_mae} kW), "
                    f"whereas {ALGORITHM_SHORT_MAP.get(best_rmse_run.algorithm_key)} achieved a lower RMSE "
                    f"({best_rmse_run.evaluation.test_rmse} kW vs {wev.test_rmse} kW), meaning fewer large outlier errors."
                )
            if best_r2_run.id != winner.id:
                trade_off_notes.append(
                    f"{ALGORITHM_SHORT_MAP.get(best_r2_run.algorithm_key)} achieved the highest R² "
                    f"({best_r2_run.evaluation.test_r2}, {round(best_r2_run.evaluation.test_r2 * 100, 2)}%), "
                    f"while {ALGORITHM_SHORT_MAP.get(winner.algorithm_key)} led on MAE."
                )

        reason = (
            f"Selected automatically based on lowest unseen test MAE ({wev.test_mae} kW)"
            + (
                f", corroborated by lowest RMSE ({wev.test_rmse} kW) and highest R² ({wev.test_r2})."
                if metrics_agree
                else f". See metric trade-offs: RMSE={wev.test_rmse} kW, R²={wev.test_r2}."
            )
        )

        best_algorithm = {
            "model_id": winner.id,
            "version_tag": winner.version_tag,
            "algorithm_key": winner.algorithm_key,
            "algorithm_name": ALGORITHM_DISPLAY_MAP.get(winner.algorithm_key, winner.architecture),
            "algorithm_short": ALGORITHM_SHORT_MAP.get(winner.algorithm_key, winner.architecture),
            "test_mae": wev.test_mae,
            "test_rmse": wev.test_rmse,
            "test_r2": wev.test_r2,
            "r2_score_pct": wev.r2_score_pct if wev.r2_score_pct is not None else round(wev.test_r2 * 100.0, 2),
            "test_mape": wev.test_mape,
            "mape_excluded_zero_count": wev.mape_excluded_zero_count,
            "training_time_sec": winner.training_duration_sec,
            "inference_time_ms": wev.inference_time_ms,
            "metrics_agree": metrics_agree,
            "selection_reason": reason,
        }

    ann_gru_research: List[Dict[str, Any]] = []
    hybrid_run = next((r for r in completed_with_eval if r.algorithm_key == "hybrid_ann_gru"), None)
    if hybrid_run and hybrid_run.evaluation:
        hev = hybrid_run.evaluation
        for r in completed_with_eval:
            if r.algorithm_key == "hybrid_ann_gru":
                continue
            bev = r.evaluation
            mae_imp_pct = ((bev.test_mae - hev.test_mae) / bev.test_mae * 100.0) if bev.test_mae > 1e-9 else 0.0
            rmse_imp_pct = ((bev.test_rmse - hev.test_rmse) / bev.test_rmse * 100.0) if bev.test_rmse > 1e-9 else 0.0
            r2_diff = hev.test_r2 - bev.test_r2

            if mae_imp_pct > 0 and rmse_imp_pct > 0:
                verdict = "improved"
                summary = f"Hybrid ANN-GRU outperformed {ALGORITHM_SHORT_MAP.get(r.algorithm_key)} by {mae_imp_pct:.2f}% MAE and {rmse_imp_pct:.2f}% RMSE."
            elif mae_imp_pct < 0 and rmse_imp_pct < 0:
                verdict = "deteriorated"
                summary = f"{ALGORITHM_SHORT_MAP.get(r.algorithm_key)} outperformed Hybrid ANN-GRU by {abs(mae_imp_pct):.2f}% MAE and {abs(rmse_imp_pct):.2f}% RMSE on this test split."
            else:
                verdict = "mixed"
                summary = (
                    f"Mixed trade-off vs {ALGORITHM_SHORT_MAP.get(r.algorithm_key)}: "
                    f"MAE delta {mae_imp_pct:+.2f}%, RMSE delta {rmse_imp_pct:+.2f}%."
                )

            ann_gru_research.append({
                "baseline_key": r.algorithm_key,
                "baseline_label": ALGORITHM_SHORT_MAP.get(r.algorithm_key, r.architecture),
                "comparison_title": f"{ALGORITHM_SHORT_MAP.get(r.algorithm_key)} vs Hybrid ANN-GRU",
                "baseline_mae": bev.test_mae,
                "hybrid_mae": hev.test_mae,
                "mae_delta_kw": round(hev.test_mae - bev.test_mae, 4),
                "mae_improvement_pct": round(mae_imp_pct, 2),
                "baseline_rmse": bev.test_rmse,
                "hybrid_rmse": hev.test_rmse,
                "rmse_delta_kw": round(hev.test_rmse - bev.test_rmse, 4),
                "rmse_improvement_pct": round(rmse_imp_pct, 2),
                "baseline_r2": bev.test_r2,
                "hybrid_r2": hev.test_r2,
                "r2_delta": round(r2_diff, 4),
                "verdict": verdict,
                "summary": summary,
            })

    aligned_map: Dict[str, Dict[str, Any]] = {}
    for r in completed_with_eval:
        samples = json.loads(r.evaluation.samples_json or "[]")
        for s in samples:
            ts = s["timestamp"]
            if ts not in aligned_map:
                aligned_map[ts] = {
                    "timestamp": ts,
                    "plant": s.get("plant"),
                    "actual_kw": s["actual_kw"],
                }
            aligned_map[ts][f"{r.algorithm_key}_kw"] = s["predicted_kw"]
            aligned_map[ts][f"{r.algorithm_key}_err"] = s["error_kw"]

    aligned_predictions = sorted(aligned_map.values(), key=lambda x: x["timestamp"])

    return {
        "has_runs": True,
        "evaluation_complete": evaluation_complete,
        "pending_algorithms": [ALGORITHM_SHORT_MAP.get(r.algorithm_key, r.algorithm_key) for r in pending],
        "batch_id": runs[0].experiment_batch_id,
        "dataset": {
            "id": ds.id,
            "name": ds.name,
            "source": ds.source,
            "record_count": ds.record_count,
            "date_start": ds.date_start,
            "date_end": ds.date_end,
            "plant_label": ds.plant_label,
        }
        if ds
        else None,
        "preprocessing": {
            "id": prep.id,
            "aggregation_mode": prep.aggregation_mode,
            "lookback_steps": prep.lookback_steps,
            "interval_minutes": prep.interval_minutes,
            "target_column": prep.target_column,
            "feature_order": json.loads(prep.feature_order_json or "[]"),
            "split_summary": json.loads(prep.split_summary_json or "{}"),
        }
        if prep
        else None,
        "algorithms": algo_rows,
        "best_algorithm": best_algorithm,
        "trade_off_notes": trade_off_notes,
        "ann_gru_research": ann_gru_research,
        "aligned_predictions": aligned_predictions,
    }
