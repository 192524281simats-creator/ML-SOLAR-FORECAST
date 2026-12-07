import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Font, PatternFill
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Image as RLImage, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from app.core.config import REPORTS_DIR
from app.database.models import GeneratedReport, ModelTrainingRun, PredictionHistory, PreprocessingRun
from app.ml.comparison_engine import build_comparison_payload


def _safe_report_path(file_path_str: str) -> Path:
    base = REPORTS_DIR.resolve()
    target = Path(file_path_str).resolve()
    if not str(target).startswith(str(base)):
        raise ValueError("Unsafe report file path rejected.")
    return target


def _create_comparison_chart_png(payload: Dict[str, Any], out_png: Path) -> Optional[Path]:
    completed = [a for a in payload.get("algorithms", []) if a.get("test_mae") is not None]
    if not completed:
        return None

    labels = [a["algorithm_label"] for a in completed]
    maes = [a["test_mae"] for a in completed]
    rmses = [a["test_rmse"] for a in completed]
    r2_pcts = [a.get("r2_score_pct") or 0.0 for a in completed]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=140)
    x = range(len(labels))
    width = 0.35

    axes[0].bar([i - width / 2 for i in x], maes, width=width, label="Test MAE (kW)", color="#0EA5E9")
    axes[0].bar([i + width / 2 for i in x], rmses, width=width, label="Test RMSE (kW)", color="#0B1528")
    axes[0].set_xticks(list(x))
    axes[0].set_xticklabels(labels, rotation=15, fontsize=9)
    axes[0].set_ylabel("Error (kW)")
    axes[0].set_title("Error Comparison (Lower is Better)")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    axes[1].bar(list(x), r2_pcts, width=0.5, color="#10B981")
    axes[1].set_xticks(list(x))
    axes[1].set_xticklabels(labels, rotation=15, fontsize=9)
    axes[1].set_ylabel("R² Score (%)")
    axes[1].set_title("Explained Variance R² (%)")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    fig.suptitle("SOLAR FORECAST AI — 5-Algorithm Benchmark Comparison", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def generate_comparison_report_file(
    db,
    file_format: str,
    title: Optional[str] = None,
    dataset_id: Optional[int] = None,
    batch_id: Optional[str] = None,
) -> GeneratedReport:
    payload = build_comparison_payload(db, dataset_id=dataset_id, batch_id=batch_id)
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    report_title = title or f"Multi-Algorithm Benchmark Comparison ({ts_tag})"
    safe_base = REPORTS_DIR / f"comparison_{ts_tag}"

    algos = payload.get("algorithms", [])
    best = payload.get("best_algorithm")
    research = payload.get("ann_gru_research", [])

    if file_format == "csv":
        out_path = _safe_report_path(f"{safe_base}.csv")
        headers = [
            "Algorithm", "Status", "Rank", "Train MAE (kW)", "Val MAE (kW)",
            "Test MAE (kW)", "Test RMSE (kW)", "Test R2", "R2 Score (%)",
            "Test MAPE (%)", "Training Time (s)", "Inference (ms)", "Parameters",
        ]
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["SOLAR FORECAST AI — Multi-Algorithm Comparison Report"])
            writer.writerow(["Dataset", (payload.get("dataset") or {}).get("name", "N/A")])
            if best:
                writer.writerow(["Best Algorithm", f"{best['algorithm_name']} (Test MAE={best['test_mae']} kW, RMSE={best['test_rmse']} kW, R2={best['test_r2']})"])
            writer.writerow([])
            writer.writerow(headers)
            for a in algos:
                writer.writerow([
                    a["algorithm_full_name"], a["status"], a.get("rank") or "-",
                    a.get("train_mae"), a.get("val_mae"),
                    a.get("test_mae"), a.get("test_rmse"), a.get("test_r2"),
                    a.get("r2_score_pct"), a.get("test_mape") if a.get("test_mape") is not None else "N/A",
                    a.get("training_time_sec"), a.get("inference_time_ms"), a.get("parameter_count"),
                ])

    elif file_format == "xlsx":
        out_path = _safe_report_path(f"{safe_base}.xlsx")
        wb = Workbook()
        ws = wb.active
        ws.title = "Algorithm Comparison"

        header_fill = PatternFill(start_color="0B1528", end_color="0B1528", fill_type="solid")
        header_font = Font(color="FFFFFF", bold=True)

        ws.append(["SOLAR FORECAST AI — 5-Algorithm Benchmark Report"])
        ws["A1"].font = Font(size=14, bold=True)
        ws.append(["Dataset", (payload.get("dataset") or {}).get("name", "N/A")])
        if best:
            ws.append(["Best Algorithm", best["algorithm_name"], f"Test MAE: {best['test_mae']} kW", f"RMSE: {best['test_rmse']} kW", f"R2: {best['test_r2']}"])
            ws.append(["Selection Reason", best["selection_reason"]])
        ws.append([])

        cols = [
            "Rank", "Algorithm", "Status", "Train MAE (kW)", "Val MAE (kW)",
            "Test MAE (kW)", "Test RMSE (kW)", "Test R²", "R² Score (%)",
            "Test MAPE (%)", "Train Time (s)", "Inference (ms)", "Parameters", "Active",
        ]
        ws.append(cols)
        hdr_row = ws.max_row
        for c_idx in range(1, len(cols) + 1):
            cell = ws.cell(row=hdr_row, column=c_idx)
            cell.fill = header_fill
            cell.font = header_font

        for a in algos:
            ws.append([
                a.get("rank") or "-",
                a["algorithm_full_name"],
                a["status"],
                a.get("train_mae"),
                a.get("val_mae"),
                a.get("test_mae"),
                a.get("test_rmse"),
                a.get("test_r2"),
                a.get("r2_score_pct"),
                a.get("test_mape") if a.get("test_mape") is not None else "N/A (all zeros)",
                a.get("training_time_sec"),
                a.get("inference_time_ms"),
                a.get("parameter_count"),
                "YES" if a.get("is_active") else "NO",
            ])

        chart_png = _create_comparison_chart_png(payload, _safe_report_path(f"{safe_base}_chart.png"))
        if chart_png and chart_png.exists():
            ws_chart = wb.create_sheet("Benchmark Charts")
            img = XLImage(str(chart_png))
            ws_chart.add_image(img, "A1")

        ws_res = wb.create_sheet("Hybrid ANN-GRU Research")
        ws_res.append(["Baseline Comparison", "Baseline MAE", "Hybrid ANN-GRU MAE", "MAE Improvement (%)", "RMSE Improvement (%)", "Verdict", "Summary"])
        for c_idx in range(1, 8):
            ws_res.cell(row=1, column=c_idx).fill = header_fill
            ws_res.cell(row=1, column=c_idx).font = header_font
        for r in research:
            ws_res.append([
                r["comparison_title"], r["baseline_mae"], r["hybrid_mae"],
                r["mae_improvement_pct"], r["rmse_improvement_pct"], r["verdict"], r["summary"],
            ])

        wb.save(out_path)

    else:
        out_path = _safe_report_path(f"{safe_base}.pdf")
        doc = SimpleDocTemplate(str(out_path), pagesize=letter)
        styles = getSampleStyleSheet()
        story: List[Any] = [
            Paragraph("SOLAR FORECAST AI — Multi-Algorithm Benchmark Report", styles["Title"]),
            Spacer(1, 8),
            Paragraph(f"Dataset: {(payload.get('dataset') or {}).get('name', 'N/A')}", styles["Normal"]),
        ]
        if best:
            story.append(Spacer(1, 6))
            story.append(Paragraph(f"<b>Best Algorithm:</b> {best['algorithm_name']} | Test MAE: {best['test_mae']} kW | RMSE: {best['test_rmse']} kW | R²: {best['test_r2']}", styles["Normal"]))
            story.append(Paragraph(best["selection_reason"], styles["Normal"]))
        story.append(Spacer(1, 12))

        table_data = [["Rank", "Algorithm", "Test MAE", "Test RMSE", "Test R²", "R² (%)", "Time (s)"]]
        for a in algos:
            table_data.append([
                str(a.get("rank") or "-"),
                a["algorithm_label"],
                str(a.get("test_mae") if a.get("test_mae") is not None else "-"),
                str(a.get("test_rmse") if a.get("test_rmse") is not None else "-"),
                str(a.get("test_r2") if a.get("test_r2") is not None else "-"),
                str(a.get("r2_score_pct") if a.get("r2_score_pct") is not None else "-"),
                str(a.get("training_time_sec") if a.get("training_time_sec") is not None else "-"),
            ])
        tbl = Table(table_data, repeatRows=1)
        tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0B1528")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
        ]))
        story.append(tbl)

        chart_png = _create_comparison_chart_png(payload, _safe_report_path(f"{safe_base}_pdf_chart.png"))
        if chart_png and chart_png.exists():
            story.append(Spacer(1, 14))
            story.append(RLImage(str(chart_png), width=500, height=200))

        doc.build(story)

    rec = GeneratedReport(
        report_type="comparison",
        file_format=file_format,
        title=report_title,
        file_path=str(out_path),
    )
    db.add(rec)
    db.commit()
    db.refresh(rec)
    return rec


def generate_report_file(
    db,
    report_type: str,
    file_format: str,
    title: Optional[str] = None,
    model_id: Optional[int] = None,
    dataset_id: Optional[int] = None,
    batch_id: Optional[str] = None,
    mode_filter: Optional[str] = None,
) -> GeneratedReport:
    if report_type == "comparison":
        return generate_comparison_report_file(
            db, file_format=file_format, title=title, dataset_id=dataset_id, batch_id=batch_id
        )

    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    report_title = title or f"{report_type.replace('_', ' ').title()} Report ({ts_tag})"
    out_path = _safe_report_path(str(REPORTS_DIR / f"{report_type}_{ts_tag}.{file_format}"))

    headers: List[str] = []
    rows: List[List[Any]] = []

    if report_type == "evaluation":
        q = db.query(ModelTrainingRun).filter(ModelTrainingRun.status == "completed")
        if model_id:
            q = q.filter(ModelTrainingRun.id == model_id)
        runs = q.order_by(ModelTrainingRun.id.desc()).all()
        headers = ["Model ID", "Algorithm", "Version", "Train MAE", "Val MAE", "Test MAE", "Test RMSE", "Test R2", "R2 (%)", "Duration (s)"]
        for r in runs:
            ev = r.evaluation
            if ev:
                rows.append([r.id, r.architecture, r.version_tag, ev.train_mae, ev.val_mae, ev.test_mae, ev.test_rmse, ev.test_r2, ev.r2_score_pct, r.training_duration_sec])
    elif report_type == "preprocessing":
        runs = db.query(PreprocessingRun).order_by(PreprocessingRun.id.desc()).all()
        headers = ["Run ID", "Dataset ID", "Aggregation", "Lookback", "Interval (m)", "Target", "Feature Count"]
        for p in runs:
            feats = json.loads(p.feature_order_json or "[]")
            rows.append([p.id, p.dataset_id, p.aggregation_mode, p.lookback_steps, p.interval_minutes, p.target_column, len(feats)])
    else:
        q = db.query(PredictionHistory)
        if mode_filter:
            q = q.filter(PredictionHistory.mode == mode_filter)
        elif report_type == "historical_forecast":
            q = q.filter(PredictionHistory.mode == "HISTORICAL")
        elif report_type == "live_monitoring":
            q = q.filter(PredictionHistory.mode.in_(["LIVE", "SIMULATED"]))
        preds = q.order_by(PredictionHistory.id.desc()).limit(500).all()
        headers = ["ID", "Mode", "Plant", "Source", "Timestamp", "Predicted (kW)", "Actual (kW)", "Abs Error (kW)", "Alert"]
        for p in preds:
            rows.append([p.id, p.mode, p.plant_id, p.source_label, p.target_timestamp, p.predicted_power_kw, p.actual_power_kw, p.abs_error_kw, p.low_generation_alert])

    if file_format == "csv":
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            writer.writerows(rows)
    elif file_format == "xlsx":
        wb = Workbook()
        ws = wb.active
        ws.title = report_type[:31]
        ws.append(headers)
        for c_idx in range(1, len(headers) + 1):
            ws.cell(row=1, column=c_idx).fill = PatternFill(start_color="0B1528", end_color="0B1528", fill_type="solid")
            ws.cell(row=1, column=c_idx).font = Font(color="FFFFFF", bold=True)
        for row in rows:
            ws.append(row)
        wb.save(out_path)
    else:
        doc = SimpleDocTemplate(str(out_path), pagesize=letter)
        styles = getSampleStyleSheet()
        story = [Paragraph(f"SOLAR FORECAST AI — {report_title}", styles["Title"]), Spacer(1, 12)]
        tbl = Table([headers, *[[str(x) if x is not None else "-" for x in r] for r in rows[:60]]], repeatRows=1)
        tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0B1528")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
        ]))
        story.append(tbl)
        doc.build(story)

    rec = GeneratedReport(
        report_type=report_type,
        file_format=file_format,
        title=report_title,
        file_path=str(out_path),
    )
    db.add(rec)
    db.commit()
    db.refresh(rec)
    return rec
