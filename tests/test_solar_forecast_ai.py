import io
import os
import sys
import tempfile
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")

TMP_DB = Path(tempfile.gettempdir()) / "solar_forecast_test.db"
if TMP_DB.exists():
    TMP_DB.unlink()
os.environ["SOLAR_DB_PATH"] = str(TMP_DB)

BACKEND_DIR = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from app.main import app  # noqa: E402
from app.database.db import init_db  # noqa: E402


def _make_kaggle_bundle_zip() -> bytes:
    start = datetime(2020, 5, 15, 0, 0)
    gen_rows = []
    wx_rows = []
    for i in range(96):
        ts = (start + timedelta(minutes=15 * i)).strftime("%d-%m-%Y %H:%M")
        hour = (start + timedelta(minutes=15 * i)).hour
        irrad = max(0.0, (1.0 - abs(hour - 12) / 6.0) * 0.85) if 6 <= hour <= 18 else 0.0
        amb = 24.0 + irrad * 6.0
        mod = amb + irrad * 15.0
        for inv in ("INV_A", "INV_B"):
            ac = round(irrad * 220.0 + (5.0 if inv == "INV_A" else 0.0), 3)
            gen_rows.append({
                "DATE_TIME": ts,
                "PLANT_ID": 4135001,
                "SOURCE_KEY": inv,
                "DC_POWER": round(ac * 1.03, 3),
                "AC_POWER": ac,
                "DAILY_YIELD": round(i * 12.5, 2),
                "TOTAL_YIELD": round(100000 + i * 12.5, 2),
            })
        wx_rows.append({
            "DATE_TIME": ts,
            "PLANT_ID": 4135001,
            "SOURCE_KEY": "WX_1",
            "AMBIENT_TEMPERATURE": round(amb, 2),
            "MODULE_TEMPERATURE": round(mod, 2),
            "IRRADIATION": round(irrad, 4),
        })

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("Plant_1_Generation_Data.csv", pd.DataFrame(gen_rows).to_csv(index=False))
        zf.writestr("Plant_1_Weather_Sensor_Data.csv", pd.DataFrame(wx_rows).to_csv(index=False))
    buf.seek(0)
    return buf.read()


def test_end_to_end_pipeline():
    init_db()
    with TestClient(app) as client:
        # 1. Health
        res = client.get("/api/health")
        assert res.status_code == 200
        assert res.json()["service"] == "SOLAR FORECAST AI FastAPI"

        # 2. Upload Kaggle ZIP bundle
        zip_bytes = _make_kaggle_bundle_zip()
        up = client.post(
            "/api/datasets/upload",
            files={"files": ("kaggle_plant1.zip", zip_bytes, "application/zip")},
            data={"name": "Test Kaggle Plant 1"},
        )
        assert up.status_code == 200, up.text
        ds_id = up.json()["dataset"]["id"]

        # 3. Health check (verify no invented humidity/cloud cover)
        hc = client.get(f"/api/datasets/{ds_id}/health-check")
        assert hc.status_code == 200
        hc_data = hc.json()
        assert "HUMIDITY" not in hc_data["detected_columns"]
        assert "Humidity and cloud cover" in hc_data["unsupported_columns_note"]

        # 4. 12-Step preprocessing
        prep = client.post(
            f"/api/datasets/{ds_id}/preprocess",
            json={"aggregation_mode": "plant_level", "lookback_steps": 6, "lag_steps": [1, 2, 4]},
        )
        assert prep.status_code == 200, prep.text
        prep_id = prep.json()["preprocessing_run_id"]
        assert prep.json()["split_summary"]["train_pct"] == 70

        # 5. Train All 5 Algorithms (2 epochs for fast test)
        train_all = client.post(
            "/api/models/train-all",
            json={
                "dataset_id": ds_id,
                "preprocessing_run_id": prep_id,
                "lookback_steps": 6,
                "epochs": 2,
                "batch_size": 16,
                "gru_units": 16,
                "ann_units": 16,
            },
        )
        assert train_all.status_code == 200, train_all.text
        batch_id = train_all.json()["batch_id"]
        assert len(train_all.json()["training_ids"]) == 5

        comp = client.get(f"/api/models/comparison?batch_id={batch_id}")
        assert comp.status_code == 200
        comp_data = comp.json()
        assert comp_data["evaluation_complete"] is True
        assert comp_data["best_algorithm"] is not None
        assert len(comp_data["algorithms"]) == 5

        best_model_id = comp_data["best_algorithm"]["model_id"]
        sel = client.post("/api/models/select", json={"model_id": best_model_id})
        assert sel.status_code == 200
        assert sel.json()["active_model"]["id"] == best_model_id

        # 6. Historical forecast
        hf = client.post(
            "/api/forecast/historical",
            json={"model_id": best_model_id, "dataset_id": ds_id, "horizon_steps": 8},
        )
        assert hf.status_code == 200, hf.text
        assert len(hf.json()["predictions"]) == 8

        # 7. Real-time lookback & live inference + reconciliation
        base_dt = datetime(2026, 6, 1, 10, 0)
        for i in range(6):
            ts = (base_dt + timedelta(minutes=15 * i)).strftime("%Y-%m-%d %H:%M:%S")
            ing = client.post(
                "/api/realtime/ingest",
                json={
                    "timestamp": ts,
                    "plant_id": "Plant 1",
                    "source_key": "Test_Inv",
                    "ambient_temperature": 29.0,
                    "module_temperature": 41.0,
                    "irradiation": 0.72,
                    "ac_power_kw": 160.0 + i * 3.0,
                    "source_type": "REST",
                    "data_mode": "LIVE",
                },
            )
            assert ing.status_code == 200, ing.text
        assert ing.json()["buffer_ready"] is True
        assert ing.json()["forecast"]["predicted_power_kw"] >= 0.0

        # Reconcile predicted target timestamp
        target_ts = ing.json()["forecast"]["target_timestamp"]
        rec = client.post(
            "/api/realtime/ingest",
            json={
                "timestamp": target_ts,
                "plant_id": "Plant 1",
                "source_key": "Test_Inv",
                "ambient_temperature": 29.5,
                "module_temperature": 41.5,
                "irradiation": 0.74,
                "ac_power_kw": 182.0,
                "source_type": "REST",
                "data_mode": "LIVE",
            },
        )
        assert rec.status_code == 200

        # 8. Comparison Reports (xlsx, csv, pdf)
        for fmt in ("xlsx", "csv", "pdf"):
            rep = client.get(f"/api/reports/comparison?file_format={fmt}&batch_id={batch_id}")
            assert rep.status_code == 200, f"Failed {fmt}"
            assert len(rep.content) > 100
