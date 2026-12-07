import asyncio
import json
import math
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
import numpy as np
import pandas as pd
from fastapi import WebSocket

from app.core.config import WEATHER_API_BASE_URL, logger
from app.database.db import SessionLocal
from app.database.models import (
    Dataset,
    ModelTrainingRun,
    PredictionHistory,
    RealtimeConnection,
    RealtimeMeasurement,
)
from app.ml.ann_gru_model import ALGORITHM_DISPLAY_MAP
from app.ml.historical_forecasting import load_saved_model_and_bundle
from app.schemas.schemas import (
    MqttConfigRequest,
    RealtimeIngestPayload,
    SettingsUpdateRequest,
    SimulationRequest,
    WeatherApiConfigRequest,
)


class LiveConnectionManager:
    def __init__(self) -> None:
        self.active_connections: List[WebSocket] = []
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def set_event_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket) -> None:
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def broadcast(self, message: Dict[str, Any]) -> None:
        dead: List[WebSocket] = []
        for ws in list(self.active_connections):
            try:
                await ws.send_json(message)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)

    def broadcast_sync(self, message: Dict[str, Any]) -> None:
        if self._loop and self._loop.is_running() and self.active_connections:
            try:
                asyncio.run_coroutine_threadsafe(self.broadcast(message), self._loop)
            except Exception as exc:
                logger.debug(f"WebSocket broadcast skipped: {exc}")


ws_manager = LiveConnectionManager()


def _parse_ts(ts_str: str) -> datetime:
    cleaned = ts_str.strip().replace("T", " ").replace("Z", "")
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%d-%m-%Y %H:%M:%S", "%d-%m-%Y %H:%M"):
        try:
            return datetime.strptime(cleaned[:19], fmt)
        except ValueError:
            continue
    try:
        return pd.to_datetime(ts_str).to_pydatetime().replace(tzinfo=None)
    except Exception:
        return datetime.now(timezone.utc).replace(tzinfo=None)


class RealtimeMonitoringEngine:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._buffers: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        self._mqtt_client: Any = None
        self._mqtt_connected: bool = False
        self._mqtt_config: Dict[str, Any] = {}
        self._sim_thread: Optional[threading.Thread] = None
        self._sim_stop_event: Optional[threading.Event] = None
        self._simulation_running: bool = False
        self._settings: Dict[str, Any] = {
            "default_lookback_steps": 24,
            "interval_minutes": 15,
            "low_generation_threshold_kw": 20.0,
            "weather_latitude": 13.0827,
            "weather_longitude": 80.2707,
        }

    def get_settings(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._settings)

    def update_settings(self, req: SettingsUpdateRequest) -> Dict[str, Any]:
        with self._lock:
            for field in (
                "default_lookback_steps",
                "interval_minutes",
                "low_generation_threshold_kw",
                "weather_latitude",
                "weather_longitude",
            ):
                val = getattr(req, field, None)
                if val is not None:
                    self._settings[field] = val
            return dict(self._settings)

    def _upsert_connection(
        self,
        db,
        source_type: str,
        status: str,
        config: Optional[Dict[str, Any]] = None,
        last_error: Optional[str] = None,
        touch_message: bool = False,
    ) -> None:
        conn = db.query(RealtimeConnection).filter(RealtimeConnection.source_type == source_type).first()
        now = datetime.now(timezone.utc)
        if not conn:
            conn = RealtimeConnection(
                source_type=source_type,
                status=status,
                config_json=json.dumps(config or {}),
                last_error=last_error,
                last_message_at=now if touch_message else None,
                updated_at=now,
            )
            db.add(conn)
        else:
            conn.status = status
            if config is not None:
                conn.config_json = json.dumps(config)
            conn.last_error = last_error
            if touch_message:
                conn.last_message_at = now
            conn.updated_at = now
        db.commit()

    def _hydrate_buffer_from_db(self, db, plant_id: str, source_key: str, max_items: int) -> None:
        key = (plant_id, source_key)
        if self._buffers.get(key):
            return
        rows = (
            db.query(RealtimeMeasurement)
            .filter(
                RealtimeMeasurement.plant_id == plant_id,
                RealtimeMeasurement.source_key == source_key,
            )
            .order_by(RealtimeMeasurement.id.desc())
            .limit(max_items)
            .all()
        )
        rows = list(reversed(rows))
        hydrated: List[Dict[str, Any]] = []
        for r in rows:
            dt = _parse_ts(r.timestamp)
            ac_val = float(r.ac_power_kw) if r.ac_power_kw is not None else 0.0
            row_dict = self._make_feature_row(
                timestamp_str=r.timestamp,
                dt=dt,
                ambient_temp=float(r.ambient_temperature or 25.0),
                module_temp=float(r.module_temperature or 32.0),
                irradiation=float(r.irradiation or 0.0),
                ac_power_kw=ac_val,
                dc_power_kw=round(ac_val * 1.03, 4),
                history=hydrated,
            )
            hydrated.append(row_dict)
        self._buffers[key] = hydrated[-max(96, max_items):]

    def _make_feature_row(
        self,
        timestamp_str: str,
        dt: datetime,
        ambient_temp: float,
        module_temp: float,
        irradiation: float,
        ac_power_kw: float,
        dc_power_kw: float,
        history: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        hour_dec = dt.hour + dt.minute / 60.0
        is_day = 1.0 if 5.5 <= hour_dec <= 18.5 else 0.0
        row = {
            "DATE_TIME": timestamp_str,
            "AMBIENT_TEMPERATURE": float(ambient_temp),
            "MODULE_TEMPERATURE": float(module_temp),
            "IRRADIATION": float(irradiation),
            "AC_POWER_KW": float(ac_power_kw),
            "DC_POWER_KW": float(dc_power_kw),
            "DAILY_YIELD": float(history[-1].get("DAILY_YIELD", 0.0)) + float(ac_power_kw) * 0.25 if history else float(ac_power_kw) * 0.25,
            "HOUR_SIN": math.sin(2.0 * math.pi * hour_dec / 24.0),
            "HOUR_COS": math.cos(2.0 * math.pi * hour_dec / 24.0),
            "DAY_OF_YEAR": float(dt.timetuple().tm_yday),
            "MONTH": float(dt.month),
            "IS_DAYLIGHT": is_day,
        }
        for lag in (1, 2, 4, 24):
            idx = len(history) - lag
            row[f"LAG_{lag}"] = float(history[idx]["AC_POWER_KW"]) if idx >= 0 else float(ac_power_kw)
        return row

    def ingest_measurement(self, db, payload: RealtimeIngestPayload) -> Dict[str, Any]:
        dt = _parse_ts(payload.timestamp)
        ts_clean = dt.strftime("%Y-%m-%d %H:%M:%S")
        data_mode = "SIMULATED" if payload.source_type == "SIMULATION" else payload.data_mode

        active_model = (
            db.query(ModelTrainingRun)
            .filter(ModelTrainingRun.is_active.is_(True), ModelTrainingRun.status == "completed")
            .order_by(ModelTrainingRun.id.desc())
            .first()
        )
        required_lookback = active_model.lookback_steps if active_model else int(self._settings["default_lookback_steps"])

        with self._lock:
            # Hydrate buffer BEFORE committing the incoming measurement to prevent double counting
            self._hydrate_buffer_from_db(db, payload.plant_id, payload.source_key, max_items=max(96, required_lookback))
            buf = self._buffers.setdefault((payload.plant_id, payload.source_key), [])

            # Reconcile any prior prediction targeting this timestamp if actual AC power is provided
            if payload.ac_power_kw is not None:
                prior_preds = (
                    db.query(PredictionHistory)
                    .filter(
                        PredictionHistory.mode.in_(["LIVE", "SIMULATED"]),
                        PredictionHistory.plant_id == payload.plant_id,
                        PredictionHistory.source_key == payload.source_key,
                        PredictionHistory.target_timestamp == ts_clean,
                        PredictionHistory.actual_power_kw.is_(None),
                    )
                    .all()
                )
                for p in prior_preds:
                    p.actual_power_kw = round(float(payload.ac_power_kw), 4)
                    p.abs_error_kw = round(abs(float(p.predicted_power_kw) - float(payload.ac_power_kw)), 4)

            meas = RealtimeMeasurement(
                data_mode=data_mode,
                source_type=payload.source_type,
                plant_id=payload.plant_id,
                source_key=payload.source_key,
                timestamp=ts_clean,
                ambient_temperature=payload.ambient_temperature,
                module_temperature=payload.module_temperature,
                irradiation=payload.irradiation,
                ac_power_kw=payload.ac_power_kw,
            )
            db.add(meas)
            db.commit()
            db.refresh(meas)

            self._upsert_connection(db, payload.source_type, "connected" if data_mode == "LIVE" else "streaming", touch_message=True)

            ac_est = float(payload.ac_power_kw) if payload.ac_power_kw is not None else max(0.0, float(payload.irradiation) * 450.0)
            dc_est = float(payload.dc_power_kw) if payload.dc_power_kw is not None else round(ac_est * 1.03, 4)

            feat_row = self._make_feature_row(
                timestamp_str=ts_clean,
                dt=dt,
                ambient_temp=payload.ambient_temperature,
                module_temp=payload.module_temperature,
                irradiation=payload.irradiation,
                ac_power_kw=ac_est,
                dc_power_kw=dc_est,
                history=buf,
            )
            buf.append(feat_row)
            if len(buf) > max(128, required_lookback * 2):
                buf[:] = buf[-max(128, required_lookback * 2):]

            forecast_result: Optional[Dict[str, Any]] = None
            interval_minutes = int(self._settings["interval_minutes"])

            if active_model and active_model.model_file_path and active_model.scaler_file_path and len(buf) >= required_lookback:
                try:
                    model, bundle = load_saved_model_and_bundle(active_model.model_file_path, active_model.scaler_file_path)
                    feature_scaler = bundle["feature_scaler"]
                    target_scaler = bundle["target_scaler"]
                    feature_order = list(bundle["feature_order"])
                    interval_minutes = int(bundle.get("interval_minutes", interval_minutes))

                    window = np.array(
                        [[float(row.get(col, 0.0)) for col in feature_order] for row in buf[-required_lookback:]],
                        dtype=np.float32,
                    )
                    scaled_window = feature_scaler.transform(window).reshape(1, required_lookback, len(feature_order))
                    pred_scaled = model.predict(scaled_window, verbose=0).reshape(-1, 1)
                    pred_kw = float(np.clip(target_scaler.inverse_transform(pred_scaled).reshape(-1)[0], 0.0, None))

                    target_dt = dt + timedelta(minutes=interval_minutes)
                    target_ts_str = target_dt.strftime("%Y-%m-%d %H:%M:%S")
                    hour_val = target_dt.hour + target_dt.minute / 60.0
                    threshold = float(self._settings["low_generation_threshold_kw"])
                    low_alert = bool(5.5 <= hour_val <= 18.5 and pred_kw < threshold)

                    pred_row = PredictionHistory(
                        training_run_id=active_model.id,
                        dataset_id=active_model.dataset_id,
                        mode=data_mode,
                        source_label=f"{payload.source_type} ({active_model.architecture})",
                        plant_id=payload.plant_id,
                        source_key=payload.source_key,
                        target_timestamp=target_ts_str,
                        horizon_step=1,
                        predicted_power_kw=round(pred_kw, 4),
                        actual_power_kw=None,
                        abs_error_kw=None,
                        low_generation_alert=low_alert,
                        metadata_json=json.dumps({
                            "algorithm_key": active_model.algorithm_key,
                            "version_tag": active_model.version_tag,
                            "source_type": payload.source_type,
                        }),
                    )
                    db.add(pred_row)
                    db.commit()
                    db.refresh(pred_row)

                    forecast_result = {
                        "prediction_id": pred_row.id,
                        "model_id": active_model.id,
                        "model_name": active_model.model_name,
                        "algorithm_key": active_model.algorithm_key,
                        "architecture": active_model.architecture,
                        "mode": data_mode,
                        "target_timestamp": target_ts_str,
                        "predicted_power_kw": round(pred_kw, 3),
                        "low_generation_alert": low_alert,
                    }
                except Exception as exc:
                    logger.exception(f"Live inference failed: {exc}")
                    forecast_result = {"error": str(exc)}

            buf_len = len(buf)

        event_payload = {
            "event": "realtime_measurement",
            "data_mode": data_mode,
            "source_type": payload.source_type,
            "plant_id": payload.plant_id,
            "source_key": payload.source_key,
            "timestamp": ts_clean,
            "ambient_temperature": payload.ambient_temperature,
            "module_temperature": payload.module_temperature,
            "irradiation": payload.irradiation,
            "ac_power_kw": payload.ac_power_kw,
            "buffer_ready": buf_len >= required_lookback,
            "buffer_count": buf_len,
            "required_lookback": required_lookback,
            "forecast": forecast_result,
        }
        ws_manager.broadcast_sync(event_payload)
        return event_payload

    def connect_mqtt(self, db, cfg: MqttConfigRequest) -> Dict[str, Any]:
        import paho.mqtt.client as mqtt

        self.disconnect_mqtt(db)

        def on_connect(client, _userdata, _flags, reason_code, _properties=None):
            if str(reason_code) == "Success" or getattr(reason_code, "value", 0) == 0:
                client.subscribe(cfg.topic)
                self._mqtt_connected = True
                sdb = SessionLocal()
                try:
                    self._upsert_connection(sdb, "MQTT", "connected", cfg.model_dump(exclude={"password"}))
                finally:
                    sdb.close()

        def on_message(_client, _userdata, msg):
            try:
                raw = json.loads(msg.payload.decode("utf-8"))
                payload = RealtimeIngestPayload(
                    timestamp=str(raw.get("timestamp") or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")),
                    plant_id=str(raw.get("plant_id") or cfg.plant_id),
                    source_key=str(raw.get("source_key") or cfg.source_key),
                    ambient_temperature=float(raw["ambient_temperature"]),
                    module_temperature=float(raw.get("module_temperature", raw["ambient_temperature"] + 10.0)),
                    irradiation=float(raw["irradiation"]),
                    ac_power_kw=float(raw["ac_power_kw"]) if raw.get("ac_power_kw") is not None else None,
                    source_type="MQTT",
                    data_mode="LIVE",
                )
                sdb = SessionLocal()
                try:
                    self.ingest_measurement(sdb, payload)
                finally:
                    sdb.close()
            except Exception as exc:
                logger.warning(f"Invalid MQTT solar message dropped: {exc}")

        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        if cfg.username:
            client.username_pw_set(cfg.username, cfg.password)
        if cfg.use_tls:
            client.tls_set()
        client.on_connect = on_connect
        client.on_message = on_message

        try:
            client.connect(cfg.broker_host, cfg.broker_port, keepalive=30)
            client.loop_start()
            self._mqtt_client = client
            self._mqtt_connected = True
            self._mqtt_config = cfg.model_dump(exclude={"password"})
            self._upsert_connection(db, "MQTT", "connected", self._mqtt_config)
            return {"status": "connected", "broker": f"{cfg.broker_host}:{cfg.broker_port}", "topic": cfg.topic}
        except Exception as exc:
            self._mqtt_connected = False
            self._upsert_connection(db, "MQTT", "error", cfg.model_dump(exclude={"password"}), last_error=str(exc))
            raise ValueError(f"MQTT connection failed: {exc}") from exc

    def disconnect_mqtt(self, db) -> Dict[str, Any]:
        if self._mqtt_client is not None:
            try:
                self._mqtt_client.loop_stop()
                self._mqtt_client.disconnect()
            except Exception:
                pass
            self._mqtt_client = None
        self._mqtt_connected = False
        self._upsert_connection(db, "MQTT", "disconnected", self._mqtt_config)
        return {"status": "disconnected"}

    def fetch_weather_api_now(self, db, cfg: WeatherApiConfigRequest) -> Dict[str, Any]:
        params = {
            "latitude": cfg.latitude,
            "longitude": cfg.longitude,
            "current": "temperature_2m,shortwave_radiation",
            "timezone": "auto",
        }
        with httpx.Client(timeout=15.0) as client:
            resp = client.get(WEATHER_API_BASE_URL, params=params)
            resp.raise_for_status()
            data = resp.json()

        current = data.get("current", {})
        ambient_temp = float(current.get("temperature_2m", 25.0))
        sw_rad_wm2 = float(current.get("shortwave_radiation", 0.0))
        irradiation_kwm2 = round(max(0.0, sw_rad_wm2 / 1000.0), 4)
        module_temp = round(ambient_temp + cfg.panel_temp_offset_c * min(1.0, irradiation_kwm2 / 0.8), 2)
        est_ac_kw = round(max(0.0, irradiation_kwm2 * cfg.rated_capacity_kw * 0.82), 3)
        ts = str(current.get("time") or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"))

        self._settings["weather_latitude"] = cfg.latitude
        self._settings["weather_longitude"] = cfg.longitude
        self._upsert_connection(db, "WEATHER_API", "connected", cfg.model_dump(), touch_message=True)

        payload = RealtimeIngestPayload(
            timestamp=ts,
            plant_id=cfg.plant_id,
            source_key=cfg.source_key,
            ambient_temperature=ambient_temp,
            module_temperature=module_temp,
            irradiation=irradiation_kwm2,
            ac_power_kw=est_ac_kw,
            source_type="WEATHER_API",
            data_mode="LIVE",
        )
        return self.ingest_measurement(db, payload)

    def start_simulation(self, db, req: SimulationRequest) -> Dict[str, Any]:
        self.stop_simulation(db)

        rows_to_replay: List[Dict[str, Any]] = []
        if req.dataset_id:
            ds = db.query(Dataset).filter(Dataset.id == req.dataset_id).first()
            if ds and ds.processed_file_path and Path(ds.processed_file_path).exists():
                df = pd.read_csv(ds.processed_file_path)
                if "PLANT_NAME" in df.columns and req.plant_id:
                    sub = df[df["PLANT_NAME"] == req.plant_id]
                    if not sub.empty:
                        df = sub
                rows_to_replay = df.tail(300).to_dict(orient="records")

        if not rows_to_replay:
            base = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0) - timedelta(hours=12)
            for i in range(96):
                dt = base + timedelta(minutes=15 * i)
                h = dt.hour + dt.minute / 60.0
                irrad = max(0.0, math.sin(math.pi * (h - 6.0) / 12.0)) * 0.85 if 6.0 <= h <= 18.0 else 0.0
                amb = 23.0 + 7.0 * irrad
                mod = amb + 14.0 * irrad
                ac = max(0.0, irrad * 420.0)
                rows_to_replay.append({
                    "DATE_TIME": dt.strftime("%Y-%m-%d %H:%M:%S"),
                    "AMBIENT_TEMPERATURE": round(amb, 2),
                    "MODULE_TEMPERATURE": round(mod, 2),
                    "IRRADIATION": round(irrad, 4),
                    "AC_POWER_KW": round(ac, 3),
                })

        active_model = (
            db.query(ModelTrainingRun)
            .filter(ModelTrainingRun.is_active.is_(True), ModelTrainingRun.status == "completed")
            .order_by(ModelTrainingRun.id.desc())
            .first()
        )
        lookback = active_model.lookback_steps if active_model else int(self._settings["default_lookback_steps"])

        cursor = 0
        if req.seed_lookback and len(rows_to_replay) > lookback:
            seed_count = lookback - 1
            for row in rows_to_replay[:seed_count]:
                self.ingest_measurement(
                    db,
                    RealtimeIngestPayload(
                        timestamp=str(row["DATE_TIME"]),
                        plant_id=req.plant_id,
                        source_key=req.source_key,
                        ambient_temperature=float(row.get("AMBIENT_TEMPERATURE", 25.0)),
                        module_temperature=float(row.get("MODULE_TEMPERATURE", 32.0)),
                        irradiation=float(row.get("IRRADIATION", 0.0)),
                        ac_power_kw=float(row.get("AC_POWER_KW", 0.0)),
                        source_type="SIMULATION",
                        data_mode="SIMULATED",
                    ),
                )
            cursor = seed_count

        stop_event = threading.Event()
        self._sim_stop_event = stop_event
        self._simulation_running = True
        self._upsert_connection(db, "SIMULATION", "streaming", req.model_dump(), touch_message=True)

        def _worker():
            nonlocal cursor
            while not stop_event.is_set():
                sdb = SessionLocal()
                try:
                    for _ in range(req.steps_per_tick):
                        if stop_event.is_set():
                            break
                        row = rows_to_replay[cursor % len(rows_to_replay)]
                        cursor += 1
                        self.ingest_measurement(
                            sdb,
                            RealtimeIngestPayload(
                                timestamp=str(row["DATE_TIME"]),
                                plant_id=req.plant_id,
                                source_key=req.source_key,
                                ambient_temperature=float(row.get("AMBIENT_TEMPERATURE", 25.0)),
                                module_temperature=float(row.get("MODULE_TEMPERATURE", 32.0)),
                                irradiation=float(row.get("IRRADIATION", 0.0)),
                                ac_power_kw=float(row.get("AC_POWER_KW", 0.0)),
                                source_type="SIMULATION",
                                data_mode="SIMULATED",
                            ),
                        )
                except Exception as exc:
                    logger.warning(f"Simulation tick error: {exc}")
                finally:
                    sdb.close()
                stop_event.wait(req.interval_seconds)

        thread = threading.Thread(target=_worker, daemon=True, name="solar-sim-worker")
        self._sim_thread = thread
        thread.start()
        return {"status": "streaming", "mode": "SIMULATED", "seeded_steps": cursor}

    def stop_simulation(self, db) -> Dict[str, Any]:
        if self._sim_stop_event is not None:
            self._sim_stop_event.set()
        self._simulation_running = False
        self._upsert_connection(db, "SIMULATION", "disconnected")
        return {"status": "disconnected", "simulation_running": False}

    def compute_live_metrics(self, db, mode: Optional[str] = None) -> Dict[str, Any]:
        q = db.query(PredictionHistory).filter(PredictionHistory.actual_power_kw.isnot(None))
        if mode:
            q = q.filter(PredictionHistory.mode == mode)
        else:
            q = q.filter(PredictionHistory.mode.in_(["LIVE", "SIMULATED"]))
        rows = q.all()
        if not rows:
            return {"count": 0, "mae": None, "rmse": None, "r2": None}

        y_true = np.array([float(r.actual_power_kw) for r in rows], dtype=np.float64)
        y_pred = np.array([float(r.predicted_power_kw) for r in rows], dtype=np.float64)
        diff = y_true - y_pred
        mae = float(np.mean(np.abs(diff)))
        rmse = float(np.sqrt(np.mean(np.square(diff))))
        ss_res = float(np.sum(np.square(diff)))
        ss_tot = float(np.sum(np.square(y_true - float(np.mean(y_true)))))
        r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-9 else None
        return {
            "count": len(rows),
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
            "r2": round(r2, 4) if r2 is not None else None,
        }

    def get_realtime_status(self, db) -> Dict[str, Any]:
        active_model = (
            db.query(ModelTrainingRun)
            .filter(ModelTrainingRun.is_active.is_(True), ModelTrainingRun.status == "completed")
            .order_by(ModelTrainingRun.id.desc())
            .first()
        )
        conns = db.query(RealtimeConnection).all()
        recent_meas = db.query(RealtimeMeasurement).order_by(RealtimeMeasurement.id.desc()).limit(25).all()
        recent_preds = (
            db.query(PredictionHistory)
            .filter(PredictionHistory.mode.in_(["LIVE", "SIMULATED"]))
            .order_by(PredictionHistory.id.desc())
            .limit(30)
            .all()
        )

        with self._lock:
            buf_summary = [
                {
                    "plant_id": k[0],
                    "source_key": k[1],
                    "buffered_steps": len(v),
                    "required_steps": active_model.lookback_steps if active_model else self._settings["default_lookback_steps"],
                    "ready": len(v) >= (active_model.lookback_steps if active_model else self._settings["default_lookback_steps"]),
                }
                for k, v in self._buffers.items()
            ]

        return {
            "active_model": {
                "id": active_model.id,
                "model_name": active_model.model_name,
                "version_tag": active_model.version_tag,
                "algorithm_key": active_model.algorithm_key,
                "architecture": ALGORITHM_DISPLAY_MAP.get(active_model.algorithm_key, active_model.architecture),
                "lookback_steps": active_model.lookback_steps,
                "test_mae": active_model.evaluation.test_mae if active_model.evaluation else None,
                "test_rmse": active_model.evaluation.test_rmse if active_model.evaluation else None,
                "test_r2": active_model.evaluation.test_r2 if active_model.evaluation else None,
            }
            if active_model
            else None,
            "mqtt_connected": self._mqtt_connected,
            "simulation_running": self._simulation_running,
            "connections": [
                {
                    "source_type": c.source_type,
                    "status": c.status,
                    "last_message_at": c.last_message_at.isoformat() if c.last_message_at else None,
                    "last_error": c.last_error,
                }
                for c in conns
            ],
            "buffers": buf_summary,
            "recent_measurements": [
                {
                    "id": m.id,
                    "data_mode": m.data_mode,
                    "source_type": m.source_type,
                    "plant_id": m.plant_id,
                    "source_key": m.source_key,
                    "timestamp": m.timestamp,
                    "ambient_temperature": m.ambient_temperature,
                    "module_temperature": m.module_temperature,
                    "irradiation": m.irradiation,
                    "ac_power_kw": m.ac_power_kw,
                }
                for m in recent_meas
            ],
            "recent_predictions": [
                {
                    "id": p.id,
                    "mode": p.mode,
                    "source_label": p.source_label,
                    "plant_id": p.plant_id,
                    "source_key": p.source_key,
                    "target_timestamp": p.target_timestamp,
                    "predicted_power_kw": p.predicted_power_kw,
                    "actual_power_kw": p.actual_power_kw,
                    "abs_error_kw": p.abs_error_kw,
                    "low_generation_alert": p.low_generation_alert,
                }
                for p in recent_preds
            ],
            "live_metrics": self.compute_live_metrics(db),
            "settings": self.get_settings(),
        }


realtime_engine = RealtimeMonitoringEngine()
