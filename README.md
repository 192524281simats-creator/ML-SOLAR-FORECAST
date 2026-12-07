# SOLAR FORECAST AI
**Real-Time Solar Power Generation Forecasting Using a Hybrid ANN-GRU Model**

SOLAR FORECAST AI is a full-stack deep-learning forecasting and live telemetry platform combining:
1. **Historical Dataset Mode**: Kaggle Solar Power Generation Data ingestion (`anikannal/solar-power-generation-data` via server-side Kaggle API or manual CSV/ZIP/Excel upload), 12-step leak-free preprocessing, Plant 1 vs Plant 2 analytics, Hybrid ANN-GRU training, evaluation, and historical forecasting.
2. **Real-Time Monitoring Mode**: Live telemetry ingestion via REST (`POST /api/realtime/ingest`), MQTT broker subscriptions (`paho-mqtt`), Open-Meteo live weather feeds, and an explicitly labelled Simulation Mode (`SIMULATED`) broadcast over WebSockets (`/api/ws/live`).

---

## Hybrid ANN-GRU Model Architecture
```
Input(lookback_steps, n_features)
  → GRU(64)
  → Dropout(0.2)
  → Dense(32, activation='relu')
  → Dense(1) -> Predicted Solar Power (kW)
```
- **Optimizer**: Adam
- **Loss**: Mean Squared Error (MSE)
- **Batch Size**: 32 | **Max Epochs**: 50 | **Callbacks**: `EarlyStopping(monitor='val_loss')`, `ModelCheckpoint(.keras)`
- **Default Lookback**: `24` steps at 15-minute intervals (= 6 hours, configurable)
- **Persistence**: Saved `.keras` weights + `joblib` bundle (`MinMaxScaler`, `feature_order`, `lookback_steps`, `target_column`)

---

## Project Structure
- `backend/app/main.py` — FastAPI application & WebSocket lifecycle
- `backend/app/api/routes.py` — REST & `/api/ws/live` WebSocket endpoints
- `backend/app/ml/kaggle_loader.py` — Kaggle API downloader & CSV/ZIP/Excel auto-identifier
- `backend/app/ml/kaggle_preprocessing.py` — 12-step leak-free preprocessing & Plant 1/2 analytics
- `backend/app/ml/ann_gru_model.py` — TensorFlow/Keras Hybrid ANN-GRU model
- `backend/app/ml/training_pipeline.py` — Chronological 70/15/15 training & evaluation
- `backend/app/ml/historical_forecasting.py` — Recursive multi-step historical forecasting
- `backend/app/ml/realtime_engine.py` — Rolling lookback validation, REST/MQTT/Open-Meteo/Simulation engine
- `backend/app/reports/report_generator.py` — CSV & ReportLab PDF export
- `src/` — React 19 + TypeScript + Tailwind CSS + Recharts frontend (15 pages)
- `server.ts` — Express HTTP + WebSocket proxy & automatic FastAPI launcher
- `tests/test_solar_forecast_ai.py` — Automated end-to-end pytest suite

---

## Local Setup (Windows / macOS / Linux & VS Code)

### 1. Python Backend
```bash
cd backend
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

### 2. Frontend & Gateway
In a second terminal at the project root:
```bash
npm install
npm run dev
```
Open `http://localhost:3000`.

### 3. Optional Kaggle API Credentials (Server-Side Only)
Copy `.env.example` to `.env` and set:
```env
KAGGLE_USERNAME=your_kaggle_username
KAGGLE_KEY=your_kaggle_api_key
```
If Kaggle credentials are not set, upload `Plant_1_Generation_Data.csv`, `Plant_1_Weather_Sensor_Data.csv`, `Plant_2_Generation_Data.csv`, and `Plant_2_Weather_Sensor_Data.csv` (or a `.zip` containing them) directly on the **Dataset Management** page.

---

## Real-Time REST Ingestion Example
Once a Hybrid ANN-GRU model is trained, send 15-minute sensor readings to `POST /api/realtime/ingest`:
```bash
curl -X POST http://localhost:3000/api/realtime/ingest \
  -H "Content-Type: application/json" \
  -d '{
    "timestamp": "2026-12-06 11:00:00",
    "plant_id": "Plant_1",
    "source_key": "Inverter_1",
    "ambient_temperature": 31.2,
    "module_temperature": 44.5,
    "irradiation": 0.82,
    "ac_power_kw": 495.0
  }'
```

---

## Running Automated Tests
```bash
backend/venv/bin/python -m pytest tests/test_solar_forecast_ai.py -v
```
