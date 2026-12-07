import logging
import os
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_DIR.parent

load_dotenv(PROJECT_ROOT / ".env")
load_dotenv(BACKEND_DIR / ".env")

DATA_DIR = BACKEND_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SAVED_MODELS_DIR = BACKEND_DIR / "saved_models"
REPORTS_DIR = BACKEND_DIR / "reports"

for directory in (DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, SAVED_MODELS_DIR, REPORTS_DIR):
    directory.mkdir(parents=True, exist_ok=True)

DB_PATH = Path(os.environ.get("SOLAR_DB_PATH", str(DATA_DIR / "solar_forecast.db")))
DB_PATH.parent.mkdir(parents=True, exist_ok=True)
DATABASE_URL = f"sqlite:///{DB_PATH}"

KAGGLE_DATASET_SLUG = os.environ.get("KAGGLE_DATASET_SLUG", "anikannal/solar-power-generation-data")
WEATHER_API_BASE_URL = os.environ.get("WEATHER_API_BASE_URL", "https://api.open-meteo.com/v1/forecast")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("solar_forecast_ai")


def is_kaggle_configured() -> bool:
    has_env = bool(os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))
    has_file = (Path.home() / ".kaggle" / "kaggle.json").exists()
    return has_env or has_file
