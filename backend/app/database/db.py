from sqlalchemy import create_engine, text
from sqlalchemy.orm import declarative_base, sessionmaker

from app.core.config import DATABASE_URL

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def _ensure_sqlite_columns() -> None:
    expected_columns = {
        "model_training_runs": {
            "experiment_batch_id": "TEXT",
            "algorithm_key": "TEXT NOT NULL DEFAULT 'hybrid_ann_gru'",
            "parameter_count": "INTEGER",
        },
        "model_evaluations": {
            "train_mape": "REAL",
            "val_mape": "REAL",
            "test_mape": "REAL",
            "mape_excluded_zero_count": "INTEGER DEFAULT 0",
            "mape_evaluated_count": "INTEGER DEFAULT 0",
            "r2_score_pct": "REAL",
            "inference_time_ms": "REAL",
            "error_distribution_json": "TEXT DEFAULT '[]'",
        },
    }
    with engine.begin() as conn:
        for table_name, cols in expected_columns.items():
            existing = {
                row[1]
                for row in conn.execute(text(f"PRAGMA table_info({table_name})")).fetchall()
            }
            for col_name, col_def in cols.items():
                if col_name not in existing:
                    conn.execute(text(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_def}"))


def init_db() -> None:
    from app.database import models  # noqa: F401
    Base.metadata.create_all(bind=engine)
    _ensure_sqlite_columns()
