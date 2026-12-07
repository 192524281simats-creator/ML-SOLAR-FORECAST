import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.database.db import init_db
from app.ml.realtime_engine import ws_manager


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    ws_manager.set_event_loop(asyncio.get_running_loop())
    yield


app = FastAPI(
    title="SOLAR FORECAST AI",
    description="Real-Time & Multi-Algorithm Solar Power Generation Forecasting Backend",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)
