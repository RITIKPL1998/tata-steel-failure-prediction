
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from src.api.dependencies import get_predictor
from src.api.predict import router as predict_router
from src.api.gemini_insights import router as insights_router
from src.api.schemas import HealthResponse

_start_time = time.time()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models once at startup; release resources on shutdown."""
    logger.info("Loading ML models...")
    get_predictor()           # warms the singleton cache
    logger.info("Models ready. API is live.")
    yield
    logger.info("API shutting down.")


app = FastAPI(
    title="Tata Steel Failure Prediction API",
    description=(
        "Two-stage predictive maintenance API.\n\n"
        "**Stage 1** — Detects whether a machine will fail (LightGBM).\n\n"
        "**Stage 2** — Identifies the failure root cause: TWF / HDF / PWF / OSF.\n\n"
        "Also exposes a built-in sensor simulator for real-time demo use."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------------------------------------------------
# Routers
# -----------------------------------------------------------------------
app.include_router(predict_router)
app.include_router(insights_router)
 

# -----------------------------------------------------------------------
# Health check
# -----------------------------------------------------------------------
@app.get("/health", response_model=HealthResponse, tags=["system"])
def health():
    try:
        predictor = get_predictor()
        loaded = predictor is not None
    except Exception:
        loaded = False

    return HealthResponse(
        status="ok" if loaded else "degraded",
        model_loaded=loaded,
        uptime_seconds=round(time.time() - _start_time, 1),
    )


@app.get("/", tags=["system"], include_in_schema=False)
def root():
    return {"message": "Tata Steel Failure Prediction API", "docs": "/docs"}
