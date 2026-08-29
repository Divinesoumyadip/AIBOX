"""
FastAPI application entry point.

Initializes the app, database, inference engine, and registers all routes.
"""

import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from api.routes import router
from db.database import init_db
from services.inference_service import InferenceService

# Configure structured logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# Configuration from environment variables
ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", "/app/artifacts"))
HEATMAPS_DIR = Path(os.getenv("HEATMAPS_DIR", "/app/heatmaps"))
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./image_quality.db")
ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "http://localhost:5173,http://localhost:3000").split(",")
MAX_UPLOAD_SIZE_MB = int(os.getenv("MAX_UPLOAD_SIZE_MB", "20"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize services on startup, clean up on shutdown."""
    logger.info("Starting Image Quality API...")

    # Initialize database
    init_db()
    logger.info("Database initialized")

    # Initialize inference engine
    HEATMAPS_DIR.mkdir(parents=True, exist_ok=True)
    inference_service = InferenceService(
        artifacts_dir=ARTIFACTS_DIR,
        heatmaps_dir=HEATMAPS_DIR,
    )
    app.state.inference_service = inference_service
    app.state.max_upload_size_bytes = MAX_UPLOAD_SIZE_MB * 1024 * 1024
    logger.info(f"Inference engine initialized | Artifacts: {ARTIFACTS_DIR}")

    yield

    logger.info("Shutting down Image Quality API")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="Image Quality & Defect Detection API",
        description="AI-powered image quality analysis with RF + CNN hybrid model",
        version="1.0.0",
        lifespan=lifespan,
    )

    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=ALLOWED_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Static files for heatmaps
    HEATMAPS_DIR.mkdir(parents=True, exist_ok=True)
    app.mount("/heatmaps", StaticFiles(directory=str(HEATMAPS_DIR)), name="heatmaps")

    # API routes
    app.include_router(router, prefix="/api")

    return app


app = create_app()
