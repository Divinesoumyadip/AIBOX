"""
Database module.

Manages SQLite database connection, models, and initialization.
Uses SQLAlchemy for ORM with async-compatible session management.
"""

import json
import os
from datetime import datetime
from pathlib import Path

from sqlalchemy import (
    Column, DateTime, Float, Integer, JSON, String, Text, create_engine
)
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./image_quality.db")

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False} if "sqlite" in DATABASE_URL else {},
    echo=False,
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class AnalysisRecord(Base):
    """Persisted image analysis result."""

    __tablename__ = "analysis_records"

    id = Column(Integer, primary_key=True, index=True)
    analysis_id = Column(String(36), unique=True, index=True, nullable=False)
    filename = Column(String(255), nullable=False)
    file_size_bytes = Column(Integer, nullable=True)
    quality_score = Column(Integer, nullable=False)
    quality_label = Column(String(20), nullable=False)
    issues = Column(JSON, nullable=False, default=list)
    statistics = Column(JSON, nullable=False, default=dict)
    model_predictions = Column(JSON, nullable=False, default=dict)
    heatmap_filename = Column(String(255), nullable=True)
    processing_time_ms = Column(Float, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)


def init_db() -> None:
    """Create all database tables if they don't exist."""
    Base.metadata.create_all(bind=engine)


def get_db():
    """Dependency: yields a database session and ensures cleanup."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
