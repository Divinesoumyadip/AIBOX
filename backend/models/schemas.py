"""
Pydantic schemas for API request and response validation.
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class IssueDetail(BaseModel):
    """A detected image quality issue."""
    type: str = Field(..., description="Issue type: blur, noise, underexposure, etc.")
    severity: str = Field(..., description="Severity level: low, medium, high")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Detection confidence")


class AnalysisResponse(BaseModel):
    """Complete image quality analysis result."""
    analysis_id: str
    filename: str
    quality_score: int = Field(..., ge=0, le=100)
    quality_label: str = Field(..., description="ACCEPTABLE, DEGRADED, or DEFECTIVE")
    issues: List[IssueDetail]
    statistics: Dict[str, Any]
    model_predictions: Dict[str, Any]
    heatmap_url: Optional[str] = None
    processing_time_ms: Optional[float] = None
    created_at: str


class HistoryListResponse(BaseModel):
    """Paginated list of analysis results."""
    items: List[AnalysisResponse]
    total: int
    page: int
    page_size: int
    total_pages: int


class HealthResponse(BaseModel):
    """Service health status."""
    status: str
    rf_model_loaded: bool
    cnn_model_loaded: bool
    version: str
