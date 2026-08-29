"""
API routes module.

Defines all REST API endpoints:
  POST   /api/analyze          - Upload and analyze single image
  POST   /api/analyze/batch    - Upload and analyze multiple images
  GET    /api/history          - Retrieve paginated analysis history
  GET    /api/history/{id}     - Retrieve specific analysis by ID
  GET    /api/heatmaps/{fname} - Serve Grad-CAM heatmap image
  GET    /api/health           - Service health check
"""

import logging
import time
import uuid
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from sqlalchemy.orm import Session

from db.database import AnalysisRecord, get_db
from models.schemas import AnalysisResponse, HistoryListResponse, HealthResponse
from services.inference_service import InferenceService
from utils.file_validation import validate_upload_file

logger = logging.getLogger(__name__)
router = APIRouter()

ALLOWED_CONTENT_TYPES = {
    "image/jpeg", "image/jpg", "image/png",
    "image/bmp", "image/tiff", "image/webp",
}


def get_inference_service(request: Request) -> InferenceService:
    """Dependency: retrieve the inference service from app state."""
    return request.app.state.inference_service


def get_max_upload_size(request: Request) -> int:
    """Dependency: retrieve max upload size from app state."""
    return request.app.state.max_upload_size_bytes


@router.post("/analyze", response_model=AnalysisResponse, status_code=200)
async def analyze_image(
    request: Request,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    inference_service: InferenceService = Depends(get_inference_service),
    max_size: int = Depends(get_max_upload_size),
) -> AnalysisResponse:
    """
    Upload and analyze a single image for quality defects.

    Returns quality score, label, detected issues, statistics, and heatmap URL.
    Returns 422 if the file is not a valid/decodable image.
    """
    # Validate file
    error = await validate_upload_file(file, max_size_bytes=max_size, allowed_types=ALLOWED_CONTENT_TYPES)
    if error:
        raise HTTPException(status_code=422, detail=error)

    file_bytes = await file.read()
    analysis_id = str(uuid.uuid4())
    start_time = time.time()

    try:
        heatmap_path = inference_service.heatmaps_dir / f"{analysis_id}.jpg"
        result = inference_service.analyze(file_bytes, heatmap_output_path=heatmap_path)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        logger.error(f"Analysis failed for {file.filename}: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal analysis error. Please try again.")

    processing_time_ms = (time.time() - start_time) * 1000
    heatmap_filename = result.get("heatmap_filename")
    heatmap_url = f"/api/heatmaps/{heatmap_filename}" if heatmap_filename else None

    # Persist to database
    record = AnalysisRecord(
        analysis_id=analysis_id,
        filename=file.filename or "unknown",
        file_size_bytes=len(file_bytes),
        quality_score=result["quality_score"],
        quality_label=result["quality_label"],
        issues=result["issues"],
        statistics=result["statistics"],
        model_predictions=result["model_predictions"],
        heatmap_filename=heatmap_filename,
        processing_time_ms=processing_time_ms,
    )
    db.add(record)
    db.commit()
    db.refresh(record)

    logger.info(
        f"Analysis complete | id={analysis_id} | label={result['quality_label']} "
        f"| score={result['quality_score']} | {processing_time_ms:.0f}ms"
    )

    return AnalysisResponse(
        analysis_id=analysis_id,
        filename=file.filename or "unknown",
        quality_score=result["quality_score"],
        quality_label=result["quality_label"],
        issues=result["issues"],
        statistics=result["statistics"],
        model_predictions=result["model_predictions"],
        heatmap_url=heatmap_url,
        processing_time_ms=processing_time_ms,
        created_at=record.created_at.isoformat(),
    )


@router.post("/analyze/batch", status_code=200)
async def analyze_batch(
    request: Request,
    files: List[UploadFile] = File(...),
    db: Session = Depends(get_db),
    inference_service: InferenceService = Depends(get_inference_service),
    max_size: int = Depends(get_max_upload_size),
):
    """
    Upload and analyze multiple images in a single request.

    Returns a list of analysis results, one per image.
    Individual image failures are captured per-result rather than failing the whole batch.
    """
    if len(files) > 20:
        raise HTTPException(status_code=422, detail="Maximum 20 images per batch request.")

    results = []
    for file in files:
        error = await validate_upload_file(file, max_size_bytes=max_size, allowed_types=ALLOWED_CONTENT_TYPES)
        if error:
            results.append({"filename": file.filename, "error": error, "success": False})
            continue

        file_bytes = await file.read()
        analysis_id = str(uuid.uuid4())
        start_time = time.time()

        try:
            heatmap_path = inference_service.heatmaps_dir / f"{analysis_id}.jpg"
            result = inference_service.analyze(file_bytes, heatmap_output_path=heatmap_path)
            processing_time_ms = (time.time() - start_time) * 1000
            heatmap_filename = result.get("heatmap_filename")
            heatmap_url = f"/api/heatmaps/{heatmap_filename}" if heatmap_filename else None

            record = AnalysisRecord(
                analysis_id=analysis_id,
                filename=file.filename or "unknown",
                file_size_bytes=len(file_bytes),
                quality_score=result["quality_score"],
                quality_label=result["quality_label"],
                issues=result["issues"],
                statistics=result["statistics"],
                model_predictions=result["model_predictions"],
                heatmap_filename=heatmap_filename,
                processing_time_ms=processing_time_ms,
            )
            db.add(record)

            results.append({
                "analysis_id": analysis_id,
                "filename": file.filename,
                "quality_score": result["quality_score"],
                "quality_label": result["quality_label"],
                "issues": result["issues"],
                "heatmap_url": heatmap_url,
                "processing_time_ms": processing_time_ms,
                "success": True,
            })
        except ValueError as exc:
            results.append({"filename": file.filename, "error": str(exc), "success": False})
        except Exception as exc:
            logger.error(f"Batch analysis failed for {file.filename}: {exc}")
            results.append({"filename": file.filename, "error": "Analysis failed", "success": False})

    db.commit()
    return {"batch_results": results, "total": len(results), "successful": sum(1 for r in results if r.get("success"))}


@router.get("/history", response_model=HistoryListResponse)
def get_history(
    db: Session = Depends(get_db),
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
) -> HistoryListResponse:
    """
    Retrieve paginated analysis history, newest first.
    """
    total = db.query(AnalysisRecord).count()
    offset = (page - 1) * page_size
    records = (
        db.query(AnalysisRecord)
        .order_by(AnalysisRecord.created_at.desc())
        .offset(offset)
        .limit(page_size)
        .all()
    )

    items = [_record_to_response(r) for r in records]
    return HistoryListResponse(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
        total_pages=(total + page_size - 1) // page_size,
    )


@router.get("/history/{analysis_id}", response_model=AnalysisResponse)
def get_analysis(
    analysis_id: str,
    db: Session = Depends(get_db),
) -> AnalysisResponse:
    """Retrieve a specific analysis result by ID."""
    record = db.query(AnalysisRecord).filter(AnalysisRecord.analysis_id == analysis_id).first()
    if not record:
        raise HTTPException(status_code=404, detail=f"Analysis {analysis_id} not found.")
    return _record_to_response(record)


@router.get("/heatmaps/{filename}")
def get_heatmap(
    filename: str,
    request: Request,
) -> FileResponse:
    """Serve a Grad-CAM heatmap image by filename."""
    inference_service: InferenceService = request.app.state.inference_service
    heatmap_path = inference_service.heatmaps_dir / filename

    if not heatmap_path.exists() or not heatmap_path.is_file():
        raise HTTPException(status_code=404, detail="Heatmap not found.")

    # Security: prevent path traversal
    try:
        heatmap_path.resolve().relative_to(inference_service.heatmaps_dir.resolve())
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid heatmap path.")

    return FileResponse(str(heatmap_path), media_type="image/jpeg")


@router.get("/health", response_model=HealthResponse)
def health_check(request: Request) -> HealthResponse:
    """
    Service health and model status check.
    Returns 200 when both models are loaded, 503 when either is missing.
    """
    inference_service: InferenceService = request.app.state.inference_service
    rf_loaded  = inference_service.engine.rf_model is not None
    cnn_loaded = inference_service.engine.cnn_model is not None
    all_ok = rf_loaded and cnn_loaded

    response = HealthResponse(
        status="ok" if all_ok else "degraded",
        rf_model_loaded=rf_loaded,
        cnn_model_loaded=cnn_loaded,
        version="1.0.0",
    )

    if not all_ok:
        from fastapi.responses import JSONResponse
        return JSONResponse(status_code=503, content=response.model_dump())

    return response


def _record_to_response(record: AnalysisRecord) -> AnalysisResponse:
    """Convert database record to API response schema."""
    heatmap_url = f"/api/heatmaps/{record.heatmap_filename}" if record.heatmap_filename else None
    return AnalysisResponse(
        analysis_id=record.analysis_id,
        filename=record.filename,
        quality_score=record.quality_score,
        quality_label=record.quality_label,
        issues=record.issues or [],
        statistics=record.statistics or {},
        model_predictions=record.model_predictions or {},
        heatmap_url=heatmap_url,
        processing_time_ms=record.processing_time_ms,
        created_at=record.created_at.isoformat(),
    )
