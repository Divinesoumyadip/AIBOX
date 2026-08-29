"""
Backend API test suite.

Tests all API endpoints, file validation, database persistence,
and error handling. Uses pytest + FastAPI TestClient.
No external services required — uses a real (in-memory) test database.
"""

import io
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "ml" / "training"))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "ml" / "inference"))

os.environ["DATABASE_URL"] = "sqlite:///./test_image_quality.db"
os.environ["ARTIFACTS_DIR"] = "/tmp/test_artifacts"
os.environ["HEATMAPS_DIR"] = "/tmp/test_heatmaps"


def make_mock_inference_service():
    """Create a mock inference service that returns realistic results."""
    service = MagicMock()
    service.heatmaps_dir = Path("/tmp/test_heatmaps")
    service.heatmaps_dir.mkdir(parents=True, exist_ok=True)
    service.engine.rf_model = MagicMock()
    service.engine.cnn_model = MagicMock()

    def mock_analyze(image_bytes, heatmap_output_path=None):
        # Validate bytes are decodable
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Image cannot be decoded.")
        return {
            "quality_score": 82,
            "quality_label": "ACCEPTABLE",
            "issues": [{"type": "noise", "severity": "low", "confidence": 0.71}],
            "statistics": {
                "laplacian_variance": 412.3,
                "mean_brightness": 127.5,
                "noise_residual_std": 8.2,
                "dynamic_range": 200.0,
                "mean_saturation": 100.0,
                "fft_high_freq_ratio": 0.42,
                "extreme_pixel_ratio": 0.01,
                "image_width": 224,
                "image_height": 224,
            },
            "model_predictions": {
                "rf": {"label": "ACCEPTABLE", "confidence": 0.87, "probabilities": {"ACCEPTABLE": 0.87, "DEGRADED": 0.09, "DEFECTIVE": 0.04}},
                "cnn": {"label": "ACCEPTABLE", "confidence": 0.91, "probabilities": {"ACCEPTABLE": 0.91, "DEGRADED": 0.06, "DEFECTIVE": 0.03}},
                "hybrid": {"label": "ACCEPTABLE", "confidence": 0.89, "probabilities": {"ACCEPTABLE": 0.89, "DEGRADED": 0.07, "DEFECTIVE": 0.04}, "fusion_weights": {"rf": 0.45, "cnn": 0.55}},
            },
            "heatmap_filename": None,
        }

    service.analyze.side_effect = mock_analyze
    return service


def make_test_image_bytes(width: int = 100, height: int = 100) -> bytes:
    """Generate a valid PNG image as bytes for testing."""
    img = np.random.randint(50, 200, (height, width, 3), dtype=np.uint8)
    _, buffer = cv2.imencode(".png", img)
    return buffer.tobytes()


def make_corrupt_bytes() -> bytes:
    """Generate bytes that are not a valid image."""
    return b"this is not an image file at all %%%"


@pytest.fixture(scope="module")
def client():
    """Create test client with mocked inference service."""
    from main import create_app
    from db.database import init_db, Base, engine

    app = create_app()

    # Override lifespan — inject mock service directly
    with TestClient(app, raise_server_exceptions=False) as c:
        mock_service = make_mock_inference_service()
        app.state.inference_service = mock_service
        app.state.max_upload_size_bytes = 20 * 1024 * 1024

        # Initialize real test DB
        init_db()
        yield c

    # Cleanup test DB
    test_db = Path("./test_image_quality.db")
    if test_db.exists():
        test_db.unlink()


# ── Health endpoint ────────────────────────────────────────────────────────────

class TestHealth:
    def test_health_returns_200(self, client):
        response = client.get("/api/health")
        assert response.status_code == 200

    def test_health_response_schema(self, client):
        data = client.get("/api/health").json()
        assert "status" in data
        assert "version" in data
        assert data["status"] == "ok"


# ── Analyze endpoint ───────────────────────────────────────────────────────────

class TestAnalyze:
    def test_analyze_valid_image_returns_200(self, client):
        image_bytes = make_test_image_bytes()
        response = client.post(
            "/api/analyze",
            files={"file": ("test.png", image_bytes, "image/png")},
        )
        assert response.status_code == 200

    def test_analyze_response_has_required_fields(self, client):
        image_bytes = make_test_image_bytes()
        data = client.post(
            "/api/analyze",
            files={"file": ("test.png", image_bytes, "image/png")},
        ).json()
        assert "analysis_id" in data
        assert "quality_score" in data
        assert "quality_label" in data
        assert "issues" in data
        assert "statistics" in data
        assert "model_predictions" in data
        assert "created_at" in data

    def test_analyze_quality_score_range(self, client):
        image_bytes = make_test_image_bytes()
        data = client.post(
            "/api/analyze",
            files={"file": ("test.png", image_bytes, "image/png")},
        ).json()
        assert 0 <= data["quality_score"] <= 100

    def test_analyze_quality_label_valid(self, client):
        image_bytes = make_test_image_bytes()
        data = client.post(
            "/api/analyze",
            files={"file": ("test.png", image_bytes, "image/png")},
        ).json()
        assert data["quality_label"] in ("ACCEPTABLE", "DEGRADED", "DEFECTIVE")

    def test_analyze_corrupt_image_returns_422(self, client):
        response = client.post(
            "/api/analyze",
            files={"file": ("corrupt.jpg", make_corrupt_bytes(), "image/jpeg")},
        )
        assert response.status_code == 422

    def test_analyze_wrong_extension_returns_422(self, client):
        response = client.post(
            "/api/analyze",
            files={"file": ("document.pdf", b"%PDF-1.4", "application/pdf")},
        )
        assert response.status_code == 422

    def test_analyze_model_predictions_has_three_models(self, client):
        image_bytes = make_test_image_bytes()
        data = client.post(
            "/api/analyze",
            files={"file": ("test.png", image_bytes, "image/png")},
        ).json()
        preds = data["model_predictions"]
        assert "rf" in preds
        assert "cnn" in preds
        assert "hybrid" in preds

    def test_analyze_issues_have_required_fields(self, client):
        image_bytes = make_test_image_bytes()
        data = client.post(
            "/api/analyze",
            files={"file": ("test.png", image_bytes, "image/png")},
        ).json()
        for issue in data["issues"]:
            assert "type" in issue
            assert "severity" in issue
            assert "confidence" in issue
            assert issue["severity"] in ("low", "medium", "high")
            assert 0.0 <= issue["confidence"] <= 1.0

    def test_analyze_persists_to_database(self, client):
        image_bytes = make_test_image_bytes()
        analyze_resp = client.post(
            "/api/analyze",
            files={"file": ("persist_test.png", image_bytes, "image/png")},
        ).json()
        analysis_id = analyze_resp["analysis_id"]

        # Retrieve from DB via history endpoint
        history_resp = client.get("/api/history").json()
        ids = [item["analysis_id"] for item in history_resp["items"]]
        assert analysis_id in ids


# ── Batch analyze endpoint ─────────────────────────────────────────────────────

class TestBatchAnalyze:
    def test_batch_valid_images(self, client):
        files = [
            ("files", ("a.png", make_test_image_bytes(), "image/png")),
            ("files", ("b.png", make_test_image_bytes(), "image/png")),
        ]
        response = client.post("/api/analyze/batch", files=files)
        assert response.status_code == 200
        data = response.json()
        assert "batch_results" in data
        assert data["total"] == 2
        assert data["successful"] == 2

    def test_batch_mixed_valid_invalid(self, client):
        files = [
            ("files", ("good.png", make_test_image_bytes(), "image/png")),
            ("files", ("bad.txt", b"not an image", "text/plain")),
        ]
        response = client.post("/api/analyze/batch", files=files)
        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 2
        successes = [r for r in data["batch_results"] if r.get("success")]
        failures = [r for r in data["batch_results"] if not r.get("success")]
        assert len(successes) == 1
        assert len(failures) == 1

    def test_batch_too_many_files_returns_422(self, client):
        files = [("files", (f"{i}.png", make_test_image_bytes(), "image/png")) for i in range(21)]
        response = client.post("/api/analyze/batch", files=files)
        assert response.status_code == 422


# ── History endpoints ──────────────────────────────────────────────────────────

class TestHistory:
    def test_history_returns_200(self, client):
        response = client.get("/api/history")
        assert response.status_code == 200

    def test_history_response_schema(self, client):
        data = client.get("/api/history").json()
        assert "items" in data
        assert "total" in data
        assert "page" in data
        assert "page_size" in data
        assert "total_pages" in data

    def test_history_pagination(self, client):
        # Submit a few analyses
        for _ in range(3):
            client.post(
                "/api/analyze",
                files={"file": ("p.png", make_test_image_bytes(), "image/png")},
            )
        data = client.get("/api/history?page=1&page_size=2").json()
        assert len(data["items"]) <= 2

    def test_history_detail_by_id(self, client):
        image_bytes = make_test_image_bytes()
        created = client.post(
            "/api/analyze",
            files={"file": ("detail_test.png", image_bytes, "image/png")},
        ).json()
        analysis_id = created["analysis_id"]

        detail = client.get(f"/api/history/{analysis_id}").json()
        assert detail["analysis_id"] == analysis_id
        assert detail["quality_score"] == created["quality_score"]

    def test_history_detail_not_found_returns_404(self, client):
        response = client.get("/api/history/nonexistent-uuid-0000")
        assert response.status_code == 404


# ── Heatmap endpoint ───────────────────────────────────────────────────────────

class TestHeatmap:
    def test_heatmap_not_found_returns_404(self, client):
        response = client.get("/api/heatmaps/nonexistent.jpg")
        assert response.status_code == 404

    def test_heatmap_path_traversal_blocked(self, client):
        response = client.get("/api/heatmaps/../backend/main.py")
        assert response.status_code in (400, 404)
