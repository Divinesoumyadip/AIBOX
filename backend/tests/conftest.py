"""
Pytest configuration for backend tests.

Sets up paths and provides fixtures that use REAL trained artifacts.
Tests that require actual model inference are marked accordingly.
"""
import os
import sys
from pathlib import Path

# Test DB - isolated from production
os.environ.setdefault("DATABASE_URL", "sqlite:///./test_image_quality.db")
os.environ.setdefault("HEATMAPS_DIR", "/tmp/test_heatmaps")

# Use REAL artifacts — not an empty /tmp dir
REAL_ARTIFACTS = Path(__file__).parent.parent.parent / "artifacts"
os.environ["ARTIFACTS_DIR"] = str(REAL_ARTIFACTS)

# Ensure all source paths are importable
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "ml" / "training"))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "ml" / "inference"))

import pytest

@pytest.fixture(scope="session")
def real_artifacts_dir():
    """Returns path to real trained artifacts."""
    return REAL_ARTIFACTS

@pytest.fixture(scope="session")
def inference_engine():
    """Loads real HybridInferenceEngine for model inference tests."""
    from hybrid_engine import HybridInferenceEngine
    engine = HybridInferenceEngine(artifacts_dir=REAL_ARTIFACTS)
    return engine
