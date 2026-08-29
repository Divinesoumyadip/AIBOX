"""
Inference service module.

Wraps the HybridInferenceEngine for use inside the FastAPI backend.
Handles path configuration and model loading at startup.
"""

import logging
import sys
from pathlib import Path
from typing import Dict, Optional

# Add ML directory to path so backend can import inference engine
ML_INFERENCE_DIR = Path(__file__).parent.parent.parent / "ml" / "inference"
ML_TRAINING_DIR = Path(__file__).parent.parent.parent / "ml" / "training"
sys.path.insert(0, str(ML_INFERENCE_DIR))
sys.path.insert(0, str(ML_TRAINING_DIR))

from hybrid_engine import HybridInferenceEngine

logger = logging.getLogger(__name__)


class InferenceService:
    """
    Service layer wrapping the HybridInferenceEngine.

    Provides a clean interface for the API layer with proper
    error handling and logging.
    """

    def __init__(self, artifacts_dir: Path, heatmaps_dir: Path) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.heatmaps_dir = Path(heatmaps_dir)
        self.heatmaps_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"Loading inference engine from {artifacts_dir}")
        self.engine = HybridInferenceEngine(artifacts_dir=self.artifacts_dir)
        logger.info("Inference engine ready")

    def analyze(
        self,
        image_bytes: bytes,
        heatmap_output_path: Optional[Path] = None,
    ) -> Dict:
        """
        Run hybrid analysis on image bytes.

        Args:
            image_bytes: Raw image file bytes.
            heatmap_output_path: Where to save the Grad-CAM heatmap.

        Returns:
            Analysis result dictionary.

        Raises:
            ValueError: For invalid/undecodable images.
            Exception: For unexpected inference errors.
        """
        return self.engine.analyze(image_bytes, heatmap_output_path=heatmap_output_path)
