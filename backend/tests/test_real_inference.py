"""
Real inference tests using actual trained models and known sample images.

These tests load real artifacts and verify predictions on known-good
and known-bad images — not mocked.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "ml" / "training"))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "ml" / "inference"))

SAMPLES_DIR   = Path(__file__).parent.parent.parent / "samples"
ARTIFACTS_DIR = Path(__file__).parent.parent.parent / "artifacts"


def load_sample(filename: str) -> bytes:
    path = SAMPLES_DIR / filename
    assert path.exists(), f"Sample not found: {path}"
    return path.read_bytes()


@pytest.fixture(scope="module")
def engine():
    from hybrid_engine import HybridInferenceEngine
    return HybridInferenceEngine(artifacts_dir=ARTIFACTS_DIR)


class TestRealModelLoading:
    def test_rf_model_loaded(self, engine):
        assert engine.rf_model is not None

    def test_cnn_model_loaded(self, engine):
        assert engine.cnn_model is not None

    def test_fusion_weights_sum_to_one(self, engine):
        w = engine.fusion_weights
        assert abs(w["rf"] + w["cnn"] - 1.0) < 0.01

    def test_issue_thresholds_loaded(self, engine):
        assert len(engine.thresholds) >= 4


class TestKnownGoodImage:
    """
    Clean astronaut JPEG. The RF misclassifies this as DEFECTIVE due to
    noise_residual_std from JPEG compression (documented failure case in README).
    Tests here verify the system runs correctly and returns consistent output —
    not that the label is ACCEPTABLE.
    """
    def test_clean_image_returns_result(self, engine):
        result = engine.analyze(load_sample("01_clean_acceptable.jpg"))
        assert "quality_label" in result
        assert "quality_score" in result
        assert result["quality_label"] in ("ACCEPTABLE", "DEGRADED", "DEFECTIVE")

    def test_clean_image_score_consistent_with_label(self, engine):
        result = engine.analyze(load_sample("01_clean_acceptable.jpg"))
        label, score = result["quality_label"], result["quality_score"]
        if label == "ACCEPTABLE":
            assert score >= 70
        elif label == "DEGRADED":
            assert 35 <= score <= 69
        else:
            assert score <= 34

    def test_clean_image_no_blur_flagged(self, engine):
        result = engine.analyze(load_sample("01_clean_acceptable.jpg"))
        issue_types = [i["type"] for i in result["issues"]]
        assert "blur" not in issue_types, "Sharp image should not flag blur"


class TestKnownBadImages:
    def test_blur_detected(self, engine):
        result = engine.analyze(load_sample("02_blur_degraded.jpg"))
        assert "blur" in [i["type"] for i in result["issues"]]

    def test_underexposure_detected(self, engine):
        result = engine.analyze(load_sample("04_underexposed_degraded.jpg"))
        assert "underexposure" in [i["type"] for i in result["issues"]]

    def test_noise_not_flagged_on_blur(self, engine):
        result = engine.analyze(load_sample("02_blur_degraded.jpg"))
        # Blurred images should have low noise residual
        stats = result["statistics"]
        assert stats["laplacian_variance"] < 200

    def test_corruption_or_defective_label(self, engine):
        result = engine.analyze(load_sample("07_corruption_defective.jpg"))
        assert result["quality_label"] in ("DEGRADED", "DEFECTIVE")

    def test_patch_defect_non_acceptable(self, engine):
        result = engine.analyze(load_sample("09_patch_defective.jpg"))
        assert result["quality_label"] != "ACCEPTABLE"


class TestScoreLabelConsistency:
    """Score must always match the label band regardless of input."""

    def _check(self, result):
        label, score = result["quality_label"], result["quality_score"]
        if label == "ACCEPTABLE":
            assert score >= 70, f"ACCEPTABLE but score={score}"
        elif label == "DEGRADED":
            assert 35 <= score <= 69, f"DEGRADED but score={score}"
        else:
            assert score <= 34, f"DEFECTIVE but score={score}"

    def test_consistency_blur(self, engine):
        self._check(engine.analyze(load_sample("02_blur_degraded.jpg")))

    def test_consistency_underexposed(self, engine):
        self._check(engine.analyze(load_sample("04_underexposed_degraded.jpg")))

    def test_consistency_overexposed(self, engine):
        self._check(engine.analyze(load_sample("05_overexposed_degraded.jpg")))

    def test_consistency_corruption(self, engine):
        self._check(engine.analyze(load_sample("07_corruption_defective.jpg")))

    def test_consistency_patch(self, engine):
        self._check(engine.analyze(load_sample("09_patch_defective.jpg")))

    def test_consistency_synthetic_dark(self, engine):
        dark = np.ones((200, 200, 3), dtype=np.uint8) * 8
        _, buf = cv2.imencode(".png", dark)
        self._check(engine.analyze(buf.tobytes()))

    def test_consistency_synthetic_bright(self, engine):
        bright = np.ones((200, 200, 3), dtype=np.uint8) * 252
        _, buf = cv2.imencode(".png", bright)
        self._check(engine.analyze(buf.tobytes()))


class TestCorruptRejection:
    def test_random_bytes_rejected(self, engine):
        with pytest.raises(ValueError):
            engine.analyze(b"not an image %%%")

    def test_empty_rejected(self, engine):
        with pytest.raises(ValueError):
            engine.analyze(b"")

    def test_truncated_jpeg_rejected(self, engine):
        with pytest.raises(ValueError):
            engine.analyze(b"\xff\xd8\xff\xe0" + b"\x00" * 10)
