"""
Tests for CV feature extraction and file validation utilities.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "ml" / "training"))


class TestFeatureExtractor:
    """Test that CV features return correct values for synthetic inputs."""

    def test_sharp_image_has_high_laplacian(self):
        from feature_extractor import extract_sharpness_features
        # Checkerboard = very sharp edges
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        img[::2, ::2] = 255
        features = extract_sharpness_features(img)
        assert features["laplacian_variance"] > 1000

    def test_blurry_image_has_low_laplacian(self):
        from feature_extractor import extract_sharpness_features
        img = np.ones((100, 100, 3), dtype=np.uint8) * 128
        blurred = cv2.GaussianBlur(img, (31, 31), 10)
        features = extract_sharpness_features(blurred)
        assert features["laplacian_variance"] < 10

    def test_dark_image_has_low_brightness(self):
        from feature_extractor import extract_exposure_features
        dark = np.ones((100, 100, 3), dtype=np.uint8) * 10
        features = extract_exposure_features(dark)
        assert features["mean_brightness"] < 20
        assert features["dark_pixel_ratio"] > 0.5

    def test_bright_image_has_high_brightness(self):
        from feature_extractor import extract_exposure_features
        bright = np.ones((100, 100, 3), dtype=np.uint8) * 245
        features = extract_exposure_features(bright)
        assert features["mean_brightness"] > 230
        assert features["bright_pixel_ratio"] > 0.5

    def test_noisy_image_has_high_noise_std(self):
        from feature_extractor import extract_noise_features
        noisy = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
        features = extract_noise_features(noisy)
        assert features["noise_residual_std"] > 20

    def test_smooth_image_has_low_noise_std(self):
        from feature_extractor import extract_noise_features
        smooth = np.ones((100, 100, 3), dtype=np.uint8) * 128
        features = extract_noise_features(smooth)
        assert features["noise_residual_std"] < 5

    def test_corrupted_image_has_high_extreme_pixel_ratio(self):
        from feature_extractor import extract_corruption_features
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        img[:50, :] = 255  # Half black, half white
        features = extract_corruption_features(img)
        assert features["extreme_pixel_ratio"] > 0.4

    def test_extract_all_features_returns_27_features(self):
        from feature_extractor import extract_all_features, features_to_vector, get_feature_names
        img = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
        features = extract_all_features(img)
        vec = features_to_vector(features)
        names = get_feature_names()
        assert len(vec) == 27
        assert len(names) == 27
        assert vec.shape == (27,)

    def test_features_are_finite(self):
        from feature_extractor import extract_all_features, features_to_vector
        img = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
        vec = features_to_vector(extract_all_features(img))
        assert np.all(np.isfinite(vec))


class TestImageValidation:
    """Test image decoding validation."""

    def test_valid_png_decodes(self):
        from feature_extractor import validate_and_decode_image
        img = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
        _, buf = cv2.imencode(".png", img)
        result = validate_and_decode_image(buf.tobytes())
        assert result is not None
        assert result.shape == (100, 100, 3)

    def test_corrupt_bytes_returns_none(self):
        from feature_extractor import validate_and_decode_image
        result = validate_and_decode_image(b"not an image at all %%%")
        assert result is None

    def test_empty_bytes_returns_none(self):
        from feature_extractor import validate_and_decode_image
        result = validate_and_decode_image(b"")
        assert result is None


class TestDegradations:
    """Test that synthetic degradations produce expected effects."""

    def setup_method(self):
        """Create a clean base image."""
        self.base = np.ones((100, 100, 3), dtype=np.uint8) * 128

    def test_underexposure_darkens_image(self):
        from generate_dataset import apply_underexposure
        from feature_extractor import extract_exposure_features
        result = apply_underexposure(self.base, severity=1.0)
        orig_brightness = extract_exposure_features(self.base)["mean_brightness"]
        dark_brightness = extract_exposure_features(result)["mean_brightness"]
        assert dark_brightness < orig_brightness, "Underexposure should darken the image"

    def test_overexposure_brightens_image(self):
        from generate_dataset import apply_overexposure
        from feature_extractor import extract_exposure_features
        result = apply_overexposure(self.base, severity=1.0)
        orig_brightness = extract_exposure_features(self.base)["mean_brightness"]
        bright_brightness = extract_exposure_features(result)["mean_brightness"]
        assert bright_brightness > orig_brightness, "Overexposure should brighten the image"

    def test_gaussian_blur_reduces_sharpness(self):
        from generate_dataset import apply_gaussian_blur
        from feature_extractor import extract_sharpness_features
        # Use a sharp image for this test
        sharp = np.zeros((100, 100, 3), dtype=np.uint8)
        sharp[::4, ::4] = 255
        blurred = apply_gaussian_blur(sharp, severity=1.0)
        sharp_var = extract_sharpness_features(sharp)["laplacian_variance"]
        blur_var = extract_sharpness_features(blurred)["laplacian_variance"]
        assert blur_var < sharp_var, "Blurring should reduce sharpness"

    def test_gaussian_noise_increases_noise_level(self):
        from generate_dataset import apply_gaussian_noise
        from feature_extractor import extract_noise_features
        noisy = apply_gaussian_noise(self.base, severity=1.0)
        orig_noise = extract_noise_features(self.base)["noise_residual_std"]
        noisy_noise = extract_noise_features(noisy)["noise_residual_std"]
        assert noisy_noise > orig_noise, "Noise should increase residual std"

    def test_scratch_defect_modifies_image(self):
        from generate_dataset import apply_scratch_defect
        result = apply_scratch_defect(self.base.copy(), severity=1.0)
        assert not np.array_equal(result, self.base), "Scratch defect should modify image"

    def test_patch_defect_creates_extreme_pixels(self):
        from generate_dataset import apply_patch_defect
        from feature_extractor import extract_corruption_features
        mid_gray = np.ones((200, 200, 3), dtype=np.uint8) * 128
        result = apply_patch_defect(mid_gray, severity=1.0)
        features = extract_corruption_features(result)
        assert features["extreme_pixel_ratio"] > 0, "Patch defect should create extreme pixels"
