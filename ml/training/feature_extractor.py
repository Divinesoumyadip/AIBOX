"""
Classical computer vision feature extraction module.

Extracts interpretable image quality features used by the Random Forest classifier.
Each feature is designed to capture a specific quality degradation type.
"""

from typing import Dict, Optional

import cv2
import numpy as np


def extract_sharpness_features(image: np.ndarray) -> Dict[str, float]:
    """
    Extract blur/sharpness features using Laplacian variance and gradient analysis.

    Returns:
        Dictionary of sharpness-related metrics.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image

    # Laplacian variance - primary sharpness metric
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    laplacian_var = float(laplacian.var())

    # Sobel gradient magnitude
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    gradient_magnitude = np.sqrt(sobel_x ** 2 + sobel_y ** 2)
    gradient_mean = float(gradient_magnitude.mean())
    gradient_std = float(gradient_magnitude.std())

    # Tenengrad focus measure
    tenengrad = float(np.sum(sobel_x ** 2 + sobel_y ** 2))

    return {
        "laplacian_variance": laplacian_var,
        "gradient_mean": gradient_mean,
        "gradient_std": gradient_std,
        "tenengrad": tenengrad / (image.shape[0] * image.shape[1]),
    }


def extract_exposure_features(image: np.ndarray) -> Dict[str, float]:
    """
    Extract exposure/brightness features using histogram analysis.

    Returns:
        Dictionary of exposure-related metrics.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image

    mean_brightness = float(gray.mean())
    std_brightness = float(gray.std())

    # Histogram-based metrics
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    hist_normalized = hist / hist.sum()

    # Proportion of very dark and very bright pixels
    dark_ratio = float(hist[:30].sum() / hist.sum())
    bright_ratio = float(hist[220:].sum() / hist.sum())

    # Histogram entropy
    hist_nonzero = hist_normalized[hist_normalized > 0]
    entropy = float(-np.sum(hist_nonzero * np.log2(hist_nonzero)))

    # Percentile statistics
    p5 = float(np.percentile(gray, 5))
    p95 = float(np.percentile(gray, 95))
    dynamic_range = p95 - p5

    return {
        "mean_brightness": mean_brightness,
        "std_brightness": std_brightness,
        "dark_pixel_ratio": dark_ratio,
        "bright_pixel_ratio": bright_ratio,
        "histogram_entropy": entropy,
        "p5_brightness": p5,
        "p95_brightness": p95,
        "dynamic_range": dynamic_range,
    }


def extract_noise_features(image: np.ndarray) -> Dict[str, float]:
    """
    Extract noise features using FFT high-frequency analysis and residual statistics.

    Returns:
        Dictionary of noise-related metrics.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    gray_float = gray.astype(np.float64)

    # FFT-based high-frequency energy ratio
    fft = np.fft.fft2(gray_float)
    fft_magnitude = np.abs(np.fft.fftshift(fft))
    h, w = gray.shape
    center_h, center_w = h // 2, w // 2
    radius = min(h, w) // 4
    y_coords, x_coords = np.ogrid[:h, :w]
    distance_mask = (y_coords - center_h) ** 2 + (x_coords - center_w) ** 2
    low_freq_mask = distance_mask <= radius ** 2
    high_freq_energy = float(fft_magnitude[~low_freq_mask].sum())
    low_freq_energy = float(fft_magnitude[low_freq_mask].sum())
    total_energy = high_freq_energy + low_freq_energy
    high_freq_ratio = high_freq_energy / (total_energy + 1e-8)

    # Residual noise estimation (difference from smoothed version)
    smoothed = cv2.GaussianBlur(gray, (5, 5), 1.0)
    residual = gray_float - smoothed.astype(np.float64)
    noise_std = float(residual.std())
    noise_mean_abs = float(np.abs(residual).mean())

    # Local variance (high in noisy images)
    local_var = cv2.Laplacian(gray, cv2.CV_64F).var()

    return {
        "fft_high_freq_ratio": high_freq_ratio,
        "noise_residual_std": noise_std,
        "noise_residual_mean_abs": noise_mean_abs,
        "local_variance": float(local_var),
    }


def extract_contrast_features(image: np.ndarray) -> Dict[str, float]:
    """
    Extract contrast and texture features.

    Returns:
        Dictionary of contrast-related metrics.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image

    # RMS contrast
    rms_contrast = float(gray.std())

    # Michelson contrast
    max_val = float(gray.max())
    min_val = float(gray.min())
    michelson = (max_val - min_val) / (max_val + min_val + 1e-8)

    # Local contrast via standard deviation of local patches
    kernel = np.ones((9, 9), np.float32) / 81
    local_mean = cv2.filter2D(gray.astype(np.float32), -1, kernel)
    local_sq_mean = cv2.filter2D((gray.astype(np.float32)) ** 2, -1, kernel)
    local_std = np.sqrt(np.maximum(local_sq_mean - local_mean ** 2, 0))
    mean_local_contrast = float(local_std.mean())

    return {
        "rms_contrast": rms_contrast,
        "michelson_contrast": float(michelson),
        "mean_local_contrast": mean_local_contrast,
    }


def extract_saturation_features(image: np.ndarray) -> Dict[str, float]:
    """
    Extract color saturation features.

    Returns:
        Dictionary of saturation-related metrics.
    """
    if len(image.shape) == 2:
        return {"mean_saturation": 0.0, "std_saturation": 0.0, "low_saturation_ratio": 1.0}

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1].astype(np.float32)

    mean_sat = float(saturation.mean())
    std_sat = float(saturation.std())
    low_sat_ratio = float((saturation < 30).sum() / saturation.size)

    return {
        "mean_saturation": mean_sat,
        "std_saturation": std_sat,
        "low_saturation_ratio": low_sat_ratio,
    }


def extract_corruption_features(image: np.ndarray) -> Dict[str, float]:
    """
    Extract features that indicate image corruption or severe degradation.

    Returns:
        Dictionary of corruption-related metrics.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image

    # Proportion of pure black or pure white pixels (indicates corruption)
    total_pixels = gray.size
    black_ratio = float((gray == 0).sum() / total_pixels)
    white_ratio = float((gray == 255).sum() / total_pixels)
    extreme_pixel_ratio = black_ratio + white_ratio

    # Block artifact detection (blockiness)
    diff_h = np.abs(np.diff(gray.astype(np.float32), axis=0))
    diff_v = np.abs(np.diff(gray.astype(np.float32), axis=1))
    blockiness = float(diff_h.mean() + diff_v.mean())

    # Structural uniformity (corrupted regions tend to be very uniform)
    block_size = 16
    h, w = gray.shape
    block_vars = []
    for y in range(0, h - block_size, block_size):
        for x in range(0, w - block_size, block_size):
            block = gray[y:y + block_size, x:x + block_size]
            block_vars.append(float(block.var()))
    mean_block_var = float(np.mean(block_vars)) if block_vars else 0.0

    return {
        "black_pixel_ratio": black_ratio,
        "white_pixel_ratio": white_ratio,
        "extreme_pixel_ratio": extreme_pixel_ratio,
        "blockiness": blockiness,
        "mean_block_variance": mean_block_var,
    }


def extract_all_features(image: np.ndarray) -> Dict[str, float]:
    """
    Extract complete feature vector for Random Forest classification.

    Args:
        image: BGR image as numpy array.

    Returns:
        Dictionary of all extracted features.
    """
    features = {}
    features.update(extract_sharpness_features(image))
    features.update(extract_exposure_features(image))
    features.update(extract_noise_features(image))
    features.update(extract_contrast_features(image))
    features.update(extract_saturation_features(image))
    features.update(extract_corruption_features(image))
    return features


def features_to_vector(features: Dict[str, float]) -> np.ndarray:
    """
    Convert feature dictionary to ordered numpy vector for ML models.

    Args:
        features: Dictionary of feature name -> value.

    Returns:
        Ordered numpy array of feature values.
    """
    feature_order = [
        "laplacian_variance", "gradient_mean", "gradient_std", "tenengrad",
        "mean_brightness", "std_brightness", "dark_pixel_ratio", "bright_pixel_ratio",
        "histogram_entropy", "p5_brightness", "p95_brightness", "dynamic_range",
        "fft_high_freq_ratio", "noise_residual_std", "noise_residual_mean_abs", "local_variance",
        "rms_contrast", "michelson_contrast", "mean_local_contrast",
        "mean_saturation", "std_saturation", "low_saturation_ratio",
        "black_pixel_ratio", "white_pixel_ratio", "extreme_pixel_ratio",
        "blockiness", "mean_block_variance",
    ]
    return np.array([features.get(k, 0.0) for k in feature_order], dtype=np.float32)


def get_feature_names() -> list:
    """Return ordered list of feature names matching features_to_vector output."""
    return [
        "laplacian_variance", "gradient_mean", "gradient_std", "tenengrad",
        "mean_brightness", "std_brightness", "dark_pixel_ratio", "bright_pixel_ratio",
        "histogram_entropy", "p5_brightness", "p95_brightness", "dynamic_range",
        "fft_high_freq_ratio", "noise_residual_std", "noise_residual_mean_abs", "local_variance",
        "rms_contrast", "michelson_contrast", "mean_local_contrast",
        "mean_saturation", "std_saturation", "low_saturation_ratio",
        "black_pixel_ratio", "white_pixel_ratio", "extreme_pixel_ratio",
        "blockiness", "mean_block_variance",
    ]


def validate_and_decode_image(file_bytes: bytes) -> Optional[np.ndarray]:
    """
    Validate and decode image bytes using OpenCV.
    Returns None if the image cannot be decoded (corrupted/unreadable).

    Args:
        file_bytes: Raw image file bytes.

    Returns:
        Decoded BGR image array or None if invalid.
    """
    try:
        nparr = np.frombuffer(file_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if image is None:
            return None
        # Integrity checks
        if image.size == 0:
            return None
        if image.shape[0] < 8 or image.shape[1] < 8:
            return None
        return image
    except Exception:
        return None
