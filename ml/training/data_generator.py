"""
Synthetic image quality dataset generator.

Applies controlled degradations to clean source images to produce
labeled training, validation, and test sets. Source images are split
BEFORE generating degraded variants to prevent data leakage.
"""

import os
import cv2
import numpy as np
import json
import logging
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, asdict

logger = logging.getLogger(__name__)

RANDOM_SEED = 42
rng = np.random.default_rng(RANDOM_SEED)


# ── Degradation labels ──────────────────────────────────────────────────────

LABEL_ACCEPTABLE = "ACCEPTABLE"
LABEL_DEGRADED = "DEGRADED"
LABEL_DEFECTIVE = "DEFECTIVE"

ISSUE_BLUR = "blur"
ISSUE_UNDEREXPOSURE = "underexposure"
ISSUE_OVEREXPOSURE = "overexposure"
ISSUE_NOISE = "noise"
ISSUE_CORRUPTION = "corruption"
ISSUE_DEFECT = "defect"


@dataclass
class SampleMeta:
    """Metadata for a single generated sample."""
    filename: str
    label: str
    issues: list
    severity: str
    split: str


# ── Degradation functions ────────────────────────────────────────────────────

def apply_gaussian_blur(image: np.ndarray, severity: str) -> np.ndarray:
    """Apply Gaussian blur at low/medium/high severity."""
    ksize = {"low": 5, "medium": 15, "high": 31}[severity]
    return cv2.GaussianBlur(image, (ksize, ksize), 0)


def apply_motion_blur(image: np.ndarray, severity: str) -> np.ndarray:
    """Apply horizontal motion blur."""
    size = {"low": 10, "medium": 25, "high": 45}[severity]
    kernel = np.zeros((size, size))
    kernel[size // 2, :] = 1.0 / size
    return cv2.filter2D(image, -1, kernel)


def apply_underexposure(image: np.ndarray, severity: str) -> np.ndarray:
    """Darken image to simulate underexposure."""
    factor = {"low": 0.6, "medium": 0.35, "high": 0.15}[severity]
    return np.clip(image.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def apply_overexposure(image: np.ndarray, severity: str) -> np.ndarray:
    """Brighten image to simulate overexposure."""
    factor = {"low": 1.5, "medium": 2.2, "high": 3.5}[severity]
    return np.clip(image.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def apply_gaussian_noise(image: np.ndarray, severity: str) -> np.ndarray:
    """Add Gaussian noise."""
    std = {"low": 15, "medium": 40, "high": 80}[severity]
    noise = rng.normal(0, std, image.shape).astype(np.float32)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def apply_salt_pepper_noise(image: np.ndarray, severity: str) -> np.ndarray:
    """Add salt-and-pepper noise."""
    density = {"low": 0.02, "medium": 0.08, "high": 0.18}[severity]
    out = image.copy()
    total = image.size // image.shape[2] if len(image.shape) == 3 else image.size
    num_pixels = int(total * density)
    # Salt
    coords = [rng.integers(0, s, num_pixels) for s in image.shape[:2]]
    out[coords[0], coords[1]] = 255
    # Pepper
    coords = [rng.integers(0, s, num_pixels) for s in image.shape[:2]]
    out[coords[0], coords[1]] = 0
    return out


def apply_compression_artifacts(image: np.ndarray, severity: str) -> np.ndarray:
    """Simulate JPEG compression artifacts."""
    quality = {"low": 30, "medium": 10, "high": 2}[severity]
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    _, encoded = cv2.imencode(".jpg", image, encode_param)
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)


def apply_corruption(image: np.ndarray, severity: str) -> np.ndarray:
    """Simulate severe image corruption with black patches and artifacts."""
    out = image.copy()
    h, w = out.shape[:2]
    num_patches = {"low": 2, "medium": 5, "high": 10}[severity]
    for _ in range(num_patches):
        ph = rng.integers(h // 10, h // 3)
        pw = rng.integers(w // 10, w // 3)
        py = rng.integers(0, h - ph)
        px = rng.integers(0, w - pw)
        fill = rng.choice([0, 255, int(rng.integers(0, 256))])
        out[py:py + ph, px:px + pw] = fill
    return out


def apply_scratch_defect(image: np.ndarray, severity: str) -> np.ndarray:
    """Draw scratch-like lines to simulate physical defects."""
    out = image.copy()
    h, w = out.shape[:2]
    num_scratches = {"low": 1, "medium": 3, "high": 6}[severity]
    for _ in range(num_scratches):
        x1, y1 = rng.integers(0, w), rng.integers(0, h)
        x2, y2 = rng.integers(0, w), rng.integers(0, h)
        color = (int(rng.integers(0, 80)),) * 3
        thickness = int(rng.integers(1, 3))
        cv2.line(out, (x1, y1), (x2, y2), color, thickness)
    return out


def apply_dead_pixels(image: np.ndarray, severity: str) -> np.ndarray:
    """Add dead-pixel-like spots."""
    out = image.copy()
    num = {"low": 50, "medium": 300, "high": 1000}[severity]
    h, w = out.shape[:2]
    ys = rng.integers(0, h, num)
    xs = rng.integers(0, w, num)
    for y, x in zip(ys, xs):
        out[y, x] = rng.choice([[0, 0, 0], [255, 255, 255]])
    return out


def apply_color_artifact(image: np.ndarray, severity: str) -> np.ndarray:
    """Apply channel-shift color artifacts."""
    out = image.astype(np.float32)
    shift = {"low": 20, "medium": 60, "high": 120}[severity]
    channel = rng.integers(0, 3)
    out[:, :, channel] = np.clip(out[:, :, channel] + shift, 0, 255)
    return out.astype(np.uint8)


def apply_missing_region(image: np.ndarray, severity: str) -> np.ndarray:
    """Black out a localized region to simulate missing data."""
    out = image.copy()
    h, w = out.shape[:2]
    frac = {"low": 0.05, "medium": 0.15, "high": 0.30}[severity]
    ph = int(h * frac)
    pw = int(w * frac)
    py = rng.integers(0, max(1, h - ph))
    px = rng.integers(0, max(1, w - pw))
    out[py:py + ph, px:px + pw] = 0
    return out


# ── Degradation registry ─────────────────────────────────────────────────────

DEGRADATIONS = {
    ISSUE_BLUR: {
        "fn": apply_gaussian_blur,
        "label": LABEL_DEGRADED,
        "severities": ["low", "medium", "high"],
    },
    "motion_blur": {
        "fn": apply_motion_blur,
        "label": LABEL_DEGRADED,
        "severities": ["low", "medium", "high"],
        "issue": ISSUE_BLUR,
    },
    ISSUE_UNDEREXPOSURE: {
        "fn": apply_underexposure,
        "label": LABEL_DEGRADED,
        "severities": ["low", "medium", "high"],
    },
    ISSUE_OVEREXPOSURE: {
        "fn": apply_overexposure,
        "label": LABEL_DEGRADED,
        "severities": ["low", "medium", "high"],
    },
    "gaussian_noise": {
        "fn": apply_gaussian_noise,
        "label": LABEL_DEGRADED,
        "severities": ["low", "medium", "high"],
        "issue": ISSUE_NOISE,
    },
    "salt_pepper": {
        "fn": apply_salt_pepper_noise,
        "label": LABEL_DEGRADED,
        "severities": ["low", "medium", "high"],
        "issue": ISSUE_NOISE,
    },
    "compression": {
        "fn": apply_compression_artifacts,
        "label": LABEL_DEGRADED,
        "severities": ["low", "medium", "high"],
        "issue": ISSUE_CORRUPTION,
    },
    ISSUE_CORRUPTION: {
        "fn": apply_corruption,
        "label": LABEL_DEFECTIVE,
        "severities": ["low", "medium", "high"],
    },
    "scratch": {
        "fn": apply_scratch_defect,
        "label": LABEL_DEFECTIVE,
        "severities": ["low", "medium", "high"],
        "issue": ISSUE_DEFECT,
    },
    "dead_pixels": {
        "fn": apply_dead_pixels,
        "label": LABEL_DEFECTIVE,
        "severities": ["medium", "high"],
        "issue": ISSUE_DEFECT,
    },
    "color_artifact": {
        "fn": apply_color_artifact,
        "label": LABEL_DEFECTIVE,
        "severities": ["low", "medium", "high"],
        "issue": ISSUE_DEFECT,
    },
    "missing_region": {
        "fn": apply_missing_region,
        "label": LABEL_DEFECTIVE,
        "severities": ["low", "medium", "high"],
        "issue": ISSUE_DEFECT,
    },
}


# ── Dataset builder ──────────────────────────────────────────────────────────

def generate_clean_images(output_dir: Path, n: int = 120) -> list[Path]:
    """
    Generate synthetic clean base images using simple procedural patterns.
    Used when no real source images are available.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(n):
        h, w = rng.integers(180, 320), rng.integers(180, 320)
        img_type = i % 4
        if img_type == 0:
            # Gradient
            img = np.zeros((h, w, 3), dtype=np.uint8)
            for c in range(3):
                img[:, :, c] = np.tile(
                    np.linspace(rng.integers(30, 80), rng.integers(160, 220), w),
                    (h, 1)
                ).astype(np.uint8)
        elif img_type == 1:
            # Texture pattern
            xs = np.arange(w)
            ys = np.arange(h)
            xx, yy = np.meshgrid(xs, ys)
            freq = rng.uniform(0.05, 0.2)
            pattern = (np.sin(xx * freq) * np.cos(yy * freq) * 127 + 128).astype(np.uint8)
            img = cv2.merge([pattern, pattern, pattern])
        elif img_type == 2:
            # Random shapes
            img = np.ones((h, w, 3), dtype=np.uint8) * int(rng.integers(180, 240))
            for _ in range(rng.integers(3, 8)):
                color = tuple(int(x) for x in rng.integers(20, 220, 3))
                x1, y1 = rng.integers(0, w), rng.integers(0, h)
                x2, y2 = rng.integers(0, w), rng.integers(0, h)
                cv2.rectangle(img, (min(x1, x2), min(y1, y2)),
                              (max(x1, x2), max(y1, y2)), color, -1)
        else:
            # Noise texture (acceptable level)
            base = int(rng.integers(100, 180))
            img = np.clip(
                rng.normal(base, 15, (h, w, 3)), 0, 255
            ).astype(np.uint8)

        path = output_dir / f"clean_{i:04d}.png"
        cv2.imwrite(str(path), img)
        paths.append(path)
    return paths


def build_dataset(
    source_dir: Optional[Path],
    output_dir: Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> dict:
    """
    Build a labeled dataset with strict source-level train/val/test split.

    Args:
        source_dir: Directory of clean source images. If None, synthetic
                    images are generated automatically.
        output_dir: Root directory for the generated dataset.
        train_ratio: Fraction of source images for training.
        val_ratio: Fraction for validation (remainder goes to test).

    Returns:
        Dictionary with split → list of SampleMeta.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load or generate source images
    if source_dir and source_dir.exists():
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
        source_paths = [p for p in source_dir.iterdir() if p.suffix.lower() in exts]
    else:
        logger.info("No source_dir provided — generating synthetic base images.")
        source_paths = generate_clean_images(output_dir / "clean_sources")

    if not source_paths:
        raise RuntimeError("No source images found or generated.")

    # Shuffle and split SOURCE images before any degradation
    indices = np.arange(len(source_paths))
    rng.shuffle(indices)
    n_train = int(len(indices) * train_ratio)
    n_val = int(len(indices) * val_ratio)
    splits = {
        "train": [source_paths[i] for i in indices[:n_train]],
        "val": [source_paths[i] for i in indices[n_train:n_train + n_val]],
        "test": [source_paths[i] for i in indices[n_train + n_val:]],
    }

    metadata: dict[str, list] = {"train": [], "val": [], "test": []}

    for split_name, paths in splits.items():
        split_dir = output_dir / split_name
        split_dir.mkdir(exist_ok=True)

        for src_path in paths:
            src_img = cv2.imread(str(src_path))
            if src_img is None:
                continue

            # Always include clean (acceptable) version
            clean_name = f"clean_{src_path.stem}.png"
            cv2.imwrite(str(split_dir / clean_name), src_img)
            metadata[split_name].append(SampleMeta(
                filename=str(split_dir / clean_name),
                label=LABEL_ACCEPTABLE,
                issues=[],
                severity="none",
                split=split_name,
            ))

            # Apply each degradation type
            for deg_name, deg_cfg in DEGRADATIONS.items():
                fn = deg_cfg["fn"]
                label = deg_cfg["label"]
                issue = deg_cfg.get("issue", deg_name)
                for severity in deg_cfg["severities"]:
                    try:
                        degraded = fn(src_img.copy(), severity)
                        fname = f"{deg_name}_{severity}_{src_path.stem}.png"
                        fpath = split_dir / fname
                        cv2.imwrite(str(fpath), degraded)
                        metadata[split_name].append(SampleMeta(
                            filename=str(fpath),
                            label=label,
                            issues=[issue],
                            severity=severity,
                            split=split_name,
                        ))
                    except Exception as exc:
                        logger.warning("Failed %s/%s on %s: %s",
                                       deg_name, severity, src_path.name, exc)

    # Persist metadata
    meta_path = output_dir / "metadata.json"
    serializable = {
        split: [asdict(m) for m in items]
        for split, items in metadata.items()
    }
    with open(meta_path, "w") as f:
        json.dump(serializable, f, indent=2)

    counts = {s: len(v) for s, v in metadata.items()}
    logger.info("Dataset built: %s", counts)
    return metadata


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    build_dataset(
        source_dir=None,
        output_dir=Path("../../data/dataset"),
    )
    print("Dataset generation complete.")
