"""
fetch_source_images.py

Downloads/assembles real photographs for training.
Uses scikit-image built-in photos + standard test images from OpenCV samples.
No API key required. All images are public domain or CC0.

Called automatically by train_all.py before generate_dataset.py.
"""

import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np

MIN_SOURCES = 50
OUTPUT_DIR = Path(__file__).parent.parent.parent / "data" / "real_source_images"
CROP_SIZE = 224


def fetch_skimage_photos(output_dir: Path) -> int:
    """Save all built-in scikit-image photographs (CC0)."""
    try:
        import skimage.data as skdata
    except ImportError:
        print("scikit-image not installed. Run: pip install scikit-image")
        return 0

    photos = {
        "astronaut": skdata.astronaut(),
        "coffee": skdata.coffee(),
        "chelsea": skdata.chelsea(),
        "rocket": skdata.rocket(),
        "hubble": skdata.hubble_deep_field(),
    }
    # Grayscale images — stack to 3 channels
    gray_photos = {
        "camera": skdata.camera(),
        "coins": skdata.coins(),
        "horse": skdata.horse(),
    }

    saved = 0
    for name, arr in photos.items():
        if arr.dtype != np.uint8:
            arr = (arr / arr.max() * 255).astype(np.uint8)
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(output_dir / f"{name}.png"), bgr)
        saved += 1

    for name, arr in gray_photos.items():
        if arr.dtype != np.uint8:
            arr = (arr / arr.max() * 255).astype(np.uint8)
        bgr = np.stack([arr, arr, arr], axis=2)
        cv2.imwrite(str(output_dir / f"{name}.png"), bgr)
        saved += 1

    return saved


def fetch_opencv_samples(output_dir: Path) -> int:
    """Download standard test images from OpenCV GitHub (public domain)."""
    urls = [
        ("https://raw.githubusercontent.com/opencv/opencv/master/samples/data/lena.jpg", "lena.jpg"),
        ("https://raw.githubusercontent.com/opencv/opencv/master/samples/data/baboon.jpg", "baboon.jpg"),
        ("https://raw.githubusercontent.com/opencv/opencv/master/samples/data/fruits.jpg", "fruits.jpg"),
    ]
    saved = 0
    for url, name in urls:
        dest = output_dir / name
        if dest.exists():
            saved += 1
            continue
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=15) as r:
                data = r.read()
            if len(data) > 5000:
                dest.write_bytes(data)
                saved += 1
                print(f"  Downloaded {name}")
            else:
                print(f"  Skipped {name} (too small)")
        except Exception as exc:
            print(f"  Could not download {name}: {exc}")
    return saved


def generate_diverse_crops(output_dir: Path, target_total: int = 120) -> int:
    """
    Generate 224×224 crops from existing source images to reach target_total.
    Crops use random positions with light augmentation for diversity.
    """
    existing = list(output_dir.glob("*.png")) + list(output_dir.glob("*.jpg"))
    if not existing:
        return 0

    rng = np.random.default_rng(42)
    saved = len(existing)

    for src_path in existing:
        if saved >= target_total:
            break
        img = cv2.imread(str(src_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        # Resize small images up
        if h < CROP_SIZE or w < CROP_SIZE:
            scale = max(CROP_SIZE / h, CROP_SIZE / w) * 1.1
            img = cv2.resize(img, (int(w * scale), int(h * scale)))
            h, w = img.shape[:2]

        n_crops = min(15, target_total - saved)
        for c in range(n_crops):
            y = rng.integers(0, h - CROP_SIZE)
            x = rng.integers(0, w - CROP_SIZE)
            crop = img[y : y + CROP_SIZE, x : x + CROP_SIZE].copy()

            # Slight brightness jitter
            if c > 0:
                factor = rng.uniform(0.85, 1.15)
                crop = np.clip(crop.astype(np.float32) * factor, 0, 255).astype(np.uint8)
            if c > 7:
                crop = cv2.flip(crop, 1)

            stem = src_path.stem
            out_path = output_dir / f"{stem}_crop_{saved:04d}.png"
            cv2.imwrite(str(out_path), crop)
            saved += 1
            if saved >= target_total:
                break

    return saved


def main() -> None:
    """Download and assemble source images, then validate count."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    existing = len(list(OUTPUT_DIR.glob("*.png")) + list(OUTPUT_DIR.glob("*.jpg")))
    if existing >= MIN_SOURCES:
        print(f"Source images already present: {existing} (>= {MIN_SOURCES}). Skipping download.")
        return

    print(f"Fetching real source photographs into {OUTPUT_DIR} ...")

    n = fetch_skimage_photos(OUTPUT_DIR)
    print(f"  scikit-image: {n} photos")

    n2 = fetch_opencv_samples(OUTPUT_DIR)
    print(f"  OpenCV samples: {n2} photos")

    n3 = generate_diverse_crops(OUTPUT_DIR, target_total=120)
    print(f"  After cropping: {n3} total images")

    final = len(list(OUTPUT_DIR.glob("*.png")) + list(OUTPUT_DIR.glob("*.jpg")))
    if final < MIN_SOURCES:
        print(
            f"\nERROR: Only {final} source images found (need >= {MIN_SOURCES}).\n"
            "Check network connectivity or add images manually to:\n"
            f"  {OUTPUT_DIR}",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"Source images ready: {final}")


if __name__ == "__main__":
    main()
