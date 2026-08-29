"""
Dataset generation module.

Uses REAL photographs (scikit-image built-ins + downloaded photos) as source images.
Applies synthetic degradations after a strict train/val/test split on SOURCE images
to prevent data leakage. ACCEPTABLE class is rebalanced to ~25-30% via multiple
clean crops per source image.
"""

import csv, os, random, shutil
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15
CROP_SIZE   = 224

DEGRADATION_CONFIG = {
    "clean":                {"label": "ACCEPTABLE", "score_range": (75, 100)},
    "blur_gaussian":        {"label": "DEGRADED",   "score_range": (40, 69)},
    "blur_motion":          {"label": "DEGRADED",   "score_range": (40, 69)},
    "underexposed":         {"label": "DEGRADED",   "score_range": (40, 69)},
    "overexposed":          {"label": "DEGRADED",   "score_range": (40, 69)},
    "noise_gaussian":       {"label": "DEGRADED",   "score_range": (45, 69)},
    "noise_salt_pepper":    {"label": "DEGRADED",   "score_range": (45, 69)},
    "compression":          {"label": "DEGRADED",   "score_range": (50, 69)},
    "corruption":           {"label": "DEFECTIVE",  "score_range": (0,  34)},
    "defect_scratch":       {"label": "DEFECTIVE",  "score_range": (0,  34)},
    "defect_dead_pixels":   {"label": "DEFECTIVE",  "score_range": (0,  34)},
    "defect_patch":         {"label": "DEFECTIVE",  "score_range": (0,  34)},
    "defect_color_artifact":{"label": "DEFECTIVE",  "score_range": (0,  34)},
    "combined":             {"label": "DEFECTIVE",  "score_range": (0,  34)},
}


# ── Degradation functions (unchanged from v2) ──────────────────────────────────

def apply_gaussian_blur(image, severity=1.0):
    k = int(5 + severity * 20); k = k if k % 2 == 1 else k + 1
    return cv2.GaussianBlur(image, (k, k), severity * 5.0)

def apply_motion_blur(image, severity=1.0):
    size = int(10 + severity * 20)
    kernel = np.zeros((size, size)); kernel[int((size-1)/2), :] = 1.0 / size
    return cv2.filter2D(image, -1, kernel)

def apply_underexposure(image, severity=1.0):
    # gamma > 1 darkens: pixel^gamma < pixel for pixel in [0,1]
    gamma = 1.0 + severity * 2.5
    table = np.array([((i/255.0)**gamma)*255 for i in range(256)]).astype(np.uint8)
    return cv2.LUT(image, table)

def apply_overexposure(image, severity=1.0):
    return np.clip(image.astype(np.float32) * (1.0 + severity * 2.0), 0, 255).astype(np.uint8)

def apply_gaussian_noise(image, severity=1.0):
    noise = np.random.normal(0, severity * 50.0, image.shape).astype(np.float32)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)

def apply_salt_pepper_noise(image, severity=1.0):
    noisy = image.copy(); density = severity * 0.15
    noisy[np.random.random(image.shape[:2]) < density/2] = 255
    noisy[np.random.random(image.shape[:2]) < density/2] = 0
    return noisy

def apply_compression_artifacts(image, severity=1.0):
    quality = max(1, int(80 - severity * 75))
    _, enc = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)

def apply_corruption(image, severity=1.0):
    out = image.copy(); h, w = out.shape[:2]
    for _ in range(int(severity * 20)):
        x,y = random.randint(0,w-1), random.randint(0,h-1)
        bw,bh = random.randint(10,max(11,int(w*0.3))), random.randint(10,max(11,int(h*0.3)))
        out[y:min(y+bh,h), x:min(x+bw,w)] = np.random.randint(0,256,(min(bh,h-y),min(bw,w-x),3),dtype=np.uint8)
    return out

def apply_scratch_defect(image, severity=1.0):
    out = image.copy(); h, w = out.shape[:2]
    for _ in range(int(1 + severity * 5)):
        x1,y1 = random.randint(0,w), random.randint(0,h)
        x2,y2 = random.randint(0,w), random.randint(0,h)
        cv2.line(out,(x1,y1),(x2,y2),random.choice([(255,255,255),(0,0,0)]),random.randint(1,3))
    return out

def apply_dead_pixel_defect(image, severity=1.0):
    out = image.copy(); h, w = out.shape[:2]
    for _ in range(int(severity * 500)):
        out[random.randint(0,h-1), random.randint(0,w-1)] = random.choice([[0,0,0],[255,255,255],[255,0,0]])
    return out

def apply_patch_defect(image, severity=1.0):
    out = image.copy(); h, w = out.shape[:2]
    for _ in range(int(1 + severity * 3)):
        x,y = random.randint(0,max(0,w-50)), random.randint(0,max(0,h-50))
        pw,ph = random.randint(20,max(21,int(w*0.3))), random.randint(20,max(21,int(h*0.3)))
        out[y:min(y+ph,h), x:min(x+pw,w)] = random.choice([0,255])
    return out

def apply_color_artifact_defect(image, severity=1.0):
    out = image.copy().astype(np.float32); h, w = out.shape[:2]
    for _ in range(int(1 + severity * 4)):
        x,y = random.randint(0,max(0,w-30)), random.randint(0,max(0,h-30))
        rw,rh = random.randint(15,max(16,int(w*0.25))), random.randint(15,max(16,int(h*0.25)))
        ch = random.randint(0,2)
        out[y:min(y+rh,h), x:min(x+rw,w), ch] = np.clip(
            out[y:min(y+rh,h), x:min(x+rw,w), ch] + random.uniform(50,150)*random.choice([-1,1]), 0, 255)
    return out.astype(np.uint8)

def apply_combined_degradation(image, severity=1.0):
    result = image.copy()
    fns = random.sample([apply_gaussian_blur, apply_gaussian_noise,
                         apply_compression_artifacts, apply_scratch_defect, apply_patch_defect], k=random.randint(2,3))
    for fn in fns:
        result = fn(result, severity=severity*0.6)
    return result

DEGRADATION_FUNCTIONS = {
    "clean":                 lambda img, sev: img,
    "blur_gaussian":         apply_gaussian_blur,
    "blur_motion":           apply_motion_blur,
    "underexposed":          apply_underexposure,
    "overexposed":           apply_overexposure,
    "noise_gaussian":        apply_gaussian_noise,
    "noise_salt_pepper":     apply_salt_pepper_noise,
    "compression":           apply_compression_artifacts,
    "corruption":            apply_corruption,
    "defect_scratch":        apply_scratch_defect,
    "defect_dead_pixels":    apply_dead_pixel_defect,
    "defect_patch":          apply_patch_defect,
    "defect_color_artifact": apply_color_artifact_defect,
    "combined":              apply_combined_degradation,
}


# ── Source image loading ───────────────────────────────────────────────────────

MIN_SOURCE_IMAGES = 50


def load_real_source_images(source_dir: Path, crop_size: int = CROP_SIZE) -> list:
    """
    Load real photographs from source_dir and extract multiple crops per image.
    Returns list of (crop_array, source_path) tuples.
    All crops are crop_size x crop_size BGR arrays.

    Exits non-zero if fewer than MIN_SOURCE_IMAGES found.
    Run fetch_source_images.py first.
    """
    import sys as _sys
    image_files = sorted(list(source_dir.glob("*.jpg")) + list(source_dir.glob("*.png")))
    if len(image_files) < MIN_SOURCE_IMAGES:
        print(
            f"\nERROR: Only {len(image_files)} source images found in {source_dir}\n"
            f"  Need >= {MIN_SOURCE_IMAGES}. Run: python ml/training/fetch_source_images.py",
            file=_sys.stderr,
        )
        _sys.exit(1)
    crops = []
    rng = np.random.RandomState(RANDOM_SEED)

    for img_path in image_files:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        # Ensure minimum size
        if h < crop_size or w < crop_size:
            scale = max(crop_size/h, crop_size/w) * 1.05
            img = cv2.resize(img, (int(w*scale+1), int(h*scale+1)))
            h, w = img.shape[:2]

        # How many crops: larger images yield more
        n_crops = max(1, min(8, (h*w) // (crop_size*crop_size)))

        positions_used = set()
        for _ in range(n_crops * 5):
            if len([p for p in positions_used]) >= n_crops:
                break
            y = rng.randint(0, max(1, h - crop_size))
            x = rng.randint(0, max(1, w - crop_size))
            cell = (y // 64, x // 64)
            if cell not in positions_used:
                positions_used.add(cell)
                crop = img[y:y+crop_size, x:x+crop_size].copy()
                crops.append((crop, str(img_path)))

    print(f"Loaded {len(image_files)} real source images → {len(crops)} crops")
    return crops


def split_crops(crops: list) -> Tuple[list, list, list]:
    """
    Split by SOURCE IMAGE path — all crops from the same photo go to the same split.
    Prevents leakage of the same scene across train/val/test.
    """
    from collections import defaultdict
    by_source = defaultdict(list)
    for crop, src in crops:
        by_source[src].append(crop)

    sources = sorted(by_source.keys())
    rng = random.Random(RANDOM_SEED)
    rng.shuffle(sources)

    n = len(sources)
    train_end = int(n * TRAIN_RATIO)
    val_end   = train_end + int(n * VAL_RATIO)

    train_crops = [(c, s) for s in sources[:train_end]       for c in by_source[s]]
    val_crops   = [(c, s) for s in sources[train_end:val_end] for c in by_source[s]]
    test_crops  = [(c, s) for s in sources[val_end:]          for c in by_source[s]]

    return train_crops, val_crops, test_crops


def generate_split_dataset(crops: list, output_dir: Path, split_name: str,
                           severities=(0.3, 0.6, 1.0)) -> list:
    """
    Generate all degradation variants for one split.
    ACCEPTABLE class: 1 clean copy per crop  (~1 / 13 = ~7.7% raw)
    To hit 25-30%, we generate 4 clean crops per source crop and
    only 1 version (sev=1.0) of defective types.
    """
    split_dir = output_dir / split_name
    records = []

    ACCEPTABLE_COPIES = 8   # clean crops per source crop
    DEGRADED_SEVS     = [0.4, 0.8, 1.0]
    DEFECTIVE_SEVS    = [1.0]           # defects at full severity only

    for deg_type, deg_fn in DEGRADATION_FUNCTIONS.items():
        deg_dir = split_dir / deg_type
        deg_dir.mkdir(parents=True, exist_ok=True)
        config  = DEGRADATION_CONFIG[deg_type]

        for idx, (crop, src_path) in enumerate(crops):
            src_stem = Path(src_path).stem

            if deg_type == "clean":
                # Multiple clean copies to rebalance class distribution
                for copy_idx in range(ACCEPTABLE_COPIES):
                    out_path = deg_dir / f"{src_stem}_{idx:04d}_c{copy_idx}.png"
                    cv2.imwrite(str(out_path), crop)
                    records.append((str(out_path), deg_type, config["label"],
                                    random.randint(*config["score_range"])))

            elif config["label"] == "DEGRADED":
                for sev in DEGRADED_SEVS:
                    degraded = deg_fn(crop.copy(), severity=sev)
                    tag = f"sev{int(sev*10):02d}"
                    out_path = deg_dir / f"{src_stem}_{idx:04d}_{tag}.png"
                    cv2.imwrite(str(out_path), degraded)
                    records.append((str(out_path), deg_type, config["label"],
                                    random.randint(*config["score_range"])))

            else:  # DEFECTIVE
                for sev in DEFECTIVE_SEVS:
                    degraded = deg_fn(crop.copy(), severity=sev)
                    out_path = deg_dir / f"{src_stem}_{idx:04d}_def.png"
                    cv2.imwrite(str(out_path), degraded)
                    records.append((str(out_path), deg_type, config["label"],
                                    random.randint(*config["score_range"])))

    return records


def save_manifest(records: list, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_path", "degradation_type", "label", "quality_score"])
        w.writerows(records)


def class_distribution(records: list) -> dict:
    from collections import Counter
    c = Counter(r[2] for r in records)
    total = sum(c.values())
    return {k: f"{v} ({v/total*100:.1f}%)" for k,v in c.items()}


def main():
    base_dir   = Path(__file__).parent.parent.parent
    source_dir = base_dir / "data" / "real_source_images"
    dataset_dir= base_dir / "data" / "dataset"

    print("Loading real source images...")
    all_crops = load_real_source_images(source_dir)

    print("Splitting by source photo (no leakage)...")
    train_crops, val_crops, test_crops = split_crops(all_crops)
    print(f"Train sources: {len(set(s for _,s in train_crops))} | "
          f"Val: {len(set(s for _,s in val_crops))} | "
          f"Test: {len(set(s for _,s in test_crops))}")

    print("\nGenerating train split...")
    train_rec = generate_split_dataset(train_crops, dataset_dir, "train")
    save_manifest(train_rec, dataset_dir / "train_manifest.csv")
    print(f"  Train: {len(train_rec)} images | {class_distribution(train_rec)}")

    print("Generating val split...")
    val_rec = generate_split_dataset(val_crops, dataset_dir, "val")
    save_manifest(val_rec, dataset_dir / "val_manifest.csv")
    print(f"  Val:  {len(val_rec)} images | {class_distribution(val_rec)}")

    print("Generating test split...")
    test_rec = generate_split_dataset(test_crops, dataset_dir, "test")
    save_manifest(test_rec, dataset_dir / "test_manifest.csv")
    print(f"  Test: {len(test_rec)} images | {class_distribution(test_rec)}")

    print(f"\nTotal: {len(train_rec)+len(val_rec)+len(test_rec)} images across 3 splits")


if __name__ == "__main__":
    main()
