"""
Ablation study module.

Compares: CV features only vs Random Forest vs CNN vs Hybrid fusion.
Tunes hybrid fusion weights on the validation set.
Saves results for the evaluation report.
"""

import csv
import json
import os
import pickle
from itertools import product
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "training"))

from cnn_model import LightweightQualityCNN, NUM_CLASSES, preprocess_image_for_cnn
from feature_extractor import extract_all_features, features_to_vector

LABEL_MAP = {"ACCEPTABLE": 0, "DEGRADED": 1, "DEFECTIVE": 2}
LABEL_NAMES = ["ACCEPTABLE", "DEGRADED", "DEFECTIVE"]
RANDOM_SEED = 42


def load_manifest(path: Path) -> List[Tuple]:
    """Load dataset manifest."""
    records = []
    with open(path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            records.append((row["image_path"], LABEL_MAP[row["label"]]))
    return records


def extract_split_features(records: List[Tuple]) -> Tuple[np.ndarray, np.ndarray]:
    """Extract CV features for all records in a split."""
    features_list, labels = [], []
    for img_path, label in records:
        image = cv2.imread(img_path)
        if image is None:
            continue
        features = extract_all_features(image)
        features_list.append(features_to_vector(features))
        labels.append(label)
    return np.array(features_list, dtype=np.float32), np.array(labels, dtype=np.int32)


def get_cnn_probabilities(
    records: List[Tuple],
    cnn_model: LightweightQualityCNN,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Get CNN softmax probabilities for all records."""
    probs_list, labels = [], []
    cnn_model.eval()
    with torch.no_grad():
        for img_path, label in records:
            image = cv2.imread(img_path)
            if image is None:
                continue
            tensor = preprocess_image_for_cnn(image).to(device)
            output = cnn_model(tensor)
            proba = torch.softmax(output, dim=1).cpu().numpy()[0]
            probs_list.append(proba)
            labels.append(label)
    return np.array(probs_list, dtype=np.float32), np.array(labels, dtype=np.int32)


def metrics_from_proba(y_true: np.ndarray, proba: np.ndarray) -> Dict:
    """Compute standard metrics from probability matrix."""
    y_pred = np.argmax(proba, axis=1)
    acc = float(accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, average="macro"))
    try:
        auc = float(roc_auc_score(y_true, proba, multi_class="ovr", average="macro"))
    except Exception:
        auc = None
    return {"accuracy": acc, "f1_macro": f1, "roc_auc": auc}


def tune_fusion_weights(
    rf_val_proba: np.ndarray,
    cnn_val_proba: np.ndarray,
    y_val: np.ndarray,
) -> Dict:
    """
    Grid search over fusion weight combinations on the validation set.
    Returns the best weights by F1 macro.
    """
    best_f1 = -1.0
    best_weights = {"rf": 0.5, "cnn": 0.5}

    # Search over rf weight from 0.1 to 0.9 in steps of 0.05
    for rf_w in np.arange(0.1, 1.0, 0.05):
        cnn_w = round(1.0 - rf_w, 4)
        fused = rf_w * rf_val_proba + cnn_w * cnn_val_proba
        y_pred = np.argmax(fused, axis=1)
        f1 = float(f1_score(y_val, y_pred, average="macro"))
        if f1 > best_f1:
            best_f1 = f1
            best_weights = {"rf": round(float(rf_w), 4), "cnn": round(float(cnn_w), 4)}

    print(f"Best fusion weights: RF={best_weights['rf']}, CNN={best_weights['cnn']}, Val F1={best_f1:.4f}")
    return best_weights


def run_ablation_study(artifacts_dir: Path, data_dir: Path) -> Dict:
    """
    Run full ablation study comparing all model variants.

    Variants:
    1. CV features only (threshold-based, no ML)
    2. Random Forest on CV features
    3. CNN only
    4. Hybrid fusion (tuned weights)
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Loading manifests...")
    val_records = load_manifest(data_dir / "val_manifest.csv")
    test_records = load_manifest(data_dir / "test_manifest.csv")

    # --- Load models ---
    rf_dir = artifacts_dir / "rf"
    cnn_dir = artifacts_dir / "cnn"

    with open(rf_dir / "rf_model.pkl", "rb") as f:
        rf_model = pickle.load(f)
    with open(rf_dir / "rf_scaler.pkl", "rb") as f:
        rf_scaler = pickle.load(f)

    cnn_model = LightweightQualityCNN(num_classes=NUM_CLASSES)
    checkpoint = torch.load(cnn_dir / "cnn_best.pth", map_location=device)
    cnn_model.load_state_dict(checkpoint["model_state_dict"])
    cnn_model = cnn_model.to(device)

    print("Extracting features...")
    X_val, y_val = extract_split_features(val_records)
    X_test, y_test = extract_split_features(test_records)

    X_val_scaled = rf_scaler.transform(X_val)
    X_test_scaled = rf_scaler.transform(X_test)

    print("Getting CNN probabilities...")
    cnn_val_proba, _ = get_cnn_probabilities(val_records, cnn_model, device)
    cnn_test_proba, _ = get_cnn_probabilities(test_records, cnn_model, device)

    rf_val_proba = rf_model.predict_proba(X_val_scaled)
    rf_test_proba = rf_model.predict_proba(X_test_scaled)

    # Align lengths (some images may be skipped)
    min_val = min(len(rf_val_proba), len(cnn_val_proba), len(y_val))
    min_test = min(len(rf_test_proba), len(cnn_test_proba), len(y_test))

    rf_val_proba, cnn_val_proba, y_val = rf_val_proba[:min_val], cnn_val_proba[:min_val], y_val[:min_val]
    rf_test_proba, cnn_test_proba, y_test = rf_test_proba[:min_test], cnn_test_proba[:min_test], y_test[:min_test]

    # --- Variant 1: CV features only (simple threshold baseline) ---
    print("\nVariant 1: CV features only (threshold baseline)...")
    # Use laplacian_variance and mean_brightness thresholds for 3-class rule
    cv_val_preds = []
    for feat_vec in X_val:
        lap = feat_vec[0]  # laplacian_variance
        brightness = feat_vec[4]  # mean_brightness
        extreme = feat_vec[24]  # extreme_pixel_ratio
        if extreme > 0.15:
            cv_val_preds.append(2)  # DEFECTIVE
        elif lap < 30 or brightness < 40 or brightness > 210:
            cv_val_preds.append(1)  # DEGRADED
        else:
            cv_val_preds.append(0)  # ACCEPTABLE

    cv_test_preds = []
    for feat_vec in X_test:
        lap = feat_vec[0]
        brightness = feat_vec[4]
        extreme = feat_vec[24]
        if extreme > 0.15:
            cv_test_preds.append(2)
        elif lap < 30 or brightness < 40 or brightness > 210:
            cv_test_preds.append(1)
        else:
            cv_test_preds.append(0)

    cv_only_val = {
        "accuracy": float(accuracy_score(y_val, cv_val_preds)),
        "f1_macro": float(f1_score(y_val, cv_val_preds, average="macro")),
        "roc_auc": None,
    }
    cv_only_test = {
        "accuracy": float(accuracy_score(y_test, cv_test_preds)),
        "f1_macro": float(f1_score(y_test, cv_test_preds, average="macro")),
        "roc_auc": None,
    }

    # --- Variant 2: RF only ---
    print("Variant 2: Random Forest only...")
    rf_only_val = metrics_from_proba(y_val, rf_val_proba)
    rf_only_test = metrics_from_proba(y_test, rf_test_proba)

    # --- Variant 3: CNN only ---
    print("Variant 3: CNN only...")
    cnn_only_val = metrics_from_proba(y_val, cnn_val_proba)
    cnn_only_test = metrics_from_proba(y_test, cnn_test_proba)

    # --- Tune fusion weights on VAL set ---
    print("\nTuning hybrid fusion weights on validation set...")
    best_weights = tune_fusion_weights(rf_val_proba, cnn_val_proba, y_val)

    # Save tuned weights
    with open(artifacts_dir / "fusion_weights.json", "w") as f:
        json.dump(best_weights, f, indent=2)

    # --- Variant 4: Hybrid (tuned weights) ---
    print("Variant 4: Hybrid fusion...")
    fused_val = best_weights["rf"] * rf_val_proba + best_weights["cnn"] * cnn_val_proba
    fused_test = best_weights["rf"] * rf_test_proba + best_weights["cnn"] * cnn_test_proba
    hybrid_val = metrics_from_proba(y_val, fused_val)
    hybrid_test = metrics_from_proba(y_test, fused_test)

    # --- Compile results ---
    ablation_results = {
        "description": "Ablation study comparing CV-only, RF, CNN, and Hybrid models",
        "fusion_weights_tuned_on": "validation set (grid search over RF weight 0.1-0.9)",
        "best_fusion_weights": best_weights,
        "variants": {
            "cv_features_only": {
                "description": "Classical CV thresholds, no learned model",
                "val": cv_only_val,
                "test": cv_only_test,
            },
            "random_forest": {
                "description": "RF trained on engineered CV features",
                "val": rf_only_val,
                "test": rf_only_test,
            },
            "cnn_only": {
                "description": "Lightweight CNN (PyTorch) with Grad-CAM",
                "val": cnn_only_val,
                "test": cnn_only_test,
            },
            "hybrid_fusion": {
                "description": f"Weighted fusion: RF={best_weights['rf']}, CNN={best_weights['cnn']}",
                "val": hybrid_val,
                "test": hybrid_test,
            },
        },
    }

    # Print summary table
    print("\n" + "=" * 70)
    print("ABLATION STUDY RESULTS (TEST SET)")
    print("=" * 70)
    print(f"{'Variant':<25} {'Accuracy':>10} {'F1 Macro':>10} {'ROC-AUC':>10}")
    print("-" * 70)
    for name, data in ablation_results["variants"].items():
        test = data["test"]
        auc = f"{test['roc_auc']:.4f}" if test["roc_auc"] else "  N/A  "
        print(f"{name:<25} {test['accuracy']:>10.4f} {test['f1_macro']:>10.4f} {auc:>10}")
    print("=" * 70)

    # Save
    output_path = artifacts_dir / "ablation_study.json"
    with open(output_path, "w") as f:
        json.dump(ablation_results, f, indent=2)
    print(f"\nAblation study saved to {output_path}")

    return ablation_results


def main() -> None:
    """Main ablation study entry point."""
    base_dir = Path(__file__).parent.parent.parent
    artifacts_dir = base_dir / "artifacts"
    data_dir = base_dir / "data" / "dataset"

    run_ablation_study(artifacts_dir, data_dir)


if __name__ == "__main__":
    main()
