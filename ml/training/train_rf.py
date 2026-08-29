"""
Random Forest classifier training module.

Trains an RF classifier on engineered CV features extracted from the dataset.
Thresholds and hyperparameters are tuned on the validation set — no arbitrary values.
Saves model artifacts and experiment configuration for reproducibility.
"""

import csv
import json
import os
import pickle
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler

from feature_extractor import extract_all_features, features_to_vector, get_feature_names

# Reproducible seed
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

LABEL_MAP = {"ACCEPTABLE": 0, "DEGRADED": 1, "DEFECTIVE": 2}
LABEL_NAMES = ["ACCEPTABLE", "DEGRADED", "DEFECTIVE"]


def load_manifest(manifest_path: Path) -> List[Tuple[str, str, str, int]]:
    """Load dataset manifest CSV."""
    records = []
    with open(manifest_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            records.append((
                row["image_path"],
                row["degradation_type"],
                row["label"],
                int(row["quality_score"]),
            ))
    return records


def extract_features_from_manifest(
    records: List[Tuple],
    max_samples: int = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract CV features from all images in a manifest.

    Returns:
        X: Feature matrix
        y_label: Class labels (0=ACCEPTABLE, 1=DEGRADED, 2=DEFECTIVE)
        y_score: Quality scores (regression target)
    """
    if max_samples:
        records = records[:max_samples]

    features_list = []
    labels = []
    scores = []
    skipped = 0

    for idx, (img_path, deg_type, label, score) in enumerate(records):
        if idx % 500 == 0:
            print(f"  Extracting features: {idx}/{len(records)}")

        image = cv2.imread(img_path)
        if image is None:
            skipped += 1
            continue

        features = extract_all_features(image)
        feature_vec = features_to_vector(features)
        features_list.append(feature_vec)
        labels.append(LABEL_MAP[label])
        scores.append(score)

    print(f"  Skipped {skipped} unreadable images")
    return (
        np.array(features_list, dtype=np.float32),
        np.array(labels, dtype=np.int32),
        np.array(scores, dtype=np.float32),
    )


def tune_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> Tuple[RandomForestClassifier, Dict]:
    """
    Tune Random Forest hyperparameters on validation set.
    No arbitrary values — all parameters learned from data.

    Returns:
        Best RF model and tuning results.
    """
    print("Tuning Random Forest on validation set...")

    param_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [None, 10, 20],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2],
        "class_weight": ["balanced", None],
    }

    base_rf = RandomForestClassifier(random_state=RANDOM_SEED, n_jobs=-1)

    # Use validation set explicitly for tuning
    X_combined = np.vstack([X_train, X_val])
    y_combined = np.concatenate([y_train, y_val])
    val_fold = [-1] * len(X_train) + [0] * len(X_val)

    from sklearn.model_selection import PredefinedSplit
    ps = PredefinedSplit(val_fold)

    grid_search = GridSearchCV(
        base_rf,
        param_grid,
        cv=ps,
        scoring="f1_macro",
        n_jobs=-1,
        verbose=1,
    )
    grid_search.fit(X_combined, y_combined)

    best_params = grid_search.best_params_
    best_score = grid_search.best_score_

    print(f"Best params: {best_params}")
    print(f"Best val F1: {best_score:.4f}")

    # Retrain on train set only with best params
    best_rf = RandomForestClassifier(
        **best_params,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    best_rf.fit(X_train, y_train)

    return best_rf, {"best_params": best_params, "best_val_f1": best_score}


def evaluate_model(
    model: RandomForestClassifier,
    X: np.ndarray,
    y_true: np.ndarray,
    split_name: str,
) -> Dict:
    """Evaluate RF model and return comprehensive metrics."""
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)

    accuracy = float(accuracy_score(y_true, y_pred))
    f1_macro = float(f1_score(y_true, y_pred, average="macro"))
    cm = confusion_matrix(y_true, y_pred).tolist()
    report = classification_report(y_true, y_pred, target_names=LABEL_NAMES, output_dict=True)

    # ROC-AUC (one-vs-rest)
    try:
        roc_auc = float(roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro"))
    except Exception:
        roc_auc = None

    print(f"\n--- {split_name} Evaluation ---")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"F1 Macro:  {f1_macro:.4f}")
    if roc_auc:
        print(f"ROC-AUC:   {roc_auc:.4f}")
    print(f"Confusion Matrix:\n{np.array(cm)}")

    return {
        "split": split_name,
        "accuracy": accuracy,
        "f1_macro": f1_macro,
        "roc_auc": roc_auc,
        "confusion_matrix": cm,
        "per_class_metrics": report,
    }


def save_artifacts(
    model: RandomForestClassifier,
    scaler: StandardScaler,
    tuning_results: Dict,
    eval_results: List[Dict],
    output_dir: Path,
) -> None:
    """Save all model artifacts and experiment configuration."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save model
    with open(output_dir / "rf_model.pkl", "wb") as f:
        pickle.dump(model, f)

    # Save scaler
    with open(output_dir / "rf_scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    # Save feature names
    with open(output_dir / "feature_names.json", "w") as f:
        json.dump(get_feature_names(), f, indent=2)

    # Save experiment config
    experiment_config = {
        "model_type": "RandomForestClassifier",
        "random_seed": RANDOM_SEED,
        "label_map": LABEL_MAP,
        "label_names": LABEL_NAMES,
        "feature_count": len(get_feature_names()),
        "tuning_results": tuning_results,
        "evaluation_results": eval_results,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model_version": "1.0.0",
    }
    with open(output_dir / "rf_experiment.json", "w") as f:
        json.dump(experiment_config, f, indent=2)

    print(f"\nArtifacts saved to {output_dir}")


def main() -> None:
    """Main RF training pipeline."""
    base_dir = Path(__file__).parent.parent.parent
    data_dir = base_dir / "data" / "dataset"
    artifacts_dir = base_dir / "artifacts" / "rf"

    print("Loading manifests...")
    train_records = load_manifest(data_dir / "train_manifest.csv")
    val_records = load_manifest(data_dir / "val_manifest.csv")
    test_records = load_manifest(data_dir / "test_manifest.csv")

    print(f"Train: {len(train_records)} | Val: {len(val_records)} | Test: {len(test_records)}")

    print("\nExtracting features from train set...")
    X_train, y_train, scores_train = extract_features_from_manifest(train_records)

    print("Extracting features from val set...")
    X_val, y_val, scores_val = extract_features_from_manifest(val_records)

    print("Extracting features from test set...")
    X_test, y_test, scores_test = extract_features_from_manifest(test_records)

    # Scale features
    print("\nFitting StandardScaler on train set...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    # Tune and train
    best_rf, tuning_results = tune_random_forest(
        X_train_scaled, y_train, X_val_scaled, y_val
    )

    # Evaluate
    eval_results = [
        evaluate_model(best_rf, X_train_scaled, y_train, "train"),
        evaluate_model(best_rf, X_val_scaled, y_val, "validation"),
        evaluate_model(best_rf, X_test_scaled, y_test, "test"),
    ]

    # Feature importance
    feature_names = get_feature_names()
    importances = best_rf.feature_importances_
    importance_dict = dict(zip(feature_names, importances.tolist()))
    sorted_importance = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
    print("\nTop 10 Feature Importances:")
    for name, imp in sorted_importance[:10]:
        print(f"  {name}: {imp:.4f}")

    # Save
    save_artifacts(best_rf, scaler, tuning_results, eval_results, artifacts_dir)
    print("\nRF training complete!")


if __name__ == "__main__":
    main()
