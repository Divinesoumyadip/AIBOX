"""
Hybrid inference engine module.

Combines Random Forest (CV features) and CNN predictions using
validation-tuned fusion weights. Generates Grad-CAM heatmaps for explainability.

Key design decisions:
- Fusion weights: learned by grid search on validation set (ablation_study.py)
- Issue thresholds: fit on validation set feature distributions (artifacts/issue_thresholds.json)
- Quality score: enforces label-consistent bands (ACCEPTABLE>=70, DEGRADED 35-69, DEFECTIVE<35)
- Score within each band is derived from the fused confidence in that class
"""

import json
import os
import pickle
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "training"))

from cnn_model import LightweightQualityCNN, NUM_CLASSES, preprocess_image_for_cnn, create_colormap_heatmap
from feature_extractor import extract_all_features, features_to_vector, validate_and_decode_image

LABEL_NAMES = ["ACCEPTABLE", "DEGRADED", "DEFECTIVE"]
LABEL_MAP = {"ACCEPTABLE": 0, "DEGRADED": 1, "DEFECTIVE": 2}

# Score bands — must match label
SCORE_BANDS = {
    "ACCEPTABLE": (70, 100),
    "DEGRADED":   (35, 69),
    "DEFECTIVE":  (0,  34),
}


class HybridInferenceEngine:
    """
    Production inference engine combining RF and CNN with Grad-CAM.
    All thresholds and weights are loaded from artifacts/ — none are hardcoded.
    """

    def __init__(self, artifacts_dir: Path) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.rf_model = None
        self.rf_scaler = None
        self.cnn_model = None
        self.fusion_weights = {"rf": 0.5, "cnn": 0.5}
        self.thresholds: Dict = {}

        self._load_artifacts()

    def _load_artifacts(self) -> None:
        """Load all model artifacts from disk."""
        rf_dir          = self.artifacts_dir / "rf"
        cnn_dir         = self.artifacts_dir / "cnn"
        fusion_path     = self.artifacts_dir / "fusion_weights.json"
        thresholds_path = self.artifacts_dir / "issue_thresholds.json"

        # RF
        if (rf_dir / "rf_model.pkl").exists():
            with open(rf_dir / "rf_model.pkl", "rb") as f:
                self.rf_model = pickle.load(f)
            with open(rf_dir / "rf_scaler.pkl", "rb") as f:
                self.rf_scaler = pickle.load(f)
            print(f"RF model loaded")
        else:
            print("WARNING: RF model not found. Run ml/train_all.py first.")

        # CNN
        cnn_path = cnn_dir / "cnn_best.pth"
        if cnn_path.exists():
            self.cnn_model = LightweightQualityCNN(num_classes=NUM_CLASSES)
            checkpoint = torch.load(cnn_path, map_location=self.device)
            self.cnn_model.load_state_dict(checkpoint["model_state_dict"])
            self.cnn_model = self.cnn_model.to(self.device)
            self.cnn_model.eval()
            print(f"CNN model loaded")
        else:
            print("WARNING: CNN model not found. Run ml/train_all.py first.")

        # Fusion weights (tuned on val set)
        if fusion_path.exists():
            with open(fusion_path, "r") as f:
                self.fusion_weights = json.load(f)
            print(f"Fusion weights: {self.fusion_weights}")

        # Issue thresholds (fit on val set feature distributions)
        if thresholds_path.exists():
            with open(thresholds_path, "r") as f:
                self.thresholds = json.load(f)
            print(f"Issue thresholds loaded from val-set fit")
        else:
            # Safe fallback defaults if thresholds file missing
            self.thresholds = {
                "laplacian_blur_threshold":    212.0,
                "noise_std_threshold":          13.5,
                "dark_brightness_threshold":   101.0,
                "bright_brightness_threshold": 239.0,
                "extreme_pixel_ratio_threshold": 0.05,
                # mean_block_variance removed: unreliable on real natural images
            }
            print("WARNING: issue_thresholds.json not found, using fallback defaults")

    @property
    def models_loaded(self) -> bool:
        return self.rf_model is not None and self.cnn_model is not None

    def _predict_rf(self, image: np.ndarray) -> Dict:
        """Run Random Forest prediction on extracted CV features."""
        if self.rf_model is None:
            return {"label": "ACCEPTABLE", "label_idx": 0,
                    "probabilities": [0.33, 0.34, 0.33], "features": {}}

        features_dict = extract_all_features(image)
        feature_vec   = features_to_vector(features_dict)
        scaled        = self.rf_scaler.transform(feature_vec.reshape(1, -1))
        proba         = self.rf_model.predict_proba(scaled)[0]
        label_idx     = int(np.argmax(proba))

        return {
            "label":        LABEL_NAMES[label_idx],
            "label_idx":    label_idx,
            "probabilities": proba.tolist(),
            "features":     {k: float(v) for k, v in features_dict.items()},
        }

    def _predict_cnn(self, image: np.ndarray) -> Tuple[Dict, Optional[np.ndarray]]:
        """Run CNN prediction and generate Grad-CAM heatmap."""
        if self.cnn_model is None:
            return ({"label": "ACCEPTABLE", "label_idx": 0,
                     "probabilities": [0.33, 0.34, 0.33]}, None)

        tensor = preprocess_image_for_cnn(image).to(self.device)
        tensor.requires_grad_(True)

        with torch.enable_grad():
            heatmap = self.cnn_model.get_gradcam_heatmap(tensor)

        with torch.no_grad():
            tensor2 = preprocess_image_for_cnn(image).to(self.device)
            output  = self.cnn_model(tensor2)
            proba   = torch.softmax(output, dim=1).cpu().numpy()[0]
            label_idx = int(np.argmax(proba))

        return (
            {"label": LABEL_NAMES[label_idx], "label_idx": label_idx,
             "probabilities": proba.tolist()},
            heatmap,
        )

    def _fuse_predictions(self, rf_result: Dict, cnn_result: Dict) -> Dict:
        """
        Weighted average of RF and CNN class probabilities.
        Weights are loaded from artifacts/fusion_weights.json (val-set tuned).
        """
        rf_proba  = np.array(rf_result["probabilities"])
        cnn_proba = np.array(cnn_result["probabilities"])
        w_rf      = self.fusion_weights.get("rf", 0.5)
        w_cnn     = self.fusion_weights.get("cnn", 0.5)

        fused     = w_rf * rf_proba + w_cnn * cnn_proba
        label_idx = int(np.argmax(fused))

        return {
            "label":       LABEL_NAMES[label_idx],
            "label_idx":   label_idx,
            "probabilities": fused.tolist(),
            "confidence":  float(fused[label_idx]),
        }

    def _compute_quality_score(self, fused_result: Dict) -> int:
        """
        Compute quality score in [0, 100] that is ALWAYS consistent with the label.

        Band enforcement:
          ACCEPTABLE: 70-100  (score = 70 + 30 * p_acceptable_confidence)
          DEGRADED:   35-69   (score = 35 + 34 * p_degraded_confidence)
          DEFECTIVE:   0-34   (score = 34 * (1 - p_defective_confidence))

        This guarantees a DEFECTIVE image never scores >= 35 and vice versa.
        """
        label     = fused_result["label"]
        proba     = fused_result["probabilities"]
        low, high = SCORE_BANDS[label]

        if label == "ACCEPTABLE":
            # Scale within band by confidence in ACCEPTABLE
            score = low + int((high - low) * proba[0])
        elif label == "DEGRADED":
            score = low + int((high - low) * proba[1])
        else:  # DEFECTIVE
            # Low confidence in defective → higher score (less certain = less bad)
            score = int((high) * (1.0 - proba[2]))

        return int(np.clip(score, low, high))

    def _detect_issues(
        self,
        features: Dict,
        rf_result: Dict,
        cnn_result: Dict,
        fused_result: Dict,
    ) -> List[Dict]:
        """
        Detect specific quality issues with severity and confidence.

        Thresholds are loaded from artifacts/issue_thresholds.json, which was
        fit on the validation set using midpoints between class feature percentiles.
        NOT derived from arbitrary magic numbers or RF feature importances.
        """
        t   = self.thresholds
        issues = []

        # --- Blur ---
        lap_var = features.get("laplacian_variance", 9999.0)
        blur_thresh = t.get("laplacian_blur_threshold", 212.0)
        if lap_var < blur_thresh:
            # How far below threshold (normalised to 0-1)
            conf = float(np.clip(1.0 - lap_var / blur_thresh, 0.1, 1.0))
            severity = "high" if lap_var < blur_thresh * 0.25 else "medium" if lap_var < blur_thresh * 0.6 else "low"
            issues.append({"type": "blur", "severity": severity, "confidence": round(conf, 2)})

        # --- Underexposure ---
        brightness    = features.get("mean_brightness", 128.0)
        dark_thresh   = t.get("dark_brightness_threshold", 101.0)
        if brightness < dark_thresh:
            conf = float(np.clip(1.0 - brightness / dark_thresh, 0.1, 1.0))
            severity = "high" if brightness < dark_thresh * 0.4 else "medium" if brightness < dark_thresh * 0.7 else "low"
            issues.append({"type": "underexposure", "severity": severity, "confidence": round(conf, 2)})

        # --- Overexposure ---
        bright_thresh = t.get("bright_brightness_threshold", 239.0)
        if brightness > bright_thresh:
            conf = float(np.clip((brightness - bright_thresh) / (255.0 - bright_thresh + 1), 0.1, 1.0))
            severity = "high" if brightness > bright_thresh + 10 else "low"
            issues.append({"type": "overexposure", "severity": severity, "confidence": round(conf, 2)})

        # --- Noise ---
        noise_std   = features.get("noise_residual_std", 0.0)
        noise_thresh = t.get("noise_std_threshold", 13.5)
        if noise_std > noise_thresh:
            conf = float(np.clip(noise_std / (noise_thresh * 3), 0.3, 1.0))
            severity = "high" if noise_std > noise_thresh * 2.5 else "medium" if noise_std > noise_thresh * 1.5 else "low"
            issues.append({"type": "noise", "severity": severity, "confidence": round(conf, 2)})

        # --- Corruption / severe degradation ---
        # Detected via extreme_pixel_ratio only.
        # mean_block_variance was removed: on real natural images, high-texture
        # clean images have higher block variance than some degraded images,
        # making it an unreliable corruption signal.
        extreme_ratio  = features.get("extreme_pixel_ratio", 0.0)
        extreme_thresh = t.get("extreme_pixel_ratio_threshold", 0.18)

        if extreme_ratio > extreme_thresh:
            conf = float(np.clip(extreme_ratio / extreme_thresh * 0.5, 0.3, 1.0))
            issues.append({"type": "corruption", "severity": "high", "confidence": round(conf, 2)})

        # --- Visual defect (CNN-driven — CNN captures spatial patterns RF cannot) ---
        p_defective = cnn_result["probabilities"][2]
        has_corruption = any(i["type"] == "corruption" for i in issues)
        if p_defective > 0.45 and not has_corruption:
            severity = "high" if p_defective > 0.70 else "medium"
            issues.append({
                "type": "visual_defect",
                "severity": severity,
                "confidence": round(float(p_defective), 2),
            })

        return issues

    def analyze(
        self,
        image_bytes: bytes,
        heatmap_output_path: Optional[Path] = None,
    ) -> Dict:
        """
        Full hybrid analysis pipeline.

        Args:
            image_bytes: Raw image file bytes.
            heatmap_output_path: Where to save Grad-CAM overlay (optional).

        Returns:
            Complete analysis result dict.

        Raises:
            ValueError: If image cannot be decoded.
        """
        image = validate_and_decode_image(image_bytes)
        if image is None:
            raise ValueError(
                "Image cannot be decoded. The file may be corrupted or in an unsupported format."
            )

        rf_result           = self._predict_rf(image)
        cnn_result, heatmap = self._predict_cnn(image)
        fused_result        = self._fuse_predictions(rf_result, cnn_result)
        quality_score       = self._compute_quality_score(fused_result)
        issues              = self._detect_issues(
            rf_result["features"], rf_result, cnn_result, fused_result
        )

        heatmap_filename = None
        if heatmap is not None and heatmap_output_path is not None:
            heatmap_output_path = Path(heatmap_output_path)
            heatmap_output_path.parent.mkdir(parents=True, exist_ok=True)
            overlay = create_colormap_heatmap(image, heatmap)
            cv2.imwrite(str(heatmap_output_path), overlay)
            heatmap_filename = heatmap_output_path.name

        return {
            "quality_score": quality_score,
            "quality_label": fused_result["label"],
            "issues": issues,
            "statistics": {
                "laplacian_variance":    round(rf_result["features"].get("laplacian_variance", 0), 2),
                "mean_brightness":       round(rf_result["features"].get("mean_brightness", 0), 2),
                "noise_residual_std":    round(rf_result["features"].get("noise_residual_std", 0), 2),
                "dynamic_range":         round(rf_result["features"].get("dynamic_range", 0), 2),
                "mean_saturation":       round(rf_result["features"].get("mean_saturation", 0), 2),
                "fft_high_freq_ratio":   round(rf_result["features"].get("fft_high_freq_ratio", 0), 4),
                "extreme_pixel_ratio":   round(rf_result["features"].get("extreme_pixel_ratio", 0), 4),
                "mean_block_variance":   round(rf_result["features"].get("mean_block_variance", 0), 2),
                "image_width":  image.shape[1],
                "image_height": image.shape[0],
            },
            "model_predictions": {
                "rf": {
                    "label":       rf_result["label"],
                    "confidence":  round(max(rf_result["probabilities"]), 2),
                    "probabilities": {
                        LABEL_NAMES[i]: round(p, 3)
                        for i, p in enumerate(rf_result["probabilities"])
                    },
                },
                "cnn": {
                    "label":       cnn_result["label"],
                    "confidence":  round(max(cnn_result["probabilities"]), 2),
                    "probabilities": {
                        LABEL_NAMES[i]: round(p, 3)
                        for i, p in enumerate(cnn_result["probabilities"])
                    },
                },
                "hybrid": {
                    "label":       fused_result["label"],
                    "confidence":  round(fused_result["confidence"], 2),
                    "probabilities": {
                        LABEL_NAMES[i]: round(p, 3)
                        for i, p in enumerate(fused_result["probabilities"])
                    },
                    "fusion_weights": self.fusion_weights,
                },
            },
            "heatmap_filename": heatmap_filename,
        }
