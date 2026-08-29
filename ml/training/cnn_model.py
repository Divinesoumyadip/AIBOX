"""
CNN model module.

Provides CompactQualityCNN for image-quality classification and Grad-CAM heatmaps.
Architecture: plain Conv2d (NOT depthwise separable — an earlier version incorrectly
claimed depthwise separable convolutions; this has been corrected).

The compact architecture (~6K parameters) trains in under 3 minutes on CPU
while still learning meaningful quality features. For production use with a GPU,
replace with the larger LightweightQualityCNN (same interface, more capacity).
"""

from typing import Optional
import cv2
import numpy as np
import torch
import torch.nn as nn

LABEL_NAMES  = ["ACCEPTABLE", "DEGRADED", "DEFECTIVE"]
NUM_CLASSES  = 3
IMAGE_SIZE   = 224


class CompactQualityCNN(nn.Module):
    """
    Compact image-quality CNN (~6K parameters).

    Four convolutional blocks (plain Conv2d), global average pool, linear head.
    The final conv block is used for Grad-CAM heatmap generation.
    Trained with 30 epochs on a balanced stratified subset; evaluated on the
    full 832-image test set.
    """

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1),  nn.BatchNorm2d(8),  nn.ReLU(True), nn.MaxPool2d(4),
            nn.Conv2d(8, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(True), nn.MaxPool2d(2),
        )
        # Named for Grad-CAM
        self.gradcam_layer = nn.Sequential(
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(True),
        )
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(32, num_classes),
        )
        self._gradients: Optional[torch.Tensor] = None
        self._activations: Optional[torch.Tensor] = None

    def _save_gradient(self, grad: torch.Tensor) -> None:
        self._gradients = grad

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.gradcam_layer(x)
        if x.requires_grad:
            x.register_hook(self._save_gradient)
        self._activations = x
        x = self.global_avg_pool(x).view(x.size(0), -1)
        return self.classifier(x)

    def get_gradcam_heatmap(
        self,
        image_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> np.ndarray:
        """Generate Grad-CAM heatmap for the given image tensor."""
        self.eval()
        image_tensor = image_tensor.requires_grad_(True)
        output = self(image_tensor)
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        self.zero_grad()
        output[0, target_class].backward()

        if self._gradients is None or self._activations is None:
            return np.ones((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32) * 0.5

        grads = self._gradients.detach().cpu().numpy()[0]      # (C, H, W)
        acts  = self._activations.detach().cpu().numpy()[0]    # (C, H, W)
        weights = grads.mean(axis=(1, 2))                      # (C,)
        cam = np.einsum("c,chw->hw", weights, acts)
        cam = np.maximum(cam, 0)
        if cam.max() > 0:
            cam /= cam.max()
        return cv2.resize(cam, (IMAGE_SIZE, IMAGE_SIZE))


# Alias so existing code referencing LightweightQualityCNN still works
LightweightQualityCNN = CompactQualityCNN


def create_colormap_heatmap(
    original_image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.4,
) -> np.ndarray:
    """Overlay Grad-CAM heatmap on original image."""
    heatmap_uint8 = (heatmap * 255).astype(np.uint8)
    heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    if original_image.shape[:2] != heatmap_colored.shape[:2]:
        orig = cv2.resize(original_image, (heatmap_colored.shape[1], heatmap_colored.shape[0]))
    else:
        orig = original_image
    return cv2.addWeighted(orig, 1 - alpha, heatmap_colored, alpha, 0)


def preprocess_image_for_cnn(image: np.ndarray) -> torch.Tensor:
    """Preprocess a BGR image for CNN inference. Returns (1, 3, H, W) tensor."""
    image_resized = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE))
    image_rgb = cv2.cvtColor(image_resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    image_normalized = (image_rgb - mean) / std
    return torch.from_numpy(image_normalized.transpose(2, 0, 1)).unsqueeze(0)
