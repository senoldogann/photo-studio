"""Per-region strength maps from BiSeNet face parsing.

Where SeedVR2 invents texture differs by region: smooth skin gets pores and spots, while eyes, lips
and teeth gain real sharpness. A parsing map of the aligned face decides how strongly the detail
clamp applies at each pixel, replacing a hand-drawn face oval and extending it to the neck and ears.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from numpy.typing import NDArray

from photo_studio.bisenet import BiSeNet
from photo_studio.faces import FaceDetector, crop_face, warp_to_target
from photo_studio.imaging import FloatImage, Image, as_float

Labels = NDArray[np.uint8]  # H x W CelebAMask-HQ class ids

NUM_CLASSES = 19
IMAGENET_MEAN: NDArray[np.float32] = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD: NDArray[np.float32] = np.array([0.229, 0.224, 0.225], dtype=np.float32)
# CelebAMask-HQ ids: 1 skin, 7/8 ears, 10 nose, 14 neck, 17 hair; 2/3 brows, 4/5 eyes, 11 mouth, 12/13 lips.
CLAMP_WEIGHTS: dict[int, float] = {1: 1.0, 7: 1.0, 8: 1.0, 10: 1.0, 14: 1.0, 17: 0.5}
FEATURE_CLASSES = (2, 3, 4, 5, 11, 12, 13)  # never clamped: their generated detail is real sharpening
EDGE_SOFTNESS = 3.0  # Gaussian sigma (aligned-face px) feathering region borders


@dataclass(frozen=True)
class RegionSettings:
    clamp_weights: dict[int, float]  # class id -> clamp strength in [0, 1]
    feature_classes: tuple[int, ...]  # class ids carved out of the clamp map
    edge_softness: float


FACE_REGIONS = RegionSettings(clamp_weights=CLAMP_WEIGHTS, feature_classes=FEATURE_CLASSES, edge_softness=EDGE_SOFTNESS)


class FaceParser:
    """Adapter owning the BiSeNet weights on a torch device."""

    def __init__(self, weight_path: Path, device: torch.device) -> None:
        network = BiSeNet(NUM_CLASSES)
        _ = network.load_state_dict(torch.load(weight_path, map_location="cpu", weights_only=True))
        self._network = network.eval().to(device)
        self._device = device

    @torch.inference_mode()
    def labels(self, face: Image) -> Labels:
        rgb = (face[:, :, ::-1].astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        tensor = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).unsqueeze(0).to(self._device)
        logits: torch.Tensor = self._network(tensor)
        return logits.argmax(dim=1)[0].to(torch.uint8).cpu().numpy()


def soften(mask: FloatImage, sigma: float) -> FloatImage:
    return as_float(cv2.GaussianBlur(mask, (0, 0), sigmaX=sigma))


def clamp_strength(labels: Labels, settings: RegionSettings) -> FloatImage:
    """Per-pixel clamp strength in aligned-face coordinates, with facial features carved out softly."""
    strength = np.zeros(labels.shape, dtype=np.float32)
    for class_id, weight in settings.clamp_weights.items():
        strength[labels == class_id] = weight
    features = np.isin(labels, settings.feature_classes).astype(np.float32)
    keep = np.float32(1.0) - soften(features, settings.edge_softness)
    return (soften(strength, settings.edge_softness) * keep).astype(np.float32)


def clamp_alpha(
    parser: FaceParser, detector: FaceDetector, source: Image, target_shape: tuple[int, int], settings: RegionSettings
) -> FloatImage:
    """Clamp strength for every face of `source`, warped onto a `target_shape` (H, W) scaled canvas."""
    alpha = np.zeros(target_shape, dtype=np.float32)
    for landmarks in detector.landmarks(source):
        strength = clamp_strength(parser.labels(crop_face(source, landmarks)), settings)
        alpha = np.maximum(alpha, warp_to_target(strength, landmarks, source.shape[1], target_shape))
    return alpha
