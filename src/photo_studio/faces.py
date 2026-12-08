"""Face geometry: YuNet detection, FFHQ alignment, aligned crops and warping masks back."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from photo_studio.imaging import FloatImage, Image, as_float, as_image

Landmarks = NDArray[np.float32]  # (5, 2): eye L, eye R, nose, mouth L, mouth R in image left/right order
Affine = NDArray[np.float64]  # (2, 3)

FACE_SIZE = 512
FFHQ_TEMPLATE: NDArray[np.float32] = np.array(
    [
        [192.98138, 239.94708],
        [318.90277, 240.1936],
        [256.63416, 314.01935],
        [201.26117, 371.41043],
        [313.08905, 371.15118],
    ],
    dtype=np.float32,
)
DETECTION_MAX_SIDE = 1600
MIN_DETECTION_SCORE = 0.8


@dataclass(frozen=True)
class FaceDetector:
    """Thin adapter over OpenCV's YuNet ONNX model."""

    model_path: Path

    def landmarks(self, image: Image) -> list[Landmarks]:
        height, width = image.shape[:2]
        ratio = min(1.0, DETECTION_MAX_SIDE / max(height, width))
        small = cv2.resize(image, (round(width * ratio), round(height * ratio)), interpolation=cv2.INTER_AREA)
        detector = cv2.FaceDetectorYN.create(
            str(self.model_path), "", (small.shape[1], small.shape[0]), MIN_DETECTION_SCORE
        )
        _, faces = detector.detect(small)
        if faces is None:  # pyright: ignore[reportUnnecessaryComparison] -- stubs omit None; returned when no face
            return []
        return [(face[4:14].reshape(5, 2) / ratio).astype(np.float32) for face in faces]


def alignment_matrix(landmarks: Landmarks) -> Affine:
    matrix, _ = cv2.estimateAffinePartial2D(landmarks, FFHQ_TEMPLATE, method=cv2.LMEDS)
    if matrix is None:  # pyright: ignore[reportUnnecessaryComparison] -- stubs omit None; returned on degenerate input
        raise ValueError(f"Could not estimate face alignment for landmarks={landmarks.tolist()}")
    return np.asarray(matrix, dtype=np.float64)


def crop_face(source: Image, landmarks: Landmarks) -> Image:
    """FACE_SIZE x FACE_SIZE FFHQ-aligned crop of one face."""
    crop = cv2.warpAffine(
        source,
        alignment_matrix(landmarks),
        (FACE_SIZE, FACE_SIZE),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT101,
    )
    return as_image(crop)


def warp_to_target(
    mask: FloatImage, landmarks: Landmarks, source_width: int, target_shape: tuple[int, int]
) -> FloatImage:
    """Warp `mask` (aligned-face coordinates) back onto a `target_shape` (H, W) scaled copy of the source."""
    height, width = target_shape
    scale = width / source_width
    target_to_face = alignment_matrix(landmarks) @ np.diag([1.0 / scale, 1.0 / scale, 1.0])
    return as_float(cv2.warpAffine(mask, cv2.invertAffineTransform(target_to_face), (width, height)))
