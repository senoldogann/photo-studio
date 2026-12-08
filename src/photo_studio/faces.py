"""Face restoration: YuNet detection, FFHQ alignment, GFPGAN v1.4, feathered paste-back."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from numpy.typing import NDArray
from spandrel import ImageModelDescriptor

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


@torch.inference_mode()
def restore_face(model: ImageModelDescriptor[torch.nn.Module], face: Image) -> Image:
    """GFPGAN works in RGB [-1, 1]. Spandrel's descriptor call clamps to [0, 1], which would cut
    off the dark half of the range (washed-out faces), so the raw network is invoked."""
    rgb = face[:, :, ::-1].astype(np.float32) / 127.5 - 1.0
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(model.device)
    raw: torch.Tensor = model.model(tensor, return_rgb=False)[0]
    output: FloatImage = raw.clamp(-1, 1).squeeze(0).permute(1, 2, 0).cpu().numpy()
    restored = np.clip((output + 1.0) * 127.5 + 0.5, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(restored[:, :, ::-1])


def feather_mask() -> FloatImage:
    """Elliptical soft mask: covers the face, fades out before the square crop edges."""
    mask = np.zeros((FACE_SIZE, FACE_SIZE), dtype=np.float32)
    center = (FACE_SIZE // 2, int(FACE_SIZE * 0.55))
    axes = (int(FACE_SIZE * 0.40), int(FACE_SIZE * 0.45))
    _ = cv2.ellipse(mask, center, axes, 0, 0, 360, 1.0, -1)
    return as_float(cv2.GaussianBlur(mask, (0, 0), sigmaX=FACE_SIZE / 20))


def paste_face(target: Image, face: Image, to_face: Affine, strength: float) -> Image:
    height, width = target.shape[:2]
    to_target = cv2.invertAffineTransform(to_face)
    warped = cv2.warpAffine(
        face, to_target, (width, height), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE
    ).astype(np.float32)
    alpha = cv2.warpAffine(feather_mask(), to_target, (width, height))[:, :, None] * strength
    blended = target.astype(np.float32) * (1.0 - alpha) + warped * alpha
    return np.clip(blended + 0.5, 0, 255).astype(np.uint8)


def restore_faces(
    model: ImageModelDescriptor[torch.nn.Module],
    detector: FaceDetector,
    source: Image,
    target: Image,
    strength: float,
) -> tuple[Image, int]:
    """Restore faces detected in `source` and paste them into `target` (any scale of source)."""
    scale = target.shape[1] / source.shape[1]
    result = target
    found = detector.landmarks(source)
    for landmarks in found:
        to_face = alignment_matrix(landmarks)
        crop = cv2.warpAffine(
            source, to_face, (FACE_SIZE, FACE_SIZE), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT101
        )
        restored = restore_face(model, as_image(crop))
        target_to_face = to_face @ np.diag([1.0 / scale, 1.0 / scale, 1.0])
        result = paste_face(result, restored, target_to_face, strength)
    return result, len(found)
