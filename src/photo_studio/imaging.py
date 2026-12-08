"""Pure image helpers: codecs, tiling geometry, feathered blending, resizing."""

from dataclasses import dataclass

import cv2
import numpy as np
from cv2.typing import MatLike
from numpy.typing import NDArray

Image = NDArray[np.uint8]  # H x W x 3, BGR
Mask = NDArray[np.uint8]  # H x W, 0 or 255
FloatImage = NDArray[np.float32]


def as_image(mat: MatLike) -> Image:
    """Narrow an OpenCV result to a uint8 image (OpenCV stubs return the untyped MatLike)."""
    return np.asarray(mat, dtype=np.uint8)


def as_float(mat: MatLike) -> FloatImage:
    return np.asarray(mat, dtype=np.float32)


def swap_rgb_bgr(image: NDArray[np.generic]) -> NDArray[np.generic]:
    return np.ascontiguousarray(image[:, :, ::-1])


@dataclass(frozen=True)
class Tiling:
    size: int
    overlap: int


@dataclass(frozen=True)
class Box:
    x: int
    y: int
    width: int
    height: int


def decode_image(data: bytes) -> Image:
    buffer = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not decode image ({len(data)} bytes)")
    return as_image(image)


def decode_mask(data: bytes) -> Mask:
    """Any non-transparent / non-black pixel counts as masked."""
    buffer = np.frombuffer(data, dtype=np.uint8)
    raw = cv2.imdecode(buffer, cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError(f"Could not decode mask ({len(data)} bytes)")
    channel = (
        raw[:, :, 3]
        if raw.ndim == 3 and raw.shape[2] == 4
        else cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
        if raw.ndim == 3
        else raw
    )
    return np.where(channel > 0, 255, 0).astype(np.uint8)


def encode_png(image: Image) -> bytes:
    ok, buffer = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise ValueError(f"PNG encoding failed for image shape={image.shape}")
    return buffer.tobytes()


def encode_jpeg(image: Image, quality: int) -> bytes:
    ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError(f"JPEG encoding failed for image shape={image.shape}")
    return buffer.tobytes()


def resize_to(image: Image, width: int, height: int) -> Image:
    if (image.shape[1], image.shape[0]) == (width, height):
        return image
    shrinking = width < image.shape[1]
    interpolation = cv2.INTER_AREA if shrinking else cv2.INTER_LANCZOS4
    return as_image(cv2.resize(image, (width, height), interpolation=interpolation))


def fit_within(image: Image, max_side: int) -> Image:
    height, width = image.shape[:2]
    ratio = min(1.0, max_side / max(height, width))
    return resize_to(image, round(width * ratio), round(height * ratio))


def tile_starts(length: int, tiling: Tiling) -> list[int]:
    """Offsets covering [0, length) with overlapping tiles; the last tile is flush with the edge."""
    if length <= tiling.size:
        return [0]
    step = tiling.size - tiling.overlap
    return [*range(0, length - tiling.size, step), length - tiling.size]


def blend_ramp(length: int, overlap: int, at_start: bool, at_end: bool) -> FloatImage:
    """1-D weights fading over the overlap so tile seams disappear."""
    ramp = np.ones(length, dtype=np.float32)
    fade = np.linspace(0.0, 1.0, overlap + 2, dtype=np.float32)[1:-1]
    if not at_start:
        ramp[:overlap] = fade
    if not at_end:
        ramp[-overlap:] = fade[::-1]
    return ramp


def mask_bounds(mask: Mask, padding: int) -> Box:
    """Bounding box of the masked area, grown by `padding` and clipped to the image."""
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        raise ValueError("Mask is empty: paint over the area to remove first")
    height, width = mask.shape
    x0, y0 = max(0, int(xs.min()) - padding), max(0, int(ys.min()) - padding)
    x1, y1 = min(width, int(xs.max()) + 1 + padding), min(height, int(ys.max()) + 1 + padding)
    return Box(x=x0, y=y0, width=x1 - x0, height=y1 - y0)


def to_float(image: Image) -> FloatImage:
    return image.astype(np.float32) / 255.0


def to_uint8(image: FloatImage) -> Image:
    return np.clip(image * 255.0 + 0.5, 0, 255).astype(np.uint8)
