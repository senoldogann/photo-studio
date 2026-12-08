"""Reference-guided detail clamping: keep a generative model's sharpness only where real structure exists.

A diffusion restorer (SeedVR2) sharpens true edges but also invents texture (pores, dots, spots)
on smooth areas. A faithful but less detailed reference (the RealPLKSR upscale) shows where real
structure is. Each detail band of the generated image is clamped to a multiple of the reference's
local detail magnitude: real edges pass through at full sharpness, invented texture is flattened.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from photo_studio.imaging import FloatImage, Image, as_float, to_uint8


@dataclass(frozen=True)
class ClampSettings:
    band_sigmas: tuple[float, ...]  # Gaussian sigmas splitting fine -> coarse detail bands, in output pixels
    gain: float  # allowed generated detail as a multiple of the reference's local detail
    floor: float  # extra allowance (0-1 intensity) so faint real texture is not erased


def blur(image: FloatImage, sigma: float) -> FloatImage:
    return as_float(cv2.GaussianBlur(image, (0, 0), sigmaX=sigma))


def bands(image: FloatImage, sigmas: tuple[float, ...]) -> tuple[list[FloatImage], FloatImage]:
    """Laplacian-style split: detail bands from fine to coarse plus the remaining low-pass base."""
    details: list[FloatImage] = []
    current = image
    for sigma in sigmas:
        smoother = blur(current, sigma)
        details.append(current - smoother)
        current = smoother
    return details, current


def clamp_detail(generated: Image, reference: Image, settings: ClampSettings) -> Image:
    """Return `generated` with every detail band limited by the reference's local detail strength."""
    if generated.shape != reference.shape:
        raise ValueError(f"Shape mismatch: generated={generated.shape} reference={reference.shape}")
    gen_details, base = bands(generated.astype(np.float32) / 255.0, settings.band_sigmas)
    ref_details, _ = bands(reference.astype(np.float32) / 255.0, settings.band_sigmas)
    result = base
    for gen_band, ref_band, sigma in zip(gen_details, ref_details, settings.band_sigmas, strict=True):
        magnitude = blur(np.abs(ref_band).max(axis=2, keepdims=True).repeat(3, axis=2), sigma)
        limit = settings.gain * magnitude + settings.floor
        result = result + np.clip(gen_band, -limit, limit)
    return to_uint8(result)


def blend(base: Image, overlay: Image, alpha: FloatImage) -> Image:
    """Alpha-blend `overlay` onto `base`; alpha is H x W in [0, 1]."""
    weights = alpha[:, :, None]
    mixed = base.astype(np.float32) * (1.0 - weights) + overlay.astype(np.float32) * weights
    return np.clip(mixed + 0.5, 0, 255).astype(np.uint8)


def lock_low_band(image: Image, reference: Image, sigma: float) -> Image:
    """Swap `image`'s low-frequency band (Gaussian `sigma`, in pixels) for `reference`'s.

    Colour, exposure, lighting and broad shapes then come from the original photo while the sharp
    detail above that band stays. Measured on 8 portraits (sigma 4 px at 2x): ArcFace similarity to
    the source rose 0.959 -> 0.968 with eye/lip sharpness unchanged. Full iterative back-projection
    reached 0.976 but softened eyes and lips by ~30%, so it is not used."""
    if image.shape != reference.shape:
        raise ValueError(f"Shape mismatch: image={image.shape} reference={reference.shape}")
    current = image.astype(np.float32)
    locked = current - blur(current, sigma) + blur(reference.astype(np.float32), sigma)
    return np.clip(locked + 0.5, 0, 255).astype(np.uint8)
