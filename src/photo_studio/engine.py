"""Model host and the three pipelines the app exposes: fast enhance, pro enhance, erase."""

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

import numpy as np
import torch
from spandrel import ImageModelDescriptor, MaskedImageModelDescriptor, ModelLoader

from photo_studio import weights
from photo_studio.detail import ClampSettings, blend, clamp_detail, lock_low_band
from photo_studio.faces import FACE_SIZE, FaceDetector
from photo_studio.imaging import Image, Mask, Tiling, resize_to
from photo_studio.inpaint import WORK_BUCKETS, erase
from photo_studio.regions import FACE_REGIONS, FaceParser, clamp_alpha
from photo_studio.seedvr2 import SeedVR2Restorer, SeedVR2Settings, target_short_edge
from photo_studio.upscale import upscale_tiled

logger = logging.getLogger(__name__)

T = TypeVar("T")
UPSCALE_TILING = Tiling(size=1024, overlap=32)
UPSCALER_SCALE = 4
PRO_MAX_EDGE = 2048
PRO_SOFTNESS = 0.25
PRO_SEED = 42
# Tuned on studio portraits: g=2 over five bands removed invented pores/spots while keeping teeth and
# lips as sharp as SeedVR2; a GFPGAN skin swap halved mouth sharpness (Laplacian 7.7 -> 2.3).
PRO_SKIN_CLAMP = ClampSettings(band_sigmas=(1.0, 2.0, 4.0, 8.0, 16.0), gain=2.0, floor=0.001)
PRO_LOW_BAND_SIGMA = 4.0  # output px; colour, light and broad shapes below this come from the original


def fast_prescale(output_scale: int) -> float:
    """Input shrink factor before the 4x model. Running it on a half-size input and landing on
    2x was 6.8x faster than 4x-then-downscale with near-identical detail (benchmark: 808x1216
    portrait, 2.4 s vs 16.5 s on M4). Never shrink below half: 1x outputs still start at 0.5."""
    return max(output_scale / UPSCALER_SCALE, 0.5)


@dataclass(frozen=True)
class EnhanceRequest:
    scale: int  # output size relative to the input: 1, 2 or 4


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class Engine:
    """Owns every model. Models load lazily on first use and then stay resident."""

    def __init__(self) -> None:
        self._device = pick_device()
        self._lock = threading.Lock()
        self._upscaler: ImageModelDescriptor[torch.nn.Module] | None = None
        self._parser: FaceParser | None = None
        self._detector: FaceDetector | None = None
        self._inpainter: MaskedImageModelDescriptor[torch.nn.Module] | None = None
        self._seedvr2: SeedVR2Restorer | None = None

    def _load_image_model(self, weight: weights.WeightFile) -> ImageModelDescriptor[torch.nn.Module]:
        descriptor = ModelLoader(device=self._device).load_from_file(weights.ensure_weight(weight))
        if not isinstance(descriptor, ImageModelDescriptor):
            raise TypeError(f"Expected an image model for {weight.url}, got {type(descriptor).__name__}")
        return descriptor.eval()

    def _cached(self, current: T | None, load: Callable[[], T]) -> T:
        return current if current is not None else load()

    def upscaler(self) -> ImageModelDescriptor[torch.nn.Module]:
        self._upscaler = self._cached(self._upscaler, lambda: self._load_image_model(weights.UPSCALER_4X))
        return self._upscaler

    def parser(self) -> FaceParser:
        self._parser = self._cached(
            self._parser, lambda: FaceParser(weights.ensure_weight(weights.FACE_PARSER), self._device)
        )
        return self._parser

    def detector(self) -> FaceDetector:
        self._detector = self._cached(
            self._detector, lambda: FaceDetector(weights.ensure_weight(weights.FACE_DETECTOR))
        )
        return self._detector

    def inpainter(self) -> MaskedImageModelDescriptor[torch.nn.Module]:
        def load() -> MaskedImageModelDescriptor[torch.nn.Module]:
            descriptor = ModelLoader(device=self._device).load_from_file(weights.ensure_weight(weights.INPAINTER))
            if not isinstance(descriptor, MaskedImageModelDescriptor):
                raise TypeError(f"Expected an inpainting model, got {type(descriptor).__name__}")
            return descriptor.eval()

        self._inpainter = self._cached(self._inpainter, load)
        return self._inpainter

    def seedvr2(self) -> SeedVR2Restorer:
        self._seedvr2 = self._cached(self._seedvr2, lambda: SeedVR2Restorer(weights.seedvr2_snapshot()))
        return self._seedvr2

    def warm_up(self) -> None:
        """Load the fast models at startup so the first click is instant."""
        blank = np.full((256, 256, 3), 128, dtype=np.uint8)
        with self._lock:
            _ = upscale_tiled(self.upscaler(), blank, UPSCALE_TILING)  # first call initialises the MPS backend
            _ = self.parser().labels(np.full((FACE_SIZE, FACE_SIZE, 3), 128, dtype=np.uint8))
            _ = self.detector()
            inpainter = self.inpainter()
            for size in WORK_BUCKETS:
                square = np.full((size, size, 3), 128, dtype=np.uint8)
                spot = np.zeros((size, size), dtype=np.uint8)
                spot[size // 2 - 8 : size // 2 + 8, size // 2 - 8 : size // 2 + 8] = 255
                _ = erase(inpainter, square, spot)
        logger.info("fast models ready", extra={"device": str(self._device)})

    def enhance_fast(self, image: Image, request: EnhanceRequest) -> Image:
        """RealPLKSR alone. A face model on top hurt: on 8 portraits GFPGAN dropped ArcFace similarity to
        the source from 0.970 to 0.925, fused teeth and was 5x softer on eyes and lips; 4xFaceUpSharpDAT
        was sharper but took 17 s per face on M4 and did not improve identity (0.962)."""
        with self._lock:
            prescale = fast_prescale(request.scale)
            small = resize_to(image, round(image.shape[1] * prescale), round(image.shape[0] * prescale))
            restored = upscale_tiled(self.upscaler(), small, UPSCALE_TILING)
            return resize_to(restored, image.shape[1] * request.scale, image.shape[0] * request.scale)

    def enhance_pro(self, image: Image, request: EnhanceRequest) -> Image:
        with self._lock:
            short_edge = target_short_edge(min(image.shape[:2]), request.scale, PRO_MAX_EDGE)
            settings = SeedVR2Settings(short_edge=short_edge, softness=PRO_SOFTNESS, seed=PRO_SEED)
            restored = self.seedvr2().restore(image, settings)
            ratio = short_edge / min(image.shape[:2])  # below request.scale when capped by PRO_MAX_EDGE
            sized = resize_to(restored, round(image.shape[1] * ratio), round(image.shape[0] * ratio))
            # SeedVR2 invents pores and spots on smooth skin. On parsed skin, nose, ears, neck (and half on
            # hair) its detail is clamped to what the source shows; eyes, brows, lips and teeth keep it.
            reference = resize_to(image, sized.shape[1], sized.shape[0])
            clamped = clamp_detail(sized, reference, PRO_SKIN_CLAMP)
            alpha = clamp_alpha(self.parser(), self.detector(), image, (sized.shape[0], sized.shape[1]), FACE_REGIONS)
            # Then the original's colour, light and broad shapes are restored under the sharpened detail.
            return lock_low_band(blend(sized, clamped, alpha), reference, PRO_LOW_BAND_SIGMA)

    def erase(self, image: Image, mask: Mask) -> Image:
        with self._lock:
            return erase(self.inpainter(), image, mask)
