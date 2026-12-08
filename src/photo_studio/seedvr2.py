"""SeedVR2 diffusion restoration via mlx-gen, kept resident in memory between photos."""

import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from photo_studio.imaging import Image

ENCODE_TILE = 768
ENCODE_TILE_OVERLAP = 128


@dataclass(frozen=True)
class SeedVR2Settings:
    short_edge: int
    softness: float
    seed: int


class SeedVR2Restorer:
    """Adapter around mflux's SeedVR2. Loading costs ~20 s, so one instance serves every request."""

    def __init__(self, snapshot: Path) -> None:
        from mflux.models.common.config import ModelConfig
        from mflux.models.common.vae.tiling_config import TilingConfig
        from mflux.models.seedvr2.variants.upscale.seedvr2 import SeedVR2

        from photo_studio import vae_single_frame

        vae_single_frame.install()
        self._model = SeedVR2(model_path=str(snapshot), model_config=ModelConfig.seedvr2_3b())
        # Untiled VAE encode exceeds the Metal single-buffer limit on 16 GB Macs for ~2 MP outputs.
        self._model.tiling_config = TilingConfig(
            vae_encode_tile_size=ENCODE_TILE, vae_encode_tile_overlap=ENCODE_TILE_OVERLAP
        )

    def restore(self, image: Image, settings: SeedVR2Settings) -> Image:
        with tempfile.TemporaryDirectory(prefix="photo-studio-") as folder:
            source = Path(folder) / "source.png"
            if not cv2.imwrite(str(source), image):
                raise OSError(f"Could not write temporary SeedVR2 input: {source}")
            generated = self._model.generate_image(
                seed=settings.seed,
                image_path=source,
                resolution=settings.short_edge,
                softness=settings.softness,
                # Auto steps (None): one step, plus 4 refinement steps when mflux detects lattice noise.
                # Measured on a studio portrait: forcing 1 step is 3.4x faster but leaves blotchy skin,
                # so quality wins here and speed comes from the fast pipeline instead.
                num_inference_steps=None,
            )
        rgb = np.asarray(generated.image.convert("RGB"), dtype=np.uint8)
        return np.ascontiguousarray(rgb[:, :, ::-1])


def target_short_edge(source_short_edge: int, scale: float, max_edge: int) -> int:
    """Requested size capped at `max_edge`, rounded down to the multiple of 16 SeedVR2 needs."""
    edge = min(round(source_short_edge * scale), max_edge)
    return max(16, edge - edge % 16)
