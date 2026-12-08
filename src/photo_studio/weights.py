"""Model weight registry and verified, cached downloads."""

import hashlib
import logging
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

CACHE_DIR = Path.home() / ".cache" / "photo-studio"
DOWNLOAD_ATTEMPTS = 3


@dataclass(frozen=True)
class WeightFile:
    """A downloadable weight file pinned by SHA-256."""

    url: str
    sha256: str
    license: str

    @property
    def path(self) -> Path:
        return CACHE_DIR / self.url.rsplit("/", 1)[-1]


UPSCALER_4X = WeightFile(
    url="https://github.com/Phhofm/models/releases/download/4xNomosWebPhoto_RealPLKSR/4xNomosWebPhoto_RealPLKSR.pth",
    sha256="a9db66c9b674c6a5025b6ef3bee71a57c33b8605d8a2de0980470f89002efbbe",
    license="CC-BY-4.0 (Philip Hofmann)",
)
FACE_DETECTOR = WeightFile(
    url="https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    sha256="8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    license="MIT (OpenCV Zoo YuNet)",
)
INPAINTER = WeightFile(
    url="https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt",
    sha256="344c77bbcb158f17dd143070d1e789f38a66c04202311ae3a258ef66667a9ea9",
    license="Apache-2.0 (LaMa, Samsung AI)",
)
FACE_PARSER = WeightFile(
    url="https://github.com/xinntao/facexlib/releases/download/v0.2.0/parsing_bisenet.pth",
    sha256="468e13ca13a9b43cc0881a9f99083a430e9c0a38abd935431d1c28ee94b26567",
    license="MIT code (facexlib); trained on CelebAMask-HQ, whose terms are non-commercial research only",
)
SEEDVR2_REPO = "AbstractFramework/seedvr2-3b-8bit"  # Apache-2.0 (ByteDance SeedVR2), MLX 8-bit


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_weight(weight: WeightFile) -> Path:
    """Return the cached file, downloading and verifying it first if needed."""
    if weight.path.exists():
        return weight.path
    weight.path.parent.mkdir(parents=True, exist_ok=True)
    partial = weight.path.with_suffix(weight.path.suffix + ".part")
    last_error: OSError | None = None
    for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
        try:
            logger.info("downloading weight", extra={"url": weight.url, "attempt": attempt})
            _ = urllib.request.urlretrieve(weight.url, partial)
            break
        except OSError as error:
            last_error = error
            logger.warning(
                "weight download failed", extra={"url": weight.url, "attempt": attempt, "error": repr(error)}
            )
            time.sleep(2**attempt)
    else:
        raise ConnectionError(
            f"Weight download failed after {DOWNLOAD_ATTEMPTS} attempts: {weight.url}"
        ) from last_error
    actual = sha256_of(partial)
    if actual != weight.sha256:
        partial.unlink()
        raise ValueError(f"Checksum mismatch for {weight.url}: expected={weight.sha256} actual={actual}")
    _ = partial.replace(weight.path)
    return weight.path


def seedvr2_snapshot() -> Path:
    """Download (once) and return the local SeedVR2 MLX snapshot directory."""
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(SEEDVR2_REPO))
