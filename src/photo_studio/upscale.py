"""Super-resolution with spandrel models (RealPLKSR / ESRGAN family) on the Apple GPU."""

import cv2
import numpy as np
import torch
from spandrel import ImageModelDescriptor

from photo_studio.imaging import FloatImage, Image, Tiling, as_image, blend_ramp, tile_starts, to_uint8


def image_to_tensor(image: Image, device: torch.device) -> torch.Tensor:
    rgb = image[:, :, ::-1].astype(np.float32) / 255.0
    return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)


def tensor_to_float_image(tensor: torch.Tensor) -> FloatImage:
    rgb: FloatImage = tensor.squeeze(0).permute(1, 2, 0).float().cpu().numpy()
    return np.ascontiguousarray(rgb[:, :, ::-1])


def pad_to_square(tile: Image, size: int) -> Image:
    """Reflect-pad a tile to size x size. A fixed input shape lets the MPS backend reuse its
    compiled kernels; each new shape otherwise costs a few seconds of compilation on first use."""
    height, width = tile.shape[:2]
    return as_image(cv2.copyMakeBorder(tile, 0, size - height, 0, size - width, cv2.BORDER_REFLECT_101))


@torch.inference_mode()
def upscale_tiled(model: ImageModelDescriptor[torch.nn.Module], image: Image, tiling: Tiling) -> Image:
    """Run the model over overlapping tiles and feather-blend the results. Tiles are not padded:
    one exact-size call beat two padded fixed-size calls (3.1 s vs 5.5 s per photo on M4)."""
    height, width = image.shape[:2]
    scale = model.scale
    overlap_out = tiling.overlap * scale
    canvas = np.zeros((height * scale, width * scale, 3), dtype=np.float32)
    weights = np.zeros((height * scale, width * scale, 1), dtype=np.float32)
    ys, xs = tile_starts(height, tiling), tile_starts(width, tiling)
    for y in ys:
        for x in xs:
            tile = image[y : y + tiling.size, x : x + tiling.size]
            result = tensor_to_float_image(model(image_to_tensor(tile, model.device)))
            tile_h, tile_w = result.shape[:2]
            wy = blend_ramp(tile_h, overlap_out, y == ys[0], y == ys[-1])
            wx = blend_ramp(tile_w, overlap_out, x == xs[0], x == xs[-1])
            mask = (wy[:, None] * wx[None, :])[:, :, None]
            oy, ox = y * scale, x * scale
            canvas[oy : oy + tile_h, ox : ox + tile_w] += result * mask
            weights[oy : oy + tile_h, ox : ox + tile_w] += mask
    return to_uint8(canvas / weights)
