"""Object / blemish removal with LaMa, run only on a crop around the painted mask (fast)."""

import cv2
import numpy as np
import torch
from spandrel import MaskedImageModelDescriptor

from photo_studio.imaging import Box, Image, Mask, as_image, mask_bounds, resize_to, to_uint8
from photo_studio.upscale import image_to_tensor, pad_to_square, tensor_to_float_image

CONTEXT_PADDING = 96  # pixels of surrounding context LaMa sees around the mask
MAX_WORK_SIDE = 1024  # larger crops are downscaled for speed, then only the masked pixels are replaced
WORK_BUCKETS = (256, 512, 768, 1024)


def dilate(mask: Mask, radius: int) -> Mask:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return as_image(cv2.dilate(mask, kernel))


def crop(image: Image, box: Box) -> Image:
    return image[box.y : box.y + box.height, box.x : box.x + box.width]


def bucket_size(side: int) -> int:
    """Smallest fixed square that fits `side`; few distinct shapes keep MPS kernels cached."""
    return next(size for size in WORK_BUCKETS if side <= size)


@torch.inference_mode()
def erase(model: MaskedImageModelDescriptor[torch.nn.Module], image: Image, mask: Mask) -> Image:
    """Fill the masked area with plausible surrounding content; pixels outside the mask are untouched."""
    if mask.shape != image.shape[:2]:
        mask = as_image(cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST))
    grown = dilate(mask, 6)
    box = mask_bounds(grown, CONTEXT_PADDING)
    region, region_mask = crop(image, box), crop(grown, box)
    ratio = min(1.0, MAX_WORK_SIDE / max(box.width, box.height))
    work_w, work_h = max(8, round(box.width * ratio)), max(8, round(box.height * ratio))
    size = bucket_size(max(work_w, work_h))
    work = pad_to_square(resize_to(region, work_w, work_h), size)
    work_mask = np.zeros((size, size), dtype=np.float32)
    work_mask[:work_h, :work_w] = cv2.resize(region_mask, (work_w, work_h), interpolation=cv2.INTER_NEAREST) > 0
    mask_tensor = torch.from_numpy(work_mask)[None, None].to(model.device)
    output = tensor_to_float_image(model(image_to_tensor(work, model.device), mask_tensor))
    filled = resize_to(to_uint8(output[:work_h, :work_w]), box.width, box.height)
    alpha = cv2.GaussianBlur(region_mask.astype(np.float32) / 255.0, (0, 0), sigmaX=2.0)[:, :, None]
    merged = region.astype(np.float32) * (1.0 - alpha) + filled.astype(np.float32) * alpha
    result = image.copy()
    result[box.y : box.y + box.height, box.x : box.x + box.width] = np.clip(merged + 0.5, 0, 255).astype(np.uint8)
    return result
