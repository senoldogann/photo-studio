"""Pure geometry helpers that the tiling, erase and sizing logic depend on."""

import itertools

import numpy as np
import pytest

from photo_studio.engine import fast_prescale
from photo_studio.imaging import Box, Tiling, mask_bounds, tile_starts
from photo_studio.inpaint import bucket_size
from photo_studio.seedvr2 import target_short_edge


def test_tiles_cover_the_whole_axis_and_end_flush() -> None:
    starts = tile_starts(1300, Tiling(size=512, overlap=32))
    assert starts[0] == 0
    assert starts[-1] == 1300 - 512
    assert all(b - a <= 512 - 32 for a, b in itertools.pairwise(starts))


def test_single_tile_when_image_fits() -> None:
    assert tile_starts(400, Tiling(size=512, overlap=32)) == [0]


@pytest.mark.parametrize(("scale", "expected"), [(1, 0.5), (2, 0.5), (4, 1.0)])
def test_fast_prescale_never_drops_below_half(scale: int, expected: float) -> None:
    assert fast_prescale(scale) == expected


def test_seedvr2_edge_is_capped_and_multiple_of_16() -> None:
    assert target_short_edge(808, 2.0, 2048) == 1616
    assert target_short_edge(1500, 2.0, 2048) == 2048
    assert target_short_edge(1001, 1.0, 2048) % 16 == 0


def test_mask_bounds_pads_and_clips() -> None:
    mask = np.zeros((100, 200), dtype=np.uint8)
    mask[10:20, 190:195] = 255
    assert mask_bounds(mask, 15) == Box(x=175, y=0, width=25, height=35)


def test_empty_mask_is_rejected() -> None:
    with pytest.raises(ValueError, match="Mask is empty"):
        _ = mask_bounds(np.zeros((10, 10), dtype=np.uint8), 4)


def test_bucket_size_picks_smallest_fitting_square() -> None:
    assert bucket_size(200) == 256
    assert bucket_size(513) == 768
