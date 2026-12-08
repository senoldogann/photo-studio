"""The single-frame VAE fast path must match mflux's causal 3D convolution on one-frame inputs."""

import mlx.core as mx
import numpy as np
import pytest
from mflux.models.seedvr2.model.seedvr2_vae.common.conv3d import CausalConv3d, MemoryState

from photo_studio.vae_single_frame import is_single_frame_case, single_frame_conv


def random_conv(
    kernel: int, stride: tuple[int, int, int], padding: tuple[int, int, int], pad_causal: bool
) -> CausalConv3d:
    conv = CausalConv3d(32, 16, kernel_size=kernel, stride=stride, padding=padding, use_padding_causal=pad_causal)
    rng = np.random.default_rng(0)
    conv.weight = mx.array(rng.normal(0, 0.1, conv.weight.shape).astype(np.float32))
    conv.bias = mx.array(rng.normal(0, 0.1, conv.bias.shape).astype(np.float32))
    return conv


@pytest.mark.parametrize(
    ("stride", "padding", "pad_causal"),
    [((1, 1, 1), (1, 1, 1), False), ((2, 2, 2), (1, 0, 0), False), ((1, 1, 1), (1, 1, 1), True)],
)
def test_matches_causal_conv3d_on_one_frame(
    stride: tuple[int, int, int], padding: tuple[int, int, int], pad_causal: bool
) -> None:
    conv = random_conv(3, stride, padding, pad_causal)
    x = mx.array(np.random.default_rng(1).normal(0, 1, (1, 32, 1, 40, 36)).astype(np.float32))
    assert is_single_frame_case(conv, 1, MemoryState.DISABLED)
    expected = np.array(conv(x))
    actual = np.array(single_frame_conv(conv, x))
    assert actual.shape == expected.shape
    assert float(np.abs(actual - expected).max()) < 1e-4


def test_multi_frame_and_streaming_inputs_are_left_to_mflux() -> None:
    conv = random_conv(3, (1, 1, 1), (1, 1, 1), False)
    assert not is_single_frame_case(conv, 5, MemoryState.DISABLED)
    assert not is_single_frame_case(conv, 1, MemoryState.ACTIVE)
    assert not is_single_frame_case(random_conv(1, (1, 1, 1), (0, 0, 0), False), 1, MemoryState.DISABLED)
