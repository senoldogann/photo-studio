"""Single-frame fast path for SeedVR2's causal 3D VAE convolutions.

SeedVR2's VAE is a video VAE. For a still photo every causal 3D convolution sees the one frame
replicated across its temporal taps, so the kt taps convolve the same frame and are summed. Summing
the kernel over its temporal axis first gives the same result with one 2D convolution instead of kt.
Measured on an M4 (768x1024 crop of a portrait): VAE encode 5.8 s -> 3.0 s, decode 12.2 s -> 6.3 s,
decoded output within 65 dB PSNR of the original path (fp16 summation order; max 1.2/255).

mflux builds the VAE internally, so the fast path is installed on `CausalConv3d` itself. It only
takes over the exact case it is valid for and defers to mflux's implementation otherwise.
"""

from collections.abc import Callable

import mlx.core as mx
from mflux.models.seedvr2.model.seedvr2_vae.common.conv3d import CausalConv3d, MemoryState

ConvCall = Callable[[CausalConv3d, mx.array, str], mx.array]

# id(conv) -> (conv, kernel summed over its temporal taps). The conv is kept so an id reused by a later,
# different module can never hit a stale kernel (mlx modules are dicts, hence unhashable for a WeakKeyDictionary).
_COLLAPSED: dict[int, tuple[CausalConv3d, mx.array]] = {}


def is_single_frame_case(conv: CausalConv3d, frames: int, memory_state: str) -> bool:
    """True when every temporal tap sees the same, only frame: a causal conv on a 1-frame input
    with no streaming memory and causal padding of exactly kt - 1 frames."""
    temporal_kernel: int = conv.kernel_size[0]
    causal_pad: int = 2 * conv.padding[0] if conv.use_padding_causal else temporal_kernel - 1
    return (
        frames == 1
        and memory_state == MemoryState.DISABLED
        and conv.causal_temporal
        and temporal_kernel > 1
        and causal_pad + 1 == temporal_kernel
    )


def collapsed_kernel(conv: CausalConv3d) -> mx.array:
    entry = _COLLAPSED.get(id(conv))
    if entry is not None and entry[0] is conv:
        return entry[1]
    weight: mx.array = conv.weight
    kernel = weight.astype(mx.float32).sum(axis=1).astype(weight.dtype)
    _COLLAPSED[id(conv)] = (conv, kernel)
    return kernel


def single_frame_conv(conv: CausalConv3d, x: mx.array) -> mx.array:
    """(B, C, 1, H, W) -> (B, C_out, 1, H', W') through the temporally summed kernel."""
    conv.memory = None
    frame = x[:, :, 0].transpose(0, 2, 3, 1)
    out = mx.conv_general(frame, collapsed_kernel(conv), stride=conv.stride[1:], padding=conv.padding[1:])
    result = (out + conv.bias).transpose(0, 3, 1, 2)[:, :, None]
    mx.eval(result)
    return result


def with_single_frame_path(original: ConvCall) -> ConvCall:
    # The default mirrors mflux's own signature: its callers omit memory_state.
    def call(conv: CausalConv3d, x: mx.array, memory_state: str = MemoryState.DISABLED) -> mx.array:
        if is_single_frame_case(conv, x.shape[2], memory_state):
            return single_frame_conv(conv, x)
        return original(conv, x, memory_state)

    call.single_frame_path = True  # pyright: ignore[reportFunctionMemberAccess] -- marker against double install
    return call


def install() -> None:
    """Route mflux's CausalConv3d through the single-frame path. Safe to call more than once."""
    current: ConvCall = CausalConv3d.__call__
    if not getattr(current, "single_frame_path", False):
        CausalConv3d.__call__ = with_single_frame_path(current)  # pyright: ignore[reportAttributeAccessIssue] -- patching a third-party class we cannot construct ourselves
