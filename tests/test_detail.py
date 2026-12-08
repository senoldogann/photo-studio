"""Reference-guided detail clamping: invented texture goes, real edges stay."""

import numpy as np

from photo_studio.detail import ClampSettings, clamp_detail

SETTINGS = ClampSettings(band_sigmas=(1.0, 2.0, 4.0, 8.0, 16.0), gain=2.0, floor=0.001)


def test_texture_absent_from_reference_is_removed() -> None:
    rng = np.random.default_rng(3)
    reference = np.full((128, 128, 3), 180, dtype=np.uint8)
    dots = (rng.random((128, 128)) > 0.97)[:, :, None] * np.array([0, 40, 60])
    generated = np.clip(reference.astype(np.int16) - dots, 0, 255).astype(np.uint8)
    cleaned = clamp_detail(generated, reference, SETTINGS).astype(np.int16)
    # Dots were 40-60 levels deep; after clamping no pixel may stand out from the flat surface.
    assert int(np.abs(cleaned - np.median(cleaned, axis=(0, 1))).max()) <= 6


def test_edges_present_in_reference_stay_sharp() -> None:
    reference = np.full((128, 128, 3), 60, dtype=np.uint8)
    reference[:, 64:] = 200
    blurred_ref = reference.copy()
    blurred_ref[:, 62:66] = np.linspace(60, 200, 4, dtype=np.uint8)[None, :, None]
    cleaned = clamp_detail(reference, blurred_ref, SETTINGS)
    step = int(cleaned[64, 66, 0]) - int(cleaned[64, 61, 0])
    assert step > 120
