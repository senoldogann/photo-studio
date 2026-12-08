# Photo Studio

A local AI photo studio for Apple Silicon Macs. Drop in photos, then sharpen and denoise them,
restore faces, upscale them, or paint over spots and objects to remove them. Everything runs on
your Mac; no photo is uploaded anywhere.

## Features

- **Fast enhance**: a RealPLKSR photo-restoration model. About 2 to 3 seconds per photo on an M4.
  There is deliberately no face-restoration model: on test portraits GFPGAN made faces look less
  like the person and blurred teeth, so faces get the same faithful upscale as everything else.
- **Pro enhance**: SeedVR2 diffusion restoration (3B, 8-bit MLX). It re-creates fine detail such as
  eyelashes, hair, and fabric. SeedVR2 also invents pores and spots on smooth skin, so a face-parsing model
  marks skin, nose, ears, neck and hair, and there its detail is clamped to what the source photo
  actually shows: invented texture disappears, while lips, teeth and eyes stay as sharp as SeedVR2
  makes them. Finally the colour, lighting and broad shapes are taken back from the original photo,
  so the result keeps its look. It takes minutes
  per photo and can still invent small details elsewhere, so compare the result with the fast mode
  on important photos.
- **Remove**: paint over a spot, blemish, or object, and LaMa fills the area from its surroundings.
  This takes under a second, because only a crop around the painted area is processed.
- A before/after slider, batch processing, undo, and lossless PNG downloads.

Only remove marks or objects from photos you have the rights to edit.

## Requirements

- An Apple Silicon Mac. 16 GB of memory works; Pro mode is faster with more.
- [uv](https://docs.astral.sh/uv/)
- About 5 GB of disk for model weights. They are downloaded on first use and verified by SHA-256.

## Run

```sh
git clone https://github.com/senoldogann/photo-studio.git
cd photo-studio
uv run photo-studio
```

This opens http://127.0.0.1:7311. The first start downloads the fast models (about 300 MB). The
first Pro run also downloads SeedVR2 (about 4 GB).

## Speed

Measured on a MacBook with an M4 and 16 GB of memory, on an 808x1216 portrait upscaled 2x:

| Pipeline | Time |
| --- | --- |
| First prototype: SeedVR2 run from the CLI, model reloaded per photo, auto steps | 727 s |
| Pro mode, SeedVR2 kept in memory, auto-refine triggered | 655 s |
| **Pro mode with the single-frame VAE path**, auto-refine triggered | **546 s** |
| First fast prototype: 4x model, then downscale | 16.5 s |
| **Fast mode** (end to end in the UI) | **1.8 s** |
| Remove (end to end in the UI) | 0.5 s |

The fast mode runs the 4x model on a half-size input and lands directly on 2x. This is 6.8x
faster than upscaling 4x and then shrinking, with near-identical detail. Models stay in memory
between requests, and a single GPU worker runs jobs in order.

In Pro mode the SeedVR2 video VAE runs about 2x faster on photos (VAE time 228 s -> 107 s). For a
single frame, every temporal tap of a causal 3D convolution sees the same frame, so the kernel is
summed over its taps once and one 2D convolution runs instead of three. The output matches within
rounding (54 dB PSNR end to end). The rest of Pro mode's time is the diffusion transformer.

## Models and licenses

| Model | Use | License |
| --- | --- | --- |
| [4xNomosWebPhoto_RealPLKSR](https://openmodeldb.info/models/4x-NomosWebPhoto-RealPLKSR) by Philip Hofmann | Fast enhance | CC-BY-4.0 |
| [BiSeNet face parsing](https://github.com/xinntao/facexlib) (facexlib) | Pro mode region masks | MIT code; trained on CelebAMask-HQ (non-commercial research terms) |
| [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | Face detection | MIT |
| [LaMa](https://github.com/advimman/lama) (big-lama) | Remove | Apache-2.0 |
| [SeedVR2 3B](https://github.com/ByteDance-Seed/SeedVR) via [mlx-gen](https://github.com/lpalbou/mlx-gen) | Pro enhance | Apache-2.0 (model), MIT (runtime) |

The code in this repository is MIT licensed (see [LICENSE](LICENSE)). The model weights keep their
own licenses above; check them before any commercial use.

## Contributing and security

See [CONTRIBUTING.md](CONTRIBUTING.md). Report vulnerabilities privately as described in
[SECURITY.md](SECURITY.md).
