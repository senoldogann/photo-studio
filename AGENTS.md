# Photo Studio

Local AI photo studio: a FastAPI backend (`src/photo_studio`) with a Vite + TypeScript UI (`web/`).
The built UI is committed in `src/photo_studio/web` so that `uv run photo-studio` works without Node.

## Commands

- Run: `uv run photo-studio` (port 7311; `--no-browser`, `--port`)
- Backend checks: `uv run ruff check src tests && uv run ruff format --check src tests && uv run basedpyright && uv run pytest -q`
- UI: `cd web && pnpm install && pnpm run check && pnpm run build` (the build writes into `src/photo_studio/web`; commit it)
- UI dev server with hot reload: `cd web && pnpm dev` (proxies `/api` to 7311; run the backend too)

## Gotchas

- SeedVR2 needs VAE encode tiling on 16 GB Macs, or Metal fails with a buffer-size error.
- SeedVR2 auto steps add 4 refinement steps on flat backgrounds (about 3.4x slower). Forcing
  1 step, even with the pro post-process, is visibly softer on eyes and lashes, so auto is kept.
  The 4-bit SeedVR2 checkpoint was only 12% faster and slightly worse; 8-bit stays.
- `vae_single_frame.install()` patches mflux's `CausalConv3d` (single-frame fast path, ~2x VAE).
  After an mflux upgrade, run `tests/test_vae_single_frame.py`; it compares against mflux's own path.
- The fast pipeline runs the 4x model on a half-size input. Don't "fix" this to 4x-then-downscale:
  that is 6.8x slower for near-identical output.
- SeedVR2 hallucinates pores and spots on smooth (child) skin. Pro mode clamps its detail bands to the
  bicubic source (`detail.clamp_detail`), weighted per region by BiSeNet face parsing
  (`regions.clamp_alpha`: skin, nose, ears, neck full, hair half, eyes/brows/lips/teeth untouched),
  then swaps in the source's low band (`detail.lock_low_band`, sigma 4 px) for colour and light.
  Don't swap in GFPGAN skin: it is 512 px and halved lip/teeth sharpness. Color-based skin masks
  failed on sepia photos. A PLKSR reference fails too: it has its own skin texture. Full iterative
  back-projection locks colour even better but softens eyes and lips by ~30%.
- Fast mode has no face model on purpose: GFPGAN lowered ArcFace identity similarity (0.970 -> 0.925)
  and fused teeth; 4xFaceUpSharpDAT took 17 s per face on M4 without an identity gain.
- `bisenet.py` is a typed port of facexlib's BiSeNet; its layer names must match `parsing_bisenet.pth`.
- Port 8765 is often taken on dev machines; the default is 7311.
- Weights cache: `~/.cache/photo-studio` (pinned by SHA-256 in `weights.py`); SeedVR2 lives in the
  Hugging Face cache.
- `tests/test_api.py` loads the real models (downloading them on the first run).
