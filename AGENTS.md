# Photo Studio

Local AI photo studio: a FastAPI backend (`src/photo_studio`) with a Vite + TypeScript UI (`web/`).
The built UI is committed in `src/photo_studio/web` so that `uv run photo-studio` works without Node.

## Commands

- Run: `uv run photo-studio` (port 7311; `--no-browser`, `--port`)
- Backend checks: `uv run ruff check src tests && uv run ruff format --check src tests && uv run basedpyright && uv run pytest -q`
- UI: `cd web && pnpm install && pnpm run check && pnpm run build` (the build writes into `src/photo_studio/web`; commit it)
- UI dev server with hot reload: `cd web && pnpm dev` (proxies `/api` to 7311; run the backend too)

## Gotchas

- GFPGAN must be called through `descriptor.model(...)`, not the spandrel descriptor:
  the descriptor clamps output to [0, 1], but GFPGAN works in [-1, 1], which washes faces out.
- SeedVR2 needs VAE encode tiling on 16 GB Macs, or Metal fails with a buffer-size error.
- SeedVR2 auto steps add 4 refinement steps on flat backgrounds (about 3.4x slower). Forcing
  1 step leaves blotchy skin, so the auto mode is kept on purpose.
- The fast pipeline runs the 4x model on a half-size input. Don't "fix" this to 4x-then-downscale:
  that is 6.8x slower for near-identical output.
- SeedVR2 hallucinates pores and spots on smooth (child) skin. Pro mode clamps its detail bands to the
  bicubic source (`detail.clamp_detail`) inside `faces.skin_mask()` (face oval minus eyes and brows).
  Don't swap in GFPGAN skin instead: it is 512 px and halved lip/teeth sharpness at 2x. Color-based
  skin masks failed on sepia photos. A PLKSR reference fails too: it has its own skin texture.
- Port 8765 is often taken on dev machines; the default is 7311.
- Weights cache: `~/.cache/photo-studio` (pinned by SHA-256 in `weights.py`); SeedVR2 lives in the
  Hugging Face cache.
- `tests/test_api.py` loads the real models (downloading them on the first run).
