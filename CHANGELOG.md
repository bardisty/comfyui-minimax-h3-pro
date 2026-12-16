# Changelog

What changed in each MiniMax H3 Pro release, newest first. Each release's [GitHub release page](https://github.com/bardisty/comfyui-minimax-h3-pro/releases) shows the same notes, with the list of merged pull requests under them. Releases before 0.8.2 are only on that page.

## 0.8.3: Faster sampling, staged Remake windows and refreshed examples

### Before you update

- Saved workflows load and run as before.
- Reload examples 03, 06, 09 and 10 if you want the new knight ice cream demo scene and updated prompt layout. Examples 06 and 10 now expect `knight_turbo.mp4` in `ComfyUI/input/` instead of `bakery_turbo.mp4`.

### Improved

- **Fast Sampling** runs faster at both 768p and 2K and uses less peak VRAM on dense projections. On an RTX 5080, `auto` cuts a 5-second 768p Turbo render to 8.0 s/step (3.3x faster than stock) and a 2K hi-res pass to 19.4 s/step (5.9x faster than stock), while `dense int8` reaches 2.1x at 768p and 2.4x at 2K.
- **Remake Chunked Sampler, latent hold** stages multi-window runs so the text encoder, VAEs and diffusion model stay loaded across windows instead of swapping back and forth on every chunk. Cached retries return immediately, shared prompt prefixes encode once, and overlapping window frames avoid redundant VAE encodes.
- **Generate Character References** keeps batch-1 VRAM footprint when generating multiple views while reusing weight casts across views, and enables INT8 attention on H3-Image checkpoints that don't carry a built-in attention wrapper.
- **Examples 03, 06, 09 and 10** replace the dark French bakery scene with a bright sunlit medieval knight ice cream parlor scene so fine detail and speedups are easier to compare. Examples 03 and 06 wire a ready-to-run multiline prompt node straight into **Image to Video** (no API key required) with **Context-IR Prompt** pre-filled and bypassed beside it.

## 0.8.2: Fixes for Claude prompt caching, Hi-Res Pass and Remake

### Before you update

- The first run of each Claude prompt node calls Claude again instead of reusing a prompt cached by an earlier version, because the cache keys changed.
- Load the new copies of examples 07 and 11. They pass the video's frame rate to both Remake nodes and repaint at the shot's aspect ratio. Their results don't change.
- Some warnings that used to show a green status dot now show amber.

### Fixed

- **Context-IR Prompt**, **Remake Prompt** and **H3-Image Prompt** no longer return a prompt cached before the writer's rules changed. The cache key now covers the whole request Claude gets.
- **Hi-Res Pass** keeps a strength mask that's already on the latent, and its report says when frame 0 follows the mask.
- **Remake Chunked Sampler** and **Remake Prompt** take an optional `fps` and stop on footage that isn't 24 fps. The sampler also warns when a pinned picture's shape differs from the shot's, or when `sigmas` is the other task's schedule.
- **Fast Sampling** applies INT8 attention and Sol-Attn only on a device that can run them, and its report says why when they don't run, for example on Apple Silicon. The README lists which GPUs get the speedup.
