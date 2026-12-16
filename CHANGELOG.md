# Changelog

What changed in each MiniMax H3 Pro release, newest first. Each release's [GitHub release page](https://github.com/bardisty/comfyui-minimax-h3-pro/releases) shows the same notes, with the list of merged pull requests under them. Releases before 0.8.2 are only on that page.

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
