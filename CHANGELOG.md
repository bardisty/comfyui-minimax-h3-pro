# Changelog

What changed in each MiniMax H3 Pro release, newest first. Each release's [GitHub release page](https://github.com/bardisty/comfyui-minimax-h3-pro/releases) shows the same notes, with the list of merged pull requests under them. Releases before 0.8.2 are only on that page.

## 0.9.0: Examples that are ready to run, stop switches and live progress

### Before you update

- On **Sampling Preset**, the two hi-res presets lost "denoise 0.3" from their names. They are now "Hi-res pass: Turbo LoRA, 4 steps" and "Hi-res pass: Euler, 12 steps". A saved workflow that uses one of them needs the preset picked again.
- **Context-IR Prompt** and **Remake Prompt** have a new `enabled` input. Workflows saved in the editor load with it on. An API-format prompt saved before 0.9.0 has to add `enabled: true` to both nodes.
- Reload the examples to get the new switches, notes and sample media. Example 12 needs 0.9.0.
- Registry installs are about 11 MB larger, because the examples' sample media now ships with the pack.

### New

- **Examples** copy their sample images, videos and audio into `ComfyUI/input/` when you open them, so you no longer download them first. A file you already have is never overwritten.
- **Examples** start with a "Before you run" list in their Read me: the input files, the models, the Claude key or the local route and what it costs, and the run time. The Parameters panel lists the inputs to change first, and every node to change is blue and titled "Change:".
- **Context-IR Prompt** and **Remake Prompt** have an `enabled` switch. With it off, the node writes nothing, makes no Claude call and skips every node after it. Examples 02, 07 and 11 wire it to **Render the video**, so you can check the reference views or the repaint before the slow, paid steps run.
- **Context-IR Prompt**, **H3-Image Prompt**, **Remake Prompt**, **Remake Chunked Sampler, latent hold** and **Generate Character References** show the stage they're on while they run, such as "window 2 of 3: rendering frames 85-208". The report replaces it when the node finishes, and a stopped or failed run says so.

### Improved

- **Context-IR Prompt**, **H3-Image Prompt** and **Remake Prompt** show only the selected provider's settings: `claude_model` and `claude_effort` for Claude, `temperature` and `max_tokens` for the local LLM.
- **Context-IR Prompt**, **H3-Image Prompt** and **Remake Prompt** stop with a clear message when the provider is local but the LLM loader is bypassed, telling you to select it and press Ctrl+B.
- **Sampling Preset** labels `steps (0: preset)` and `denoise (0: preset)`, so a 0 no longer reads as zero steps.
- **Examples 03 and 06** switch between the finished prompt and Context-IR Prompt with one toggle, "Change: Write a new prompt". Context-IR Prompt and its Claude call run only when it's on.
- **Examples 07 and 11** take the reference frame once, for both the repaint and Remake Prompt's `pins`, so the two can't disagree.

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
