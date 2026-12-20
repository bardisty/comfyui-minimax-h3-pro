# Changelog

What changed in each MiniMax H3 Pro release, newest first. Each release's [GitHub release page](https://github.com/bardisty/comfyui-minimax-h3-pro/releases) shows the same notes, with the list of merged pull requests under them. Releases before 0.8.2 are only on that page.

## 0.10.1: KJNodes compatibility and saved workflow links

This update fixes a conflict with the MiniMax H3 Prompt Weight node in KJNodes. Opening a saved workflow leaves sample links unchanged and still copies missing samples automatically.

### Before you update

- **Saved workflows** need no changes. If you're updating from 0.9.0, open a fresh example from **Templates** in the ComfyUI sidebar to try the included prompts. Saved copies keep their original provider and can still use Claude credit.

### Fixed

- **Run reports** and live progress now apply only to MiniMax H3 Pro nodes. The pack previously treated **MiniMax H3 Prompt Weight** from KJNodes as one of its own.
- **Sample links** in older workflow notes stay as you saved them. If a link returns 404, copy the file from the pack's `example_workflows/media/` folder to `ComfyUI/input/`.

## 0.10.0: Included prompts for all 12 examples

All 12 examples now run without an API key or a local prompt writer. Open a fresh copy from Browse Templates to see how a short idea became the full prompt. Saved workflows keep their original provider, so older copies can still use Claude credit.

### Before you update

- **Workflows saved in 0.9.0** need no changes. To try the included prompts, click **Templates** in the ComfyUI sidebar and open a fresh copy of an example. You still need the models and any other node packs listed in each example.
- **Template files** moved from `examples/` to `example_workflows/`. Update any scripts or bookmarks that use the old path. ComfyUI still lists the same 12 templates.

### New

- **Context-IR Prompt**, **H3-Image Prompt** and **Remake Prompt** start with `provider` set to `included example prompt` in the updated examples. The green previews start blank and fill in as each prompt node runs. If you change the scene, the node explains what changed and how to choose a writer. It never switches to Claude automatically.
- **Example 03** shows the three sentences, two lines of dialogue and music cue behind the knight ordering ice cream. Queue it to see the full prompt. To write your own scene, choose Claude or a local model and start with one sentence. To edit the prompt by hand, paste the full text into `idea` and clear `dialogue` and `music`.
- **Example 05** adds a **Trimmed recording** player so you can hear the 6.45-second excerpt used for lip sync and adjust the trim before rendering.
- **Example 08** includes both the keyframe caption and the video prompt. You can try different seeds for the still with the same caption. The video prompt appears after you approve the still in **QA Gate**.

### Improved

- **Example 02** labels the four portraits by picture number so you can see which views keep each face consistent across the cut. You can change either person's seed and preview the new portraits before rendering the video.
- **Examples 06 and 10** count the frames in your 24 fps clip to set the duration of the hi-res pass. Both trim any padding before saving.
- **Examples 07, 11 and 12** show the original frame beside the repaint so you can check the pose and framing before rendering. Example 12 includes all three swap prompts and the face prompt.
- **Examples 09 and 10** show the short inputs beside the full prompt shared by both benchmark runs. The notes explain how loading the model on the first step can affect the timing comparison.
- **Sample media** links in older workflow notes update when you open the workflow, including FilmComp Example 09. If you replaced a sample with your own file of the same name, rename your copy in `ComfyUI/input/` and reopen the template to restore the original.

## 0.9.0: Ready-to-run examples, stop switches and live progress

The example workflows are ready to run, the prompt writers have stop switches, and nodes show live progress. Opening an example copies its sample images, videos and audio into ComfyUI/input/. If a saved workflow uses Sampling Preset for a hi-res pass, pick the preset again, because both hi-res presets were renamed. API-format prompts saved before 0.9.0 need enabled: true on Context-IR Prompt and Remake Prompt.

### Before you update

- Pick the preset again in any saved workflow that uses **Sampling Preset** for a hi-res pass. The two hi-res preset names no longer end in ", denoise 0.3". They are now "Hi-res pass: Turbo LoRA, 4 steps" and "Hi-res pass: Euler, 12 steps".
- If you run API-format prompts saved before 0.9.0, add `enabled: true` to **Context-IR Prompt** and **Remake Prompt**. Both nodes have a new `enabled` input, and workflows saved in the ComfyUI editor load with it on.
- Reload the examples to get the new switches, notes and sample media. Example 12 needs 0.9.0.
- Registry installs are about 11 MB larger because the pack now includes `examples/media` for the example workflows.

### New

- **Examples** copy their sample images, videos and audio into `ComfyUI/input/` when you open them, so you don't have to download those files yourself. Files already in `ComfyUI/input/` are left untouched.
- **Context-IR Prompt** and **Remake Prompt** have a new `enabled` switch. When it is off, the node writes no prompt, makes no Claude call and skips every node after it. Examples 02, 07 and 11 wire it to **Render the video**, so you can check reference views or a repainted frame before Claude runs and the video renders.
- **Context-IR Prompt**, **H3-Image Prompt**, **Remake Prompt**, **Remake Chunked Sampler, latent hold** and **Generate Character References** show the current step while running, such as "window 2 of 3: rendering frames 85-208". The run report replaces that status when the node finishes. If a run stops or fails, the box says so.

### Improved

- **Context-IR Prompt**, **H3-Image Prompt** and **Remake Prompt** show only the settings for the selected `provider`: `claude_model` and `claude_effort` for Claude, or `temperature` and `max_tokens` for a local LLM. If `provider` is local while the LLM loader is bypassed, they stop and tell you to select the loader and press `Ctrl+B`.
- **Sampling Preset** labels `steps` and `denoise` as `steps (0: preset)` and `denoise (0: preset)`, so `0` no longer looks like zero steps or zero denoise.
- **Examples** pre-fill the Parameters panel with the inputs to change first and mark editable nodes in blue with "Change:" titles. Examples 01 to 11 also start their **Read me** note with a "Before you run" checklist of input files, models, Claude or local LLM setup, cost and run time.
- **Examples 03 and 06** switch between the finished prompt and **Context-IR Prompt** with one toggle, **Change: Write a new prompt**. **Context-IR Prompt** and its Claude call run only when that toggle is on.
- **Examples 07 and 11** use one **Reference frame** number for both the repainted frame and **Remake Prompt**'s `pins`, so the two always match.

## 0.8.3: Faster sampling, staged Remake windows and refreshed examples

Fast Sampling is faster at 768p and 2K. On an RTX 5080, auto runs a 5-second 768p Turbo render 3.3x faster than stock and a 2K hi-res pass 5.9x faster. Remake Chunked Sampler keeps its models loaded across windows instead of swapping them on every window. Generate Character References uses less VRAM when it makes several views. Examples 03, 06, 09 and 10 have a new demo scene, and examples 06 and 10 now need knight_turbo.mp4 in ComfyUI/input/. Saved workflows load and run as before.

### Before you update

- Saved workflows load and run as before.
- Reload examples 03, 06, 09 and 10 if you want the new knight ice cream demo scene and updated prompt layout. Examples 06 and 10 now expect `knight_turbo.mp4` in `ComfyUI/input/` instead of `bakery_turbo.mp4`.

### Improved

- **Fast Sampling** runs faster at both 768p and 2K and uses less peak VRAM on dense projections. On an RTX 5080, `auto` cuts a 5-second 768p Turbo render to 8.0 s/step (3.3x faster than stock) and a 2K hi-res pass to 19.4 s/step (5.9x faster than stock), while `dense int8` reaches 2.1x at 768p and 2.4x at 2K.
- **Remake Chunked Sampler, latent hold** stages multi-window runs so the text encoder, VAEs and diffusion model stay loaded across windows instead of swapping back and forth on every chunk. Cached retries return immediately, shared prompt prefixes encode once, and overlapping window frames avoid redundant VAE encodes.
- **Generate Character References** keeps batch-1 VRAM footprint when generating multiple views while reusing weight casts across views, and enables INT8 attention on H3-Image checkpoints that don't carry a built-in attention wrapper.
- **Examples 03, 06, 09 and 10** replace the dark French bakery scene with a bright sunlit medieval knight ice cream parlor scene so fine detail and speedups are easier to compare. Examples 03 and 06 wire a ready-to-run multiline prompt node straight into **Image to Video** (no API key required) with **Context-IR Prompt** pre-filled and bypassed beside it.

## 0.8.2: Fixes for Claude prompt caching, Hi-Res Pass and Remake

Fixes for Claude prompt caching, Hi-Res Pass and Remake. The prompt nodes no longer return a cached prompt written under older rules, so the first run of each one calls Claude again. Hi-Res Pass keeps a strength mask that is already on the latent. Remake Chunked Sampler and Remake Prompt take an optional fps and stop on footage that isn't 24 fps. Fast Sampling uses INT8 attention and Sol-Attn only on devices that can run them. Load the new copies of examples 07 and 11.

### Before you update

- The first run of each Claude prompt node calls Claude again instead of reusing a prompt cached by an earlier version, because the cache keys changed.
- Load the new copies of examples 07 and 11. They pass the video's frame rate to both Remake nodes and repaint at the shot's aspect ratio. Their results don't change.
- Some warnings that used to show a green status dot now show amber.

### Fixed

- **Context-IR Prompt**, **Remake Prompt** and **H3-Image Prompt** no longer return a prompt cached before the writer's rules changed. The cache key now covers the whole request Claude gets.
- **Hi-Res Pass** keeps a strength mask that's already on the latent, and its report says when frame 0 follows the mask.
- **Remake Chunked Sampler** and **Remake Prompt** take an optional `fps` and stop on footage that isn't 24 fps. The sampler also warns when a pinned picture's shape differs from the shot's, or when `sigmas` is the other task's schedule.
- **Fast Sampling** applies INT8 attention and Sol-Attn only on a device that can run them, and its report says why when they don't run, for example on Apple Silicon. The README lists which GPUs get the speedup.
