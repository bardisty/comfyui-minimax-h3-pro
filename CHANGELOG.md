# Changelog

What changed in each MiniMax H3 Pro release, newest first. Each release's [GitHub release page](https://github.com/bardisty/comfyui-minimax-h3-pro/releases) shows the same notes, with the list of merged pull requests under them. Releases before 0.8.2 are only on that page.

## 0.12.1: Example 12 without KJNodes

Example 12 no longer needs KJNodes, though it still needs FilmComp. Open it again from Templates to get the new version, which uses ComfyUI's hidden links and gives the same result. Saved workflows keep working, but earlier copies of Example 12 still need KJNodes.

### Before you update

- **Open Example 12 again from Templates** if you want the version without KJNodes. It still needs FilmComp, and its result is unchanged.
- **Saved workflows** need no changes. Copies of Example 12 saved earlier keep working, but they still need KJNodes.

### New

- **Example 12** replaces its Set and Get nodes with ComfyUI's hidden links, shrinking the workflow from 343 nodes to 125. A name beside an input or output, such as `PLATE`, is a hidden link. Hover over it to see the wire. ComfyUI older than 0.48 repeats the name for each link, but the workflow runs the same.

## 0.12.0: Faster hi-res and Remake retries, clips at any frame rate and a dependable local writer

Changing the hi-res size no longer renders pass 1 again, long Remake shots can be checked and fixed one window at a time, and clips at any frame rate now work. The local prompt writer saves prompts to disk and retries when dialogue is missing. Open the examples again from Templates to get the new nodes. Saved workflows still load and run, but type any Remake re-roll into window_seeds again.

### Before you update

- **Open the examples again from Templates** to get the new nodes. Older copies keep working, but changing `hires_scale` in them still renders pass 1 again.
- **Re-enter saved Remake re-rolls.** On **Remake Chunked Sampler**, `window_seeds` replaces `rerender_window` and `rerender_seed`, and saved re-rolls aren't carried over. If window 2 used seed 900, type `2:900`. If you run a workflow with this node through the API, export it again.
- **Expect some runs to stop earlier.** Runs now stop if the local writer returns an incomplete prompt or leaves out all of your dialogue. Before, they rendered anyway. The local writer also asks you to add the language, such as `[French]`, when it can't tell which one a dialogue line is in. A hi-res Turbo preset without its LoRA stops when you press Run instead of after pass 1.

### New

- **Hi-Res Size** sets the size of the second pass separately from pass 1, so changing `hires_scale` reruns only the hi-res pass. Examples 01, 02, 04, 05, 06, 08 and 10 use it.
- **Video to 24 fps** goes after **Load Video** and converts clips from other frame rates, including phone clips whose frame rate changes as they play. Picture and sound stay in sync. Examples 06, 07, 10 and 11 use it.
- **Remake Chunked Sampler** lets you give individual windows their own seeds in `window_seeds`, such as `2:900, 3:901`. Set `windows_to_render` to 1 to check the look before rendering the rest. It picks the swap or edit schedule from the prompt, so `sampler` and `sigmas` are optional. While it renders, it shows any warnings and about how much time is left.
- **Local prompt writer** turns its loader on automatically when you choose `local LLM (llm input)`. It saves prompts to disk, so a rerun or restart reuses them without loading the model again.
- **Context-IR Prompt**, **H3-Image Prompt** and **Remake Prompt** now include Claude Opus 5.6 and Sonnet 5.6. New nodes default to Sonnet 5.6. Saved workflows keep their model, and cached prompts aren't charged again.
- **Models in subfolders** are matched by file name when you open a workflow, so ComfyUI stops offering to download files you already have.
- **Examples** list the output file names in the **Parameters** tab. To check a prompt before rendering, select the green **Prompt** node and press its play button.

### Fixed

- **Context-IR Prompt** tries up to three times with a local LLM when dialogue is missing or out of order, and adds H3's speech tags when the model leaves them out. It also warns when dialogue is too long for the clip, and no longer reports missing lines for a finished prompt you paste in.
- **Run reports** now show why a node failed right on the node itself.
- **Fast Sampling** gives the real reason when it can't run at full speed, such as a PyTorch build older than cu130, instead of blaming the GPU.
- **Claude prompt writers** show only the API's message when a request fails, and read replies correctly when a fallback Claude model takes over.

## 0.11.0: Safer Fast Sampling, Remake under --gpu-only and ComfyUI 0.45 or newer

This update fixes garbled Fast Sampling video on low-VRAM setups, a Remake Chunked Sampler crash under --gpu-only, and smaller issues from a full review of the pack. The pack now needs ComfyUI 0.45.0 or newer and logs a warning at startup on older versions. Saved workflows load and run as before.

### Before you update

- **Update ComfyUI to 0.45.0 or newer** first. Older builds lack parts of ComfyUI used by the local prompt writers, Fast Sampling and Generate Character References. On an older version, the pack still loads but logs a warning.
- **Leave saved workflows as they are.** They need no changes.
- **Expect slower runs from Generate Character References** when you connect it after Stopwatch, a hook LoRA or another node that wraps the model. It now renders views one at a time instead of skipping those nodes.

### Fixed

- **Fast Sampling** no longer garbles video after the first chunk on low-VRAM setups, such as `--novram` on AMD ROCm or a single offload stream. It now works with Apply MiniMax H3 Fun ControlNet ahead of it, and setting it to `off (stock)` removes all of its speed patches even after a ControlNet. Feathered audio masks no longer stop the run.
- **Remake Chunked Sampler** runs under `--gpu-only` instead of stopping at the first window. It warns when `rerender_window` is past the last window and splits prompts when `---` lines use Windows line breaks.
- **Remake Prompt** skips windows that haven't been sent to Claude yet when you cancel. Before, most windows of a long shot were still written and billed. When a shot is shorter than its window, it describes the shot only up to its last frame. A malformed `pins` value now produces a clear error message.
- **Generate Character References** applies Stopwatch, EasyCache and hook LoRAs to every view and accepts the largest seed. After a failed batch, it cleans up before retrying one view at a time.
- **Frames to AV Latent** accepts single-frame and four-dimensional masks, and it cuts a long soundtrack to the clip's length before encoding. When `audio_vae` is connected without `audio`, it freezes real silence instead of an empty latent.
- **Image to Video** cuts `drive_audio` to the clip's length before encoding and pads a short track with real silence.
- **H3-Image Prompt** handles local LLM replies that include extra braces, thinking tags or a nested object, and asks you to retry when a reply is blank or cut off.
- **Context-IR Prompt**, **H3-Image Prompt** and **Remake Prompt** base the Claude cost line on the model that answered. They also read key files saved as UTF-16 or with a byte order mark, and name other key file problems instead of reporting a connection error.
- **Region Hi-Res Latent** stops with a clear message when its footage has a plain noise mask.
- **Run reports** show negative identity scores and missing prompt sections in red.
- **Race Results** centers its captions on older Pillow versions.
- **Example 04** links to the original carriage shot again.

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
