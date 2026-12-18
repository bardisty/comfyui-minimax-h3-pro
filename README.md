<h1 id="top" align="center"><img src="docs/images/banner.png" alt="MiniMax H3 Pro" width="100%"></h1>

<p align="center">
  <strong>Faster MiniMax H3 sampling in ComfyUI</strong><br>
  <a href="#speed"><strong>3.3x faster</strong> at 768p from text and <strong>5.8x faster</strong> on a 2K hi-res pass</a><br>
  <sub>Time per step after the first on an RTX 5080 with 16 GB VRAM, compared with ComfyUI's default attention.<br>That's 1.1x to 1.3x faster than ComfyUI's own INT8 and sparse attention nodes.</sub>
</p>

<p align="center">
  <a href="#speed">Speed</a>&emsp;
  <a href="#install">Install</a>&emsp;
  <a href="#quick-start">Quick start</a>&emsp;
  <a href="#examples">Examples</a>&emsp;
  <a href="#models">Models</a>&emsp;
  <a href="#nodes">Nodes</a>&emsp;
  <a href="#credentials">Credentials</a>
</p>

[![The same 2K hi-res pass side by side. Stock H3 took 7 minutes 39 seconds and H3 Pro took 1 minute 23 seconds.](docs/images/race_hires.webp)](#10-race-a-2k-hi-res-pass)

<p align="center">
  <strong>7m 39s → 1m 23s</strong> for all four sampling steps, including the first, compared with ComfyUI's default attention.<br>
  <a href="examples/09_race_stock_against_pro.json">Run the 768p benchmark</a>&emsp;
  <a href="examples/10_race_a_hires_pass.json">Run the 2K benchmark</a>
</p>

## Speed

Add **Fast Sampling (H3 Pro)** to the `MODEL` wire right after **Load Diffusion Model** (`UNETLoader`). Leave `speed` on `auto`. One node covers both passes. It works with stock H3 templates, custom workflows, H3-Image and Viggle Remake.

The table shows **average time per step on an RTX 5080** with ComfyUI 0.49.2. The times leave out the first step, because it also loads the model onto the GPU.

ComfyUI also ships the same INT8 and Sol-Attn kernels as two experimental nodes, **Model Attention Backend** (set to `comfy kitchen attention`) and **Model Sparse Attention**. The table compares **Fast Sampling** with those nodes too.

| Benchmark | Stock | Stock INT8 node | Stock INT8 + sparse nodes | `dense int8` | `auto` (default) |
| --- | ---: | ---: | ---: | ---: | ---: |
| [768p from text](#09-race-stock-h3-against-h3-pro), 8 Turbo steps | 24.1 s | 12.0 s (2.0x) | 8.2 s (2.9x) | 12.1 s (2.0x) | 7.4 s (**3.3x**) |
| 768p from a first frame, 8 Turbo steps | 29.0 s | 16.1 s (1.8x) | 9.6 s (3.0x) | 13.8 s (2.1x) | 8.7 s (**3.3x**) |
| [2K hi-res pass](#10-race-a-2k-hi-res-pass), 4 Turbo steps | 104.3 s | 43.8 s (2.4x) | 21.8 s (4.8x) | 43.4 s (2.4x) | 17.9 s (**5.8x**) |
| [Viggle Remake edit](#11-change-the-world-around-a-long-shot), 480p, 6 steps | 14.3 s | 9.0 s (1.6x) | 7.0 s (2.0x) | 7.7 s (1.9x) | 5.5 s (**2.6x**) |

`auto` runs 1.1x to 1.3x faster than stock's two nodes together, and it sets its own schedule. From noise, it uses full INT8 attention for the first steps and sparse attention after that. On a hi-res pass, every step uses sparse attention. `dense int8` matches stock's INT8 node from text and at 2K. With a pinned first frame, or with the reference video in Remake, it runs 1.17x faster. SageAttention 2.2 (`--use-sage-attention`) timed within 2% of stock's INT8 node.

Try `dense int8` if fine detail looks soft, or `off (stock)` to compare with the original model. The race reports in Examples 09 and 10 come from earlier runs.

### GPU support

INT8 attention and Sol-Attn run on NVIDIA GPUs starting with the GTX 16 and RTX 20 series, and on AMD GPUs with matrix cores under ROCm (Radeon RX 7000 series or newer). On Apple Silicon (MPS) and other devices, only the fast blocks run. The speedup there is unmeasured. Check the node's report to see what's active.

### Full RTX 5080 benchmarks

The chart adds quality at 2K and timings for **Generate Character References**. Video rows show time per step after the first, as the median of up to four runs. The character reference rows show how long the whole node takes with the models already loaded.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/benchmarks_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/images/benchmarks_light.png">
  <img alt="On an RTX 5080 with ComfyUI 0.49.2, a 2K hi-res pass takes 104.3 s per step with stock attention, 21.8 s with stock's INT8 and sparse attention nodes and 17.9 s with Fast Sampling auto, 5.8x and 1.22x faster. Dense INT8 attention stays closest to stock detail. Three character views take 47.6 s as single runs or 29.4 s in one batch." src="docs/images/benchmarks_light.png">
</picture>

**What changes on screen?** At 2K, every setup keeps framing and motion. Dense INT8 attention stays closest to stock detail. Against the stock render, `dense int8`, stock's INT8 node and SageAttention all score SSIM 0.97. `auto` and stock's sparse node both score 0.88. Starting from noise at 768p can change poses and framing even with the same seed, and sparse attention also varies slightly from run to run.

## Install

Use **Python 3.10+** and a ComfyUI build with the built-in **MiniMax H3 Image to Video** node.

In **ComfyUI-Manager**, search for **MiniMax H3 Pro**, install it and restart ComfyUI. Look for **MiniMax H3 Pro** in the node library.

<details>
<summary><strong>Manual install with Git</strong></summary>

Activate ComfyUI's Python environment, then run these commands from the folder containing `ComfyUI/`.

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/bardisty/comfyui-minimax-h3-pro.git
python -m pip install -r comfyui-minimax-h3-pro/requirements.txt
```

Restart ComfyUI. The only extra Python package is `anthropic`, used by the Claude prompt writers.

</details>

<details>
<summary>ComfyUI reports <code>IMPORT FAILED</code> or Manager blocks the install</summary>

- **Import failed.** Update ComfyUI first. Check that the built-in H3 nodes are available and that you installed the requirements with ComfyUI's Python.
- **Manager blocks the install.** Versions 0.1.0 through 0.2.2 and 0.5.0 triggered Registry scan warnings for guide downloads and API key checks. Use 0.5.1 or later. If you run ComfyUI on your network and Manager still blocks a version you trust, add `minimax-h3-pro` on its own line in `ComfyUI/user/__manager/nodepack-whitelist.list`, next to `config.ini`. See [network access and credentials](SECURITY.md) before changing the allowlist.

</details>

## Quick start

[**Example 03**](#03-make-a-scene-from-text) makes a five-second comedy scene of a medieval knight ordering cotton-candy ice cream, with two speakers, parlor ambience and plucked pizzicato strings. The finished prompt is already wired in, so you can run it without an input image, an API key or a local prompt writer.

1. Open [03_make_a_scene_from_text.json](examples/03_make_a_scene_from_text.json) on the ComfyUI canvas. With a Manager install, look for `minimax-h3-pro` under **Workflow > Browse Templates**.
2. Download the five files below into `ComfyUI/models/`. The base H3 models total about **42 GB**. Leave **Write a new prompt** false and **Local prompt LLM** bypassed. The 32B text encoder is required even with a finished prompt.
3. Queue the workflow with the **Turbo LoRA 768p** preset. Look for `knight` in `ComfyUI/output/h3_pro_examples/` and [compare it with the sample](docs/images/knight.mp4).

| Folder | Download for Example 03 |
| --- | --- |
| `diffusion_models/` | [`minimax_h3_fl2va_pruned_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors) |
| `text_encoders/` | [`qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors) |
| `vae/` | [`minimax_h3_video_vae_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_int8_convrot.safetensors) |
| `vae/` | [`minimax_h3_audio_vae_fp32.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_audio_vae_fp32.safetensors) |
| `loras/` | [`minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors`](https://huggingface.co/lightx2v/Minimax-h3-Turbo/resolve/main/minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors) |

## Models

For other workflows, check the model notes on the canvas before downloading weights. **Example 02** uses `ref2va` for character references. **Example 12** uses both `fl2va` and `ref2va`. Match each Turbo LoRA to the video model and resolution.

| What | Folder in `ComfyUI/models/` | Source |
| --- | --- | --- |
| H3 video models (`fl2va`, `ref2va`), text encoder, video and audio VAEs | `diffusion_models/`, `text_encoders/`, `vae/` | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) |
| Turbo LoRAs (for Turbo presets and the Turbo hi-res pass) | `loras/` | [lightx2v/Minimax-h3-Turbo](https://huggingface.co/lightx2v/Minimax-h3-Turbo) |
| Latent upscaler (for the hi-res pass) | `latent_upscale_models/` | [LBH-123-AI/Minimax_h3_latent_Upscaler](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler) |
| H3-Image and its VAE (for character references, Examples 07, 08, 11 and 12) | `diffusion_models/`, `vae/` | [Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image) |
| Viggle Remake swap and edit LoRAs (Examples 07, 11 and 12) | `loras/` | [Viggle/Viggle-Remake](https://huggingface.co/Viggle/Viggle-Remake) (the `comfyui/` folder) |
| SAM 3.1 Multiplex for tracking in Example 12 | `checkpoints/` | [Comfy-Org/sam3.1](https://huggingface.co/Comfy-Org/sam3.1) |
| Local vision LLM such as `qwen3vl_8b_fp8_scaled` (to write prompts without Claude) | `text_encoders/` | [Comfy-Org/Boogu-Image](https://huggingface.co/Comfy-Org/Boogu-Image) |

### Extra node packs

[Photo Finish](https://github.com/bardisty/comfyui-photo-finish) adds optional identity scores in Example 02. Example 08 uses Photo Finish for keyframe approval and [FilmComp](https://github.com/bardisty/comfyui-filmcomp) for ProRes export. Example 12 uses FilmComp and [KJNodes](https://github.com/kijai/ComfyUI-KJNodes).

## Examples

MiniMax H3 Pro builds on ComfyUI's native H3 nodes. Fit a photo without stretching it, lock the first frame, and refine the shot at 2K without changing the audio. Bring a finished prompt or have Claude or a local vision model write one from your idea and keyframes.

Select a thumbnail for the walkthrough or **JSON** for the workflow. Each example copies its [sample media](examples/media) into `ComfyUI/input/` as it opens, from the template browser or a dragged-in JSON. A file that's already there is left as it is. The template browser opens an example zoomed out to show the whole graph, so zoom in on the note at its top left (**Read me**, or **Start here** in Example 12) first: it lists the files, models and settings the example needs.

<table>
  <tr>
    <td align="center" width="33%">
      <a href="#01-animate-an-old-photo"><img src="examples/01_animate_an_old_photo.jpg" alt="Animate a photo"><br><strong>01. Animate a photo</strong></a><br>
      <a href="examples/01_animate_an_old_photo.json">JSON</a>
    </td>
    <td align="center" width="33%">
      <a href="#02-keep-faces-through-a-cut"><img src="examples/02_keep_faces_through_a_cut.jpg" alt="Keep faces through a cut"><br><strong>02. Keep faces through a cut</strong></a><br>
      <a href="examples/02_keep_faces_through_a_cut.json">JSON</a>
    </td>
    <td align="center" width="33%">
      <a href="#03-make-a-scene-from-text"><img src="examples/03_make_a_scene_from_text.jpg" alt="Make a scene from text"><br><strong>03. Make a scene from text</strong></a><br>
      <a href="examples/03_make_a_scene_from_text.json">JSON</a>
    </td>
  </tr>
  <tr>
    <td align="center" width="33%">
      <a href="#04-fill-the-gap-between-two-frames"><img src="examples/04_fill_the_gap_between_frames.jpg" alt="Connect two frames"><br><strong>04. Connect two frames</strong></a><br>
      <a href="examples/04_fill_the_gap_between_frames.json">JSON</a>
    </td>
    <td align="center" width="33%">
      <a href="#05-make-a-photo-speak-a-recording"><img src="examples/05_make_a_photo_speak.jpg" alt="Sync lips to a recording"><br><strong>05. Sync lips to a recording</strong></a><br>
      <a href="examples/05_make_a_photo_speak.json">JSON</a>
    </td>
    <td align="center" width="33%">
      <a href="#06-add-a-hi-res-pass-to-a-finished-video"><img src="examples/06_hires_pass_on_a_video.jpg" alt="Refine a finished video"><br><strong>06. Refine a finished video</strong></a><br>
      <a href="examples/06_hires_pass_on_a_video.json">JSON</a>
    </td>
  </tr>
  <tr>
    <td align="center" width="33%">
      <a href="#07-animate-a-new-character-through-a-long-shot"><img src="examples/07_new_character_long_shot.jpg" alt="Replace a character"><br><strong>07. Replace a character</strong></a><br>
      <a href="examples/07_new_character_long_shot.json">JSON</a>
    </td>
    <td align="center" width="33%">
      <a href="#08-make-a-film-shot-from-text"><img src="examples/08_make_a_film_shot_from_text.jpg" alt="From keyframe to 2K"><br><strong>08. From keyframe to 2K</strong></a><br>
      <a href="examples/08_make_a_film_shot_from_text.json">JSON</a>
    </td>
    <td align="center" width="33%">
      <a href="#09-race-stock-h3-against-h3-pro"><img src="examples/09_race_stock_against_pro.jpg" alt="Benchmark 768p"><br><strong>09. Benchmark 768p</strong></a><br>
      <a href="examples/09_race_stock_against_pro.json">JSON</a>
    </td>
  </tr>
  <tr>
    <td align="center" width="33%">
      <a href="#10-race-a-2k-hi-res-pass"><img src="examples/10_race_a_hires_pass.jpg" alt="Benchmark a 2K pass"><br><strong>10. Benchmark a 2K pass</strong></a><br>
      <a href="examples/10_race_a_hires_pass.json">JSON</a>
    </td>
    <td align="center" width="33%">
      <a href="#11-change-the-world-around-a-long-shot"><img src="examples/11_change_the_world_around_a_shot.jpg" alt="Change the setting"><br><strong>11. Change the setting</strong></a><br>
      <a href="examples/11_change_the_world_around_a_shot.json">JSON</a>
    </td>
    <td align="center" width="33%">
      <a href="#12-composite-santa-back-into-the-film"><img src="examples/12_santa_swap_and_film_composite.jpg" alt="Composite a character"><br><strong>12. Composite a character</strong></a><br>
      <a href="examples/12_santa_swap_and_film_composite.json">JSON</a>
    </td>
  </tr>
</table>

<details>
<summary><strong>Compare model requirements and render times</strong></summary>

Times are from an RTX 5080 with 16 GB VRAM and 64 GB system RAM. All twelve workflows now use **Fast Sampling** on `auto`, but the runs below used different settings.

- **01, 02, 04 and 05** predate `auto` acceleration.
- **03 and 06** ran on `auto`.
- **07 and 11** include a cold start on `auto` and about a minute for Claude to write the prompts.
- **08** ran at `dense int8` speed.
- **09 and 10** include both stock and `auto` runs.

| Example | Extras beyond base H3 models | Prompt writer | Time |
| --- | --- | --- | ---: |
| [01. Animate a photo](#01-animate-an-old-photo) | Upscaler, fl2v Turbo | Claude or local | 14 min |
| [02. Keep faces through a cut](#02-keep-faces-through-a-cut) | H3-Image, upscaler, ref2v Turbo | Claude or local | 27 min |
| [03. Make a scene from text](#03-make-a-scene-from-text) | fl2v Turbo | None | 2 min (models loaded) |
| [04. Connect two frames](#04-fill-the-gap-between-two-frames) | Upscaler, fl2v Turbo | Claude or local | 16 min |
| [05. Sync lips to a recording](#05-make-a-photo-speak-a-recording) | Upscaler, fl2v Turbo | Claude or local | 20 min |
| [06. Refine a finished video](#06-add-a-hi-res-pass-to-a-finished-video) | Upscaler, fl2v Turbo | None | 3 min |
| [07. Replace a character](#07-animate-a-new-character-through-a-long-shot) | H3-Image, Remake swap | Claude or local | 5 min |
| [08. From keyframe to 2K](#08-make-a-film-shot-from-text) | H3-Image, upscaler, Photo Finish, FilmComp | Claude or local | 19 min |
| [09. Benchmark 768p](#09-race-stock-h3-against-h3-pro) | fl2v Turbo | None | 6 min |
| [10. Benchmark a 2K pass](#10-race-a-2k-hi-res-pass) | Upscaler, fl2v Turbo | None | 11 min |
| [11. Change the setting](#11-change-the-world-around-a-long-shot) | H3-Image, Remake edit | Claude or local | 5 min |
| [12. Composite a character](#12-composite-santa-back-into-the-film) | H3-Image, Remake swap, ref2v Turbo, SAM 3.1, FilmComp, KJNodes | Claude or local | Varies by pass |

</details>

<details>
<summary>Node colors and keyboard shortcuts</summary>

| Node color | What it does |
| --- | --- |
| **🔵 Blue** | Adjust these settings for your own shot. |
| **🟢 Green** | Check temporary previews and comparisons. |
| **🔴 Red** | Save files to the output folder, including masters and review copies. |
| **🟠 Orange** | Run the sampler to generate or refine the result. |
| **⚫ Black** | Load models and weights. |
| **⚙️ Gray** | Process frames or route data between steps. |
| **🟤 Brown** | Read setup instructions and troubleshooting tips. |

Use <kbd>Ctrl</kbd>+<kbd>M</kbd> to mute or enable a preview and <kbd>Ctrl</kbd>+<kbd>B</kbd> to toggle bypass on a selected loader.

</details>

Examples **03, 06, 09 and 10** run without an API key. The other examples use Claude by default and may send text, sample frames and reference images to Anthropic. [Set up Claude or switch to a local writer](#credentials) before queueing.

### 01. Animate an old photo

[Workflow JSON](examples/01_animate_an_old_photo.json)&emsp;[Ship deck](examples/media/ship_deck_couple_1930s.jpg)&emsp;[All examples](#examples)

<p align="center">
  <a href="docs/images/ship_deck.mp4"><img src="docs/images/hero.webp" width="560" alt="A photograph of a couple on a ship's deck comes to life. He speaks and she turns toward him."></a><br>
  <a href="docs/images/ship_deck.mp4">Watch with sound</a>
</p>

A man turns to the woman beside him and says, “We'll see the harbor lights tonight.” **Canvas & Timing** fits the photograph to `960x768` and snaps 5 seconds to 124 frames on H3's grid. **Context-IR Prompt** sends your scene idea, one line of dialogue, and the photo to Claude, which writes the full structured prompt for about 7 cents.

**Image to Video** locks frame 0 to the original photograph so the clip opens on the couple exactly as framed on the canvas. Pass 1 renders in 30 steps at 768p, then **Hi-Res Pass** refines the video at `1440x1152` in 4 Turbo steps while keeping pass 1's audio untouched.

![The man's face in pass 1, enlarged, and after the Hi-Res Pass](docs/images/hires.jpg)

<details>
<summary>The prompt Claude wrote for this clip</summary>

```text
For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.

integrated_multimodal_description: [Shot 1] Live-action, vintage black-and-white film with fine grain and soft contrast, a medium shot frames a man and a woman seated side by side on a wooden slatted bench on the deck of an ocean liner, exactly as shown in <Picture 1>, preserving their appearance, clothing, poses, the monochrome tonality and the deck layout. On the left sits a heavyset middle-aged man with short, slicked-back dark hair and round wire-rimmed glasses, wearing a dark wool suit jacket, a pale shirt, a dark striped tie and a white folded pocket square; his right hand rests on his thigh, loosely holding a tobacco pipe with its bowl pointing toward the lower left. On the right sits a woman in a dark cloche hat fastened with a round decorative pin, short dark curls framing her cheek, a long strand of pearls, and a dark long-sleeved dress printed with small light flowers, its ruffled collar pinned with a small bow brooch at the shoulder; her hands are clasped in her lap and her eyes are lowered toward them. Behind them, the white painted superstructure of the ship rises with a round porthole and a circular emblem, a deck railing runs across the middle distance, and soft-focus passengers in suits stand along the rail on the right, while a covered dark bench and bare deck planks fill the left background. Soft, diffuse daylight falls from the upper left across their faces. The camera pushes in with small amplitude at slow speed toward the couple. The man turns his head slowly to his left, his chin lifting slightly as his gaze settles on the woman's face, and the middle-aged man with a low, warm, unhurried baritone voice (S1) says softly: <d>[English] We'll see the harbor lights tonight.</d> His thumb shifts along the pipe stem as he speaks. The woman's eyelids rise, her head turns a few degrees toward him, and her eyes meet his; the corners of her mouth draw upward into a small, closed-lip smile while her clasped fingers loosen and resettle against her lap. A sea breeze moves across the deck, lifting and rippling the printed hem of her dress over her knees and stirring the ruffle of her collar, while the pearls sway slightly against the fabric. In the background, the blurred passengers walk slowly along the rail from right to left, their dark silhouettes passing behind the railing posts. The shot ends with the man facing her, the pipe still resting in his hand, and the woman holding his gaze with her gentle smile, the black-and-white grain flickering softly across the frame.

overall_soundscape: A steady sea breeze rushes softly across the open deck while waves wash against the hull far below and the ship's engines hum low and constant. Slow footsteps of passengers tap on the wooden deck planks near the rail, faint murmuring voices drift from the background, the bench slats creak slightly as the man shifts, and the fabric of the woman's dress flutters lightly in the wind.

non_diegetic_music: N/A
```

</details>

![The workflow in ComfyUI, one row from the photo to the saved video, shown in two bands](docs/images/workflow_animate.png)

### 02. Keep faces through a cut

[Workflow JSON](examples/02_keep_faces_through_a_cut.json)&emsp;[Ship deck](examples/media/ship_deck_couple_1930s.jpg)&emsp;[All examples](#examples)

Cutting from a two-shot to a close-up forces H3 to invent facial detail from angles the source photo doesn't show. This 6.6-second workflow generates reference portraits first. **Generate Character References** uses H3-Image to render front and three-quarter views of both people on a plain backdrop, and tones them black and white automatically so `ref2va` doesn't inject color into the close-up.

**Image + References to Video** feeds the `ref2va` model the source photo as `<Picture 1>` and the four generated views as `<Picture 2>` through `<Picture 5>`. **Context-IR Prompt** switches to `ref2va`'s multi-reference format so the prompt cites each reference by number.

![Front and three-quarter views of the man and the woman, with their identity scores](docs/images/references.jpg)

![The couple on the deck, then a cut to a close-up of the woman smiling](docs/images/example_cut.webp)

[Watch with sound](docs/images/ship_deck_cut.mp4).

### 03. Make a scene from text

[Workflow JSON](examples/03_make_a_scene_from_text.json)&emsp;[All examples](#examples)

A 5-second deadpan comedy scene made from text alone: a stern medieval knight in plate armor orders cotton-candy ice cream at a sunlit retro parlor, with two speakers, armor clinks, parlor ambience and plucked pizzicato strings. With no input image connected, **Canvas & Timing** creates a `16:9` 768p canvas. **Finished prompt (no API key)** feeds the structured prompt straight into **Image to Video**, so you can queue immediately without an API key or prompt LLM. Rendering uses the Turbo preset (Turbo LoRA, 8 steps). Dropping to 4 steps cuts render time further, though speech starts to slur.

![A scoop-shop worker offers a cotton-candy ice cream cone to a stern medieval knight in plate armor across a sunlit mint-tiled parlor counter](docs/images/knight.webp)

[Watch with sound](docs/images/knight.mp4). The worker asks, "Want rainbow sprinkles on the cotton candy?" and the knight answers, "Obviously. I am not a barbarian."

Beside the finished prompt box sits a **Context-IR Prompt** node already filled in with the three-sentence idea, two dialogue lines and music note that Claude used to write this prompt. It runs only when **Write a new prompt** is true. To build your own scene, edit those fields and set **Write a new prompt** to true. Small local vision models work here too, though in testing Qwen3-VL 8B and Qwen3.5 9B sometimes added unrequested cuts or dropped dialogue lines. Read the lint report on the node before committing to a render.

### 04. Fill the gap between two frames

[Workflow JSON](examples/04_fill_the_gap_between_frames.json)&emsp;[First frame](examples/media/paris_carriage_1950_first.jpg)&emsp;[Last frame](examples/media/paris_carriage_1950_last.jpg)&emsp;[All examples](#examples)

Give H3 the first and last frames of a 1950 clip to guide a 124-frame shot. The couple rides through Paris in an open car. In the original footage, she looks out at the street, turns to laugh with him, and looks away again.

**Context-IR Prompt** sees both frames and has Claude write an `fl2va` prompt describing how the scene gets from the first frame to the last (about 8 cents). **Image to Video** locks frame 0 to the first frame. The last frame guides the ending, which can differ slightly from the original. **Hi-Res Pass** re-applies both frames at the larger canvas size.

![H3's video from the two frames, next to the real 1950 shot](docs/images/example_gap.webp)

[Watch H3's version with sound](docs/images/paris_carriage.mp4). H3 generates the audio too, including the car engine, street ambience, and her laugh. The original 1950 shot is in [FilmComp](https://github.com/bardisty/comfyui-filmcomp)'s examples, where Example 05 replaces the young man with an older one.

### 05. Make a photo speak a recording

[Workflow JSON](examples/05_make_a_photo_speak.json)&emsp;[Portrait](examples/media/cabinet_card_woman_1890.jpg)&emsp;[Recording](examples/media/hope_is_the_thing_librivox.mp3)&emsp;[All examples](#examples)

An 1890 cabinet card portrait recites the opening line of Emily Dickinson's "Hope is the Thing with Feathers" using a LibriVox recording. **Trim Audio Duration** cuts the target line out of the full track because H3 always starts audio at `0:00`.

**Image to Video** encodes the recording from `drive_audio` and masks it out of denoising. H3 animates her mouth to match the original voice. Putting the same line in **Context-IR Prompt**'s `dialogue` field makes sure the prompt describes the exact words being spoken (about 7 cents with Claude).

![The cabinet card, then the woman reciting the line](docs/images/example_speak.webp)

[Watch with sound](docs/images/hope.mp4). Her lips close on the "p" in "perches" and round on the "w" in "without" and "words", right where Whisper places those words in the recording.

To use your own recording, load the audio file, trim it to the part you want, match `seconds` on **Canvas & Timing** to that length, and paste the spoken words into `dialogue`.

### 06. Add a hi-res pass to a finished video

[Workflow JSON](examples/06_hires_pass_on_a_video.json)&emsp;[Knight clip](examples/media/knight_turbo.mp4)&emsp;[All examples](#examples)

Test ideas at 768p and refine only the take you keep. This workflow loads Example 03's saved Turbo render, encodes its frames and audio into H3's latent with **Frames to AV Latent**, and runs 4 Turbo steps in **Hi-Res Pass** with the audio frozen. It reuses Example 03's finished prompt (with **Context-IR Prompt** beside it, which runs only when **Write a new prompt** is true), so no API key is needed.

![A crop of the knight's helmet and chainmail from example 03's Turbo render enlarged 1.5x, next to the same frame after the hi-res pass](docs/images/refine.jpg)

*A shows the original at delivery size. B shows the hi-res result.*

**Frames to AV Latent** takes any frame count at 24 fps. It pads up to H3's `17k+5` grid by repeating the last frame, and **Image From Batch** trims the decoded video back to its original length.

**Use your own video**

1. Keep the source video at 24 fps and set `seconds` on **Canvas & Timing** to match its length.
2. Provide the prompt that generated the video (or write one describing it), because the hi-res pass follows the prompt alongside the input frames.
3. If the clip started from a still photo, connect that photo to `first_frame` on **Canvas & Timing**, wire its `first_frame` output to **Context-IR Prompt** and **Image to Video**, wire `hires_first_frame` to **Hi-Res Pass**, and turn `lock_first_frame` on in **Hi-Res Pass** so frame 0 stays locked to the photo.

### 07. Animate a new character through a long shot

[Workflow JSON](examples/07_new_character_long_shot.json)&emsp;[Dancer clip](examples/media/dancer_1949.mp4)&emsp;[All examples](#examples)

This workflow turns a dancer in a 12-second (294-frame) clip from 1949 into a man dressed as Santa Claus. H3-Image repaints frame 72 with Santa in the dancer's pose, and [Viggle Remake](https://huggingface.co/Viggle/Viggle-Remake) carries that character through the original shot's motion.

- **Windows.** On a 16 GB card, **Remake Chunked Sampler, latent hold** splits the shot into three 124-frame windows with 39 frames of overlap.
- **Motion across joins.** Each new window starts with a 17-frame cycle of the previous window's raw latent, taken before the tail where quality drops.
- **Prompts.** Timestamps restart at each window. Separate the prompt parts with lines containing only `---`, or give **Remake Prompt** a one-line description of the change. It sends the repaint and a contact sheet for each window to Claude or a local vision LLM. All three prompts cost about 25 cents with Claude in this example.
- **Requirements.** Use the stock H3 and H3-Image models plus the Remake swap LoRA. No other node pack is required.

![The 1949 dancer next to the Santa Claus that Viggle Remake rendered in her place](docs/images/example_viggle.webp)

[Watch with sound](docs/images/santa.mp4). Faces this small in wide shots come out soft. [Example 12](#12-composite-santa-back-into-the-film) composites Santa back onto the original footage and offers a tracked face pass.

### 08. Make a film shot from text

[Workflow JSON](examples/08_make_a_film_shot_from_text.json)&emsp;[All examples](#examples)

Two lines describe the opening frame and what happens next. Approving the still first lets you settle the composition and likeness before spending time on video generation.

1. **Generate the keyframe.** **H3-Image Prompt** expands the still caption. H3-Image renders it at native 16 MP (`5344x3008`) in under a minute on the test machine. This avoids the synthetic eyes and hard sharpening seen in 4 MP drafts.
2. **Review the still.** [Photo Finish](https://github.com/bardisty/comfyui-photo-finish)'s **QA Gate** pauses the run. Try new seeds until the face and framing look right, then approve the image.
3. **Render the shot.** **Context-IR Prompt** reads the keyframe and writes the prompt with the spoken line. **Image to Video** locks frame 0 to the keyframe and renders five seconds of video with sound at 768p using Quality (30 steps).
4. **Refine at 2K.** **Hi-Res Pass** uses the base `fl2va` model at `2016x1152` with 12 `euler` steps, denoise `0.45` and no Turbo LoRA. It preserves the full-resolution keyframe and first-pass audio. Here, `euler` avoids the sharpening halos seen with `res_multistep` while preserving skin texture and motion.
5. **Export.** [FilmComp](https://github.com/bardisty/comfyui-filmcomp)'s **Write Video** saves a 10-bit ProRes 422 HQ master alongside the MP4.

![A street-food cook tosses noodles in a flaring wok at a night market, then looks up at the camera and speaks](docs/images/wok.webp)

[Watch with sound](docs/images/wok.mp4). She says, "Thirty seconds on the fire. Any longer and they go soft."

To inspect the first pass, select **Before the 2K pass** and press <kbd>Ctrl</kbd>+<kbd>M</kbd>. It starts muted to skip the extra decode.

If you need 4K delivery, upscale the 2K ProRes master with a temporal video upscaler such as FilmComp's **Topaz Video Upscale** or NVIDIA RTX Video Super Resolution. Single-step diffusion upscalers like SeedVR2 do well on stills and static textures, but they add an animated-painting crawl to moving faces.

### 09. Race stock H3 against H3 Pro

[Workflow JSON](examples/09_race_stock_against_pro.json)&emsp;[All examples](#examples)

Run Example 03's five-second knight prompt twice with the same seed and `1344x768` canvas to measure the speedup on your GPU.

- **Both branches** use the Turbo LoRA loader, **ModelSamplingMiniMaxH3** at shift `6/3`, **BasicScheduler** and **KSamplerSelect** set to `euler`.
- **Top (stock)** sends the shifted model through **BasicGuider** and **SamplerCustomAdvanced**.
- **Bottom (H3 Pro)** adds **Fast Sampling** with `speed` set to `auto` before the guider.

**Stopwatch** sits just before each guider and measures only the sampling call, excluding loaders and VAE decoding. The first branch still pays for loading weights onto the GPU during step 1. **Race Results** shows both totals, compares speed from step 2 onward and creates a labeled side-by-side video.

**RTX 5080 results (stock ran first)**

```text
stock: 8 steps in 3:36 (first step 28.2 s, then 26.8 s/step)
H3 Pro: 8 steps in 1:10 (first step 13.3 s, then 8.0 s/step)
H3 Pro sampled 3.3x faster than stock per step after the first (3.1x in total)
```

![Side-by-side 768p knight render: stock nodes in 3:36 on the left, H3 Pro in 1:10 on the right](docs/images/race.webp)

Even on the same seed, INT8 quantization and sparse attention nudge the 8 denoising steps onto a different trajectory from pure noise. Expect two distinct takes of the same shot with either `auto` or `dense int8`. Change the seed on **RandomNoise** whenever you want a fresh race. If you switch `speed` on **Fast Sampling** to `dense int8`, ComfyUI reuses the cached stock branch and only re-runs the H3 Pro side.

### 10. Race a 2K hi-res pass

[Workflow JSON](examples/10_race_a_hires_pass.json)&emsp;[Knight clip](examples/media/knight_turbo.mp4)&emsp;[All examples](#examples)

Sparse attention pays off most at higher resolutions, so this race benchmarks Example 06's `2016x1152` hi-res pass (4 Turbo steps at denoise `0.3`) on Example 03's saved knight clip. Opening the example copies the clip into `ComfyUI/input/`.

- **Shared input.** **Frames to AV Latent** encodes the clip and audio. **MiniMax H3 Latent Upscale With Model** scales the latent 1.5x, then **Hi-Res Pass** freezes the audio. Both branches use this prepared latent because stock ComfyUI lacks a joint H3 encoder for existing video and audio.
- **Both branches** use the Turbo LoRA, **ModelSamplingMiniMaxH3** at shift `12/3`, **BasicScheduler** at 4 steps and denoise `0.3`, and `res_multistep`.
- **Top (stock)** runs that setup unchanged.
- **Bottom (H3 Pro)** adds **Fast Sampling** with `speed` set to `auto` before the guider.

**RTX 5080 results (H3 Pro ran first)**

```text
stock: 4 steps in 7:39 (first step 1:55, then 114.8 s/step)
H3 Pro: 4 steps in 1:23 (first step 24.7 s, then 19.4 s/step)
H3 Pro sampled 5.9x faster than stock per step after the first (5.5x in total)
```

![Side-by-side 2K hi-res pass: stock nodes in 7:39 on the left, H3 Pro in 1:23 on the right](docs/images/race_hires.webp)

Because the pass starts from an existing latent at denoise `0.3`, both renders keep the same framing and motion and differ only in fine surface detail. As in Example 09, switching `speed` on **Fast Sampling** lets you compare `dense int8` without re-running the stock branch.

### 11. Change the world around a long shot

[Workflow JSON](examples/11_change_the_world_around_a_shot.json)&emsp;[Santa clip](examples/media/santa_1949.mp4)&emsp;[All examples](#examples)

Example 07 replaces the dancer. Here, Santa keeps his performance as the summer lawn becomes a snowy winter evening. Snow covers the lawn, hedges and roof, and warm light fills the windows under a gray sky.

- **Source.** Opening the example copies the linked Santa clip into `ComfyUI/input/`, so you can skip running Example 07.
- **Edit.** Use Viggle Remake's edit LoRA and describe the setting, weather, lighting or objects you want to change. Keep `task` set to `edit (objects, setting, weather, light)`.

**How the shot is built**

1. H3-Image repaints frame 84 as the snowy evening. Santa faces the camera with his arms spread wide in this frame. A blurred mid-swing reference can lead to distorted arms.
2. **Remake Prompt** writes each window's prompt from a one-line idea using Claude or a local vision LLM (about 25 cents with Claude). With `task` set to edit, the old setting is marked replaced and the new one is defined from the repaint.
3. **Remake Chunked Sampler** renders the three overlapping windows with the edit LoRA and its own 6-step schedule.

Because Remake copies the motion from the source shot, it changes static elements best. Things that move on their own, like falling snow, come out faint.

![Example 07's Santa on the summer lawn next to the same shot as a snowy winter evening](docs/images/example_snow.webp)

[Watch with sound](docs/images/snow.mp4).

### 12. Composite Santa back into the film

[Workflow JSON](examples/12_santa_swap_and_film_composite.json)&emsp;[Dancer clip](examples/media/dancer_1949.mp4)&emsp;[All examples](#examples)

Keep the dancer’s original surroundings while replacing her with Santa. FilmComp removes the dancer, composites Santa onto the clean background and adds his shadow. An optional pass tracks and refines his face.

![Cleanup coverage and the finished Santa](examples/12_santa_swap_and_film_composite.jpg)

[Watch the finished composite with sound](docs/images/santa_filmcomp.mp4). The shot keeps the original 640x480 framing, all 294 frames and the 24 fps timing.

Opening the example copies `dancer_1949.mp4` into `ComfyUI/input/`. Install [FilmComp](https://github.com/bardisty/comfyui-filmcomp) with frame holdouts and monochrome print matching, plus [KJNodes](https://github.com/kijai/ComfyUI-KJNodes). The [FilmComp Example 09 guide](https://github.com/bardisty/comfyui-filmcomp#09-advanced-character-replacement-with-minimax-h3) explains the matte and shadow choices.

Use FilmComp 0.4.0 or later and MiniMax H3 Pro 0.9.0 or later. Restart ComfyUI after updating. Check for the `cleanup` output on Temporal Clean Plate in 08 and the `face_mask` input on Detail Composite in 13.

<details>
<summary><strong>Adapt the workflow to your own footage and choose an export resolution</strong></summary>

1. In 01, load one short, continuous take at a constant frame rate. A mostly static background with small camera shifts works best. Check timing if the clip isn't 24 fps.
2. Replace the sentence in **Change the character here**. For example, “Turn the man leaning on the tree into a park ranger.”
3. Pick a clear reference frame, counting from zero. This sets the camera reference, repaint, swap pin, head reference and comparison frame.
4. Turn off **Replace ground and shadow** and **Use face exclusions** until you've adapted the ground matte in 09 and the frame ranges in 13. Set **Match monochrome print** independently for your footage.
5. Choose a new output prefix in 16.

**Working resolution and delivery**

- **Working resolution** sets the short edge during decode. At the default 720p, 16:9 footage at 1080p or UHD becomes 1280x720 for tracking, generation and previews. Several frame batches share memory, so try 480p or a shorter take if memory is tight.
- `prevent_upscaling` keeps smaller clips at their original size. The dancer stays at 640x480.
- `deliver_at_source_resolution` makes the writer reread larger originals one frame at a time for the master and review copy. The original background stays intact outside the replacement, cleanup and enabled ground mask. Generated regions retain working-size detail. Keep the source available until both files finish writing. Turn this setting off for working-size exports.

</details>

<details>
<summary><strong>Configure Claude or the local prompt writer</strong></summary>

**Claude (default)** sends sample frames and reference images to Anthropic. [Set up credentials](#credentials) before running. API charges may apply.

**To write prompts locally**

1. Put [Qwen3-VL 8B](https://huggingface.co/Comfy-Org/Boogu-Image/resolve/main/text_encoders/qwen3vl_8b_fp8_scaled.safetensors) in `ComfyUI/models/text_encoders/`.
2. In 05, select **Optional local writer** and press Ctrl+B to enable it.
3. Set `provider` to `local LLM (llm input)` on both prompt writers in 05 and 11.

</details>

<details>
<summary><strong>Check the swap, clean plate and face pass by section</strong></summary>

Read across each row. All the nodes are on the canvas. Matching Set and Get names carry data between sections.

1. **01 to 04**. Check the yellow removal mask and the repaint. Tracking defaults to one person. If it selects the wrong person, adjust the SAM text in 02 and check the rendered track in 07 too. The repaint keeps the shot's aspect ratio subject to model rounding.
2. **05 to 06**. Remake Prompt reads the footage and repaint and writes each window's prompt. Inspect the text and raw swap here. To correct a window, copy the generated text, disconnect the sampler’s prompt input and paste the edited text there. Keep the pins and window lengths connected.
3. **07 to 09**. Check the clean plate and matte in 08a. **Replace ground and shadow** adds a full-width lawn to carry Santa's shadow. With it off, inspect the ground for old shadows and design a separate ground matte if needed.
4. **10 to 14**. Context-IR writes the close-up prompt from the idea, head reference and full repaint. Compare the tracked face pass with the base composite before finishing.
5. **15 to 16**. Check the finishing mask and watch the restored move. FilmComp writes ProRes and H.264 with the original sound under `ComfyUI/output/h3_pro_examples/santa_filmcomp*`.

**Inspect the composite and face pass**

Select a muted green player and press Ctrl+M to enable it.

| Section | What to inspect |
| --- | --- |
| **08a** | Watch the clean plate without the character. Compare the yellow cleanup and figure overlays. Cleanup follows the original performer and can extend beyond the replacement. |
| **10a** | Check the yellow head and face overlays, the moving crop and the grayscale refinement strength. |
| **12a** | Play the raw hi-res crop alone or compare the original crop on the left with the hi-res result on the right. The synchronized view uses extra memory. |
| **13a** | Watch the shot before finishing and inspect the blend weight. Black preserves the base composite. |
| **14** | Compare the same reference frame before (A) and after (B) face refinement, before blur and grain. |

</details>

<details>
<summary><strong>Troubleshoot identical before and after frames</strong></summary>

- Check **Refine face** in 01. Turning it off skips face tracking, the close-up prompt and the hi-res pass even with previews enabled. The swap prompt still runs and the preview shows the base composite.
- Check the tracks in 10. The whole head guides the crop and the visible face guides the blend. If the tracker picks a bystander, set **Head** to four objects. The mask intersection filters out heads outside the replacement.
- Check **Face exclusions / frame ranges** in 13. The dancer preset skips five back-facing turns. Excluded frames and empty face mattes keep the base composite.
- Check the `weight` output on **Detail Composite** at playback speed. It transfers fine luminance detail only where the face, pasted region and figure overlap. On small faces, the inset can leave little usable area.

</details>

## Nodes

All **15 nodes** appear under **MiniMax H3 Pro** with `(H3 Pro)` at the end of each name. After a run, check the node for the actual canvas size and duration, prompt warnings, acceleration settings or window boundaries. While a long node runs, the same box shows the stage it's on, such as the window **Remake Chunked Sampler** is rendering or the prompt Claude is writing.

[Canvas and prompts](#canvas-and-prompts)&emsp;[Generation](#generation-and-character-references)&emsp;[Sampling and refinement](#sampling-hi-res-and-refinement)&emsp;[Long shots](#long-shots-viggle-remake)&emsp;[Benchmarking](#benchmarking)

<img src="docs/images/nodes/chain.webp" width="944" alt="Canvas &amp; Timing wired into Context-IR Prompt after a run. Canvas &amp; Timing reads 960x768, 124 frames = 5.167 s; hi-res pass 1440x1152. Context-IR Prompt reports the task, the sound setting, the Claude tokens and cost, and the dialogue line it read.">

*Canvas & Timing and Context-IR Prompt from [Example 01](#01-animate-an-old-photo), after a run.*

### Canvas and prompts

**Canvas & Timing** fits the canvas to your image's aspect ratio and crops to fill by default. At the native setting, the short edge targets `768` px, the area tops out at `768x1344`, and both dimensions are multiples of `32`. The node snaps duration to H3's `17k+5` frame grid at 24 fps and returns matching hi-res dimensions and keyframes for the second pass.

<details>
<summary>View the Canvas &amp; Timing node</summary>

<img src="docs/images/nodes/canvas_timing.webp" width="334" alt="Canvas &amp; Timing node with first_frame and last_frame inputs, its ten canvas and keyframe outputs, and the resolution, seconds, fit, aspect_without_image and hires_scale settings">

</details>

**Context-IR Prompt** writes H3's structured prompt from an idea and your keyframes. You can also paste a finished prompt for validation.

- **Provider.** Use your own Claude key or connect a local vision LLM. The local model loads only when `provider` is local, and the node shows only that provider's settings: `claude_model` and `claude_effort` for `claude`, `temperature` and `max_tokens` for local. This node is separate from ComfyUI's paid partner node **MiniMax H3 Context IR (Prompt Enhancer)**.
- **Creative controls.** Set `sound`, `music`, `camera`, `motion` and verbatim `dialogue` to override the idea. The node enforces `sound` by setting disallowed music or soundscape fields to `N/A`.
- **Output.** Finished prompts skip generation. The node adds the alignment line and returns a lint report on every run.
- **Off switch.** With `enabled` off, the node writes nothing, makes no Claude call and skips every node after it, so a run stops there. Nodes that don't wait on it, such as the video model loaders, still run, and the next run reuses what they loaded. Example 02 wires it to **Render the video** so you can check the reference views first.
- **Checks.** Review negative phrasing, unwanted music, missing or altered dialogue, short descriptions and cut timestamps beyond the end of the clip.

<details>
<summary>View the Context-IR Prompt node</summary>

<img src="docs/images/nodes/context_ir_prompt.webp" width="444" alt="Context-IR Prompt node with its canvas, frame and llm inputs, the idea and dialogue boxes, and the provider, sound, music, camera, motion and enhance settings, and the enabled switch">

</details>

**H3-Image Prompt.** Expands a short idea into the long caption H3-Image was trained on by running MiniMax's own prompt expander instructions (`MiniMax-H3-Image-PE`) on Claude or a local LLM. Keeps quoted text, names, counts, and stated styles intact, picks one of H3-Image's aspect ratios unless you set one yourself, and outputs canvas dimensions for a draft (4 MP by default) and a hi-res pass (2x width and height, H3-Image's native 16 MP).

<details>
<summary>View the H3-Image Prompt node</summary>

<img src="docs/images/nodes/h3_image_prompt.webp" width="444" alt="H3-Image Prompt node with the idea box, aspect_ratio, megapixels, hires_scale and provider settings, and its caption and canvas size outputs">

</details>

### Generation and character references

**Image to Video** uses ComfyUI's native H3 conditioning. Leave both frame inputs disconnected for text-to-video.

- **First frame.** With `lock_first_frame` on by default, a zero denoise mask keeps the encoded first frame in the target latent. The advanced settings also expose `first_frame_strength`.
- **Lip sync.** Connect a recording to `drive_audio` and the audio VAE to `audio_vae`. H3 keeps the recording fixed and animates lips and motion to match it.

<details>
<summary>View the Image to Video node</summary>

<img src="docs/images/nodes/image_to_video.webp" width="321" alt="Image to Video node with its clip, vae, prompt, canvas and frame inputs, the drive_audio and audio_vae inputs, lock_first_frame, and the advanced first_frame_strength setting shown">

</details>

**Image + References to Video.** Feeds the `ref2va` model your first frame (`<Picture 1>`, anchored at frame 0 by default) plus up to eight character reference slots (`picture_2` through `picture_9`) so faces stay consistent across cuts and new camera angles.

<details>
<summary>View the Image + References to Video node</summary>

<img src="docs/images/nodes/image_references_to_video.webp" width="394" alt="Image + References to Video node with its first frame and picture_2 inputs, and the ref_image_size, anchor_first_frame and lock_first_frame settings">

</details>

**Generate Character References** uses H3-Image edits to create multiple views of one person from a single photo.

- **Views.** Generate up to three angles against a plain backdrop plus a side-by-side contact sheet. The views share a Qwen3-VL-32B prefix pass and batched DiT sampling to save time.
- **Identity scores.** With [Photo Finish](https://github.com/bardisty/comfyui-photo-finish) installed, FaceNet compares each view with the best-matching face in the source.
- **Tone.** The node detects black-and-white and sepia photos and matches the views to prevent color bleeding into `ref2va` footage. Override `tone` if detection gets it wrong.

<details>
<summary>View the Generate Character References node</summary>

<img src="docs/images/nodes/generate_character_references.webp" width="444" alt="Generate Character References node with its image and model inputs, three view choices, the subject and extra fields, and the advanced steps and tone settings shown">

</details>

### Sampling, hi-res, and refinement

**Fast Sampling** (`MODEL → MODEL`) accelerates H3 sampling. Place it before or after LoRAs and **ModelSamplingMiniMaxH3**. It works with **Sampling Preset**, **KSampler**, **Remake Chunked Sampler** and stock ComfyUI workflows. A single node after `UNETLoader` reads each pass's sigma schedule when sampling starts.

- `auto` (default). Early video steps from noise use full INT8 attention to establish layout and motion. Later steps and hi-res passes use sparse attention (Sol-Attn). Prompts, references and audio keep full attention. With a reference video, including Remake, only pictures and audio keep full attention. On H3-Image, it uses dense INT8 attention and fast blocks.
- `dense int8`. Turns off sparse attention and runs full INT8 attention on every step, plus the fast blocks. Switch here if `auto` softens detail on a tricky shot or you want a hi-res pass closer to stock.
- `off (stock)`. Leaves ComfyUI's stock H3 model untouched, or removes an earlier patch from **Fast Sampling**. Handy for A/B tests or troubleshooting if something looks wrong on your GPU.

See [Speed](#speed) for RTX 5080 benchmarks comparing `auto`, `dense int8`, and stock sampling, and for which GPUs get the speedup. If another node sets a custom attention backend upstream or downstream, **Fast Sampling** leaves it alone and only applies the fast blocks.

<details>
<summary>View the Fast Sampling node</summary>

<img src="docs/images/nodes/fast_sampling.webp" width="344" alt="Fast Sampling node with its model input, MODEL output, and speed setting">

</details>

**Sampling Preset** returns `model`, `sampler` and `sigmas` with the flow shift and optional Turbo LoRA for the selected H3 variant.

| Preset | Steps | Sampler | Shift | Turbo LoRA | Use |
| --- | ---: | --- | --- | --- | --- |
| Quality | 30 | `res_multistep` | 12/3 | No | High-quality generation |
| Reference | 50 | `euler` | 12/3 | No | MiniMax's reference settings |
| Draft | 20 | `res_multistep` | 12/3 | No | Quick previews with stock template settings |
| Turbo LoRA 768p | 8 | `euler` | 6/3 | Yes | Fast 768p generation |
| Turbo LoRA 544p | 8 | `euler` | 12/3 | Yes | Fast 544p generation |
| Hi-res pass, Turbo LoRA | 4 | `res_multistep` | 12/3 | Yes | Fast second pass |
| Hi-res pass, Euler | 12 | `euler` | 12/3 | No | Second pass without a LoRA |

At `0`, `steps` and `denoise` use the preset's value, which their labels show as `0: preset`. Both hi-res presets default to denoise `0.3`. Released H3 weights are CFG-distilled, so use **BasicGuider** without a negative prompt. **Fast Sampling** can go before or after **Sampling Preset**.

<details>
<summary>View the Sampling Preset node</summary>

<img src="docs/images/nodes/sampling_preset.webp" width="619" alt="Sampling Preset node with the preset, turbo_lora, lora_strength, steps and denoise settings">

</details>

**Hi-Res Pass** takes the first pass's audio and video latent from **MiniMax H3 Latent Upscale With Model**. It re-encodes keyframes at the larger size, optionally locks frame 0 again and freezes the audio by default. It reuses pass 1's text conditioning so Qwen3-VL doesn't run again. If the latent already has a strength mask, the node preserves it and reports when the mask controls frame 0.

<details>
<summary>View the Hi-Res Pass node</summary>

<img src="docs/images/nodes/hires_pass.webp" width="314" alt="Hi-Res Pass node with its positive, vae, samples and frame inputs, and the lock_first_frame and freeze_audio switches">

</details>

**Frames to AV Latent** prepares an existing video for refinement in H3's joint audio and video latent.

- **Frame rate.** Use 24 fps footage. A connected `fps` input with another value raises an error.
- **Soundtrack.** Connect audio to keep it frozen during refinement.
- **Length.** The node repeats the last frame to reach H3's `17k+5` grid. Trim the decoded result to the original `frame_count` output.
- **Regional control.** Connect a `strength` mask. A value of `0` preserves a region and `1` refines it fully. The mask applies at the footage's own size. **MiniMax H3 Latent Upscale With Model** drops it during resizing. For regional refinement, encode the footage at the target size and use **Region Hi-Res Latent**.

<details>
<summary>View the Frames to AV Latent node</summary>

<img src="docs/images/nodes/frames_to_av_latent.webp" width="344" alt="Frames to AV Latent node with frames, vae, strength, audio, audio_vae and fps inputs, and its LATENT and frame_count outputs">

</details>

**Region Hi-Res Latent.** Second pass for masked regional edits. Places an upscaled low-res preview latent into the full-res footage latent inside the masked region while leaving everything outside untouched for a refine pass around denoise `0.4`. Used in [FilmComp](https://github.com/bardisty/comfyui-filmcomp)'s Example 06 (*Change a sign in a moving shot*).

### Long shots (Viggle Remake)

**Remake Chunked Sampler, latent hold** re-renders a shot of any length with [Viggle Remake](https://huggingface.co/Viggle/Viggle-Remake). The source supplies motion, camera movement, framing and audio. Up to four pictures, often repainted frames, supply the new look.

Use H3 `fl2va` with Remake's swap or edit LoRA through **Load LoRA (Bypass, Model Only)**, the H3 text encoder and both VAEs. The node includes Viggle's conditioning, ported under Apache 2.0, so no separate Viggle node pack is required.

- **Window size.** Set `chunk_frames` to fit available VRAM. Try 124 frames at `short_edge` 480 on a 16 GB card. A single window covers up to 345 frames.
- **Overlap.** `overlap_frames` sets how much footage adjacent windows share. With `hold_frames` at 17, each new window holds a cycle of the previous window's raw latent from before its degraded tail. This keeps motion smooth across joins.
- **Keyframes.** Use `pins` to assign each picture to a frame. It acts as a keyframe in the window containing that frame and a look reference elsewhere. Repaint a pinned frame at the shot's aspect ratio, for example with **Scale Image to Total Pixels**, so it lines up with the frame. The sampler warns when the shapes differ.
- **Schedule.** The swap and edit LoRAs each have their own 6-step schedule, which the `sigmas` tooltip lists. The sampler warns when `sigmas` is the other task's schedule.
- **Frame rate.** Connect **Get Video Components**' `fps` to `fps` here and on **Remake Prompt**, so footage that isn't 24 fps stops with an error before Claude writes or the sampler renders.
- **Prompt timing.** Timestamps restart in each window. Give `prompt` one part per window, separated by lines containing only `---`. **Remake Prompt** writes these parts automatically. Check `window_map` for the window boundaries.
- **Retries.** Finished windows are cached. Set `rerender_window` and `rerender_seed` to retry one window.

<details>
<summary>View the Remake Chunked Sampler node</summary>

<img src="docs/images/nodes/remake_latent_hold.webp" width="454" alt="Remake Chunked Sampler, latent hold node with its model, text encoder, VAE, source and picture inputs, the prompt, and the window and re-render settings">

</details>

**Remake Prompt** writes a six-section prompt for each window from one description of the change, such as “the dancer becomes a man dressed as Santa Claus”.

- **Input.** Set `task` for a character swap or scene edit. Paste a finished prompt into `idea` to check it without rewriting it.
- **Visual references.** For each window, Claude or a local vision LLM receives the repaints, a timestamped contact sheet sampled every half second and any detected cuts. The writer distinguishes pinned pictures from look references.
- **Sound.** Remake keeps the original audio. The LLM can't hear it, so describe it in `soundtrack` if you want it mentioned.
- **Validation.** The report flags missing sections or pictures, timestamps past the window's end and the word “dim”, which can darken the render.
- **Sampler wiring.** Connect the prompt, `chunk_frames`, `overlap_frames`, `hold_frames` and `pins` to **Remake Chunked Sampler** so its windows match the text.
- **Caching.** Claude Opus 5.5 writes windows in parallel. The 12-second example cost about 25 cents. Unchanged windows can reuse cached prompts.
- **Off switch.** With `enabled` off, the node writes nothing and skips the sampler and everything after it, so a run stops after the repaint. The video model loaders still run, and the next run reuses what they loaded. Examples 07 and 11 wire it to **Render the video**.

<details>
<summary>View the Remake Prompt node</summary>

<img src="docs/images/nodes/remake_prompt.webp" width="444" alt="Remake Prompt node with its source and picture inputs, the idea, task, pins and window settings, the provider and Claude settings, the enabled switch, and outputs for the sampler">

</details>

### Benchmarking

**Stopwatch** measures the sampler that consumes its `MODEL` output without changing the model's math.

- Place it immediately before the guider, set `label` and connect `stopwatch` to **Race Results**.
- It times each sampling step, excluding loaders and other graph branches. If several samplers use the same model, it keeps only the last run.

**Race Results** compares two **Stopwatch** runs and their decoded frames.

- **Total time** covers the full sampling call for each run.
- **Step 1** includes the cost of loading weights onto the GPU.
- **Time per step from step 2 onward** determines the ranking so execution order doesn't skew it.
- **Comparison video** shows both runs side by side with their labels and total times.

## Credentials

**Claude** is the default for automatic prompt writing. The writers send scene text and any relevant images or contact sheets to Anthropic. API charges may apply. Create a key in the [Claude Console](https://platform.claude.com). The writers use the first available credential in this order.

1. `ComfyUI/user/anthropic_api_key.txt` (read only by ComfyUI, handy if you want a dedicated key separate from your shell).
2. The `ANTHROPIC_API_KEY` or `ANTHROPIC_AUTH_TOKEN` environment variable. ComfyUI only sees variables set before it starts, so restart ComfyUI after adding one.
3. A profile from `ant auth login` (the Anthropic CLI sign-in).

Keys stay out of workflow JSON, prompt caches and node reports.

To use a **local vision model**, set `provider` to `local LLM (llm input)` on each prompt writer. Connect a vision model such as [Qwen3-VL 8B](https://huggingface.co/Comfy-Org/Boogu-Image/resolve/main/text_encoders/qwen3vl_8b_fp8_scaled.safetensors) to `llm`. The node then hides `claude_model` and `claude_effort` and shows `temperature` and `max_tokens`. If the example already has a bypassed local loader, select it and press <kbd>Ctrl</kbd>+<kbd>B</kbd> to enable it. Check the node report for missing dialogue or unwanted cuts before rendering.

## Prompt guides and caching

The pack downloads MiniMax's reference files on first use. Claude uses them when writing prompts. The local H3-Image writer also uses the expander prompts.

- **Video prompt guides.** Downloaded on first use from [MiniMax-AI/MiniMax-H3](https://github.com/MiniMax-AI/MiniMax-H3), pinned to a specific commit, and cached in `ComfyUI/user/minimax_h3_pro/guides/`.
- **H3-Image expander prompts.** `system_prompt.txt` and `task_prompt.txt` are downloaded from [MiniMaxAI/MiniMax-H3-Image-PE](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image-PE), verified against MiniMax's published SHA-256 hashes, and cached in `ComfyUI/user/minimax_h3_pro/guides/h3_image_pe/`.

Claude prompts and captions are cached in `ComfyUI/user/minimax_h3_pro/prompts/` across restarts. Repeating the same request reuses the text. Changing the idea, images, settings or `seed` can trigger a new API call, as can an update to the writer's instructions.

## Help and updates

If sampling fails, set **Fast Sampling** to `off (stock)` and try again. Include the result, node report, GPU, VRAM and software versions in your [bug report](https://github.com/bardisty/comfyui-minimax-h3-pro/issues/new?template=bug_report.yml).

[Changelog](CHANGELOG.md)&emsp;[Contributing](CONTRIBUTING.md)&emsp;[Report a security issue](SECURITY.md)

## Credits

MiniMax H3 Pro is a community project independent of MiniMax. The [sample media](examples/media) comes from public-domain archives.

- The ship-deck photograph (1927-1939) is from the [Australian National Maritime Museum](https://www.flickr.com/photos/anmm_thecommons/7586565384/) on Flickr Commons.
- The two Paris frames are from [*Europe at Your Window*](https://archive.org/details/202272_Europe_At_Your_Window) (Kenneth Richter for Linjebuss, 1950), a 16 mm film in the Prelinger Archives.
- The cabinet card portrait (c. 1890) is by James N. Walton of Aurora, Indiana, [scanned by William Alden](https://commons.wikimedia.org/wiki/File:Unidentified_woman_(front_of_undated_cabinet_card)_(54422077792).jpg) and placed in the public domain.
- The Emily Dickinson reading is from [Selected Poems of Emily Dickinson](https://archive.org/details/dickinson_poems_bm_librivox), read by Becky Miller for LibriVox.
- The 1949 dancer clip is from [*Exercise and Health*](https://archive.org/details/Exercise1949) (Coronet Instructional Films), in the Prelinger Archives. The Santa clip in `examples/media` is Example 07's render of it.

## License

`GPL-3.0-or-later`, matching ComfyUI. See [LICENSE](LICENSE). The MiniMax H3 models are distributed under MiniMax's own license.

<p align="center">
  <a href="#top"><img src="docs/images/icon.png" width="48" alt="MiniMax H3 Pro"><br>Back to top</a>
</p>
