<h1 id="top" align="center"><img src="docs/images/banner.png" alt="MiniMax H3 Pro" width="100%"></h1>

<p align="center">
  <strong>Turn a photo or a few lines of text into a scene with synchronized sound.</strong>
</p>

<p align="center">
  <a href="#quick-start"><strong>Quick start</strong></a>&emsp;
  <a href="#requirements">Requirements</a>&emsp;
  <a href="#install">Install</a>&emsp;
  <a href="#examples">Examples</a>&emsp;
  <a href="#speed">Speed</a>&emsp;
  <a href="#models">Models</a>&emsp;
  <a href="#prompting">Prompting</a>&emsp;
  <a href="#credentials">Credentials</a>&emsp;
  <a href="#troubleshooting">Help</a>&emsp;
  <a href="#nodes">Nodes</a>
</p>

**MiniMax H3 Pro** is a free, open-source community project independent of MiniMax. Its [17 nodes](#nodes) extend ComfyUI's built-in H3 support for generating, editing and refining video. Each of the [12 workflows](#examples) includes a prompt, so you can [make your first video](#quick-start) without an account, subscription or API key.

On an RTX 5080, [Fast Sampling](#speed) ran **3.3x faster** at 768p from text and **5.8x faster** on a 2K hi-res pass. I compared time per step with ComfyUI's default attention, excluding the first step.

## From an idea to a talking photograph

In [Example 01](#01-animate-an-old-photo), **Context-IR Prompt** turns [a photograph](example_workflows/media/ship_deck_couple_1930s.jpg), a short description and one line of dialogue into a full H3 prompt.

<table>
  <tr>
    <td width="48%">
      <p><strong>Idea</strong></p>
      <p>On the deck of an ocean liner. The man turns his head toward the woman and speaks to her quietly. She lifts her eyes from her hands, looks at him and smiles a little. A sea breeze stirs the hem of her dress, and the passengers behind them walk slowly along the rail. The picture stays black and white, like the photo.</p>
      <p><strong>Dialogue</strong></p>
      <p>The man, softly: "We'll see the harbor lights tonight."</p>
    </td>
    <td align="center" width="52%">
      <a href="docs/images/ship_deck.mp4"><img src="docs/images/hero.webp" width="560" alt="The original ship-deck photograph comes to life. The man turns to speak and the woman looks up at him."></a><br>
      <a href="docs/images/ship_deck.mp4"><strong>Watch with sound</strong></a>
    </td>
  </tr>
</table>

From those inputs, Claude wrote about 500 words of direction for H3. It picked out the man's pipe and the woman's pearls from the photo, chose a slow camera move toward the couple and described the creak of the bench over the hum of the ship's engines.

**Try it without an API key.** Once you have the [models for Example 01](#downloads-and-render-times), open [the workflow](example_workflows/01_animate_an_old_photo.json) and queue it. The short idea and dialogue stay visible in **Context-IR Prompt**. The green **Prompt** preview shows the full prompt included with the example.

<details>
<summary>See the full prompt Claude wrote for this clip</summary>

```text
For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.

integrated_multimodal_description: [Shot 1] Live-action, vintage black-and-white film with fine grain and soft contrast, a medium shot frames a man and a woman seated side by side on a wooden slatted bench on the deck of an ocean liner, exactly as shown in <Picture 1>, preserving their appearance, clothing, poses, the monochrome tonality and the deck layout. On the left sits a heavyset middle-aged man with short, slicked-back dark hair and round wire-rimmed glasses, wearing a dark wool suit jacket, a pale shirt, a dark striped tie and a white folded pocket square; his right hand rests on his thigh, loosely holding a tobacco pipe with its bowl pointing toward the lower left. On the right sits a woman in a dark cloche hat fastened with a round decorative pin, short dark curls framing her cheek, a long strand of pearls, and a dark long-sleeved dress printed with small light flowers, its ruffled collar pinned with a small bow brooch at the shoulder; her hands are clasped in her lap and her eyes are lowered toward them. Behind them, the white painted superstructure of the ship rises with a round porthole and a circular emblem, a deck railing runs across the middle distance, and soft-focus passengers in suits stand along the rail on the right, while a covered dark bench and bare deck planks fill the left background. Soft, diffuse daylight falls from the upper left across their faces. The camera pushes in with small amplitude at slow speed toward the couple. The man turns his head slowly to his left, his chin lifting slightly as his gaze settles on the woman's face, and the middle-aged man with a low, warm, unhurried baritone voice (S1) says softly: <d>[English] We'll see the harbor lights tonight.</d> His thumb shifts along the pipe stem as he speaks. The woman's eyelids rise, her head turns a few degrees toward him, and her eyes meet his; the corners of her mouth draw upward into a small, closed-lip smile while her clasped fingers loosen and resettle against her lap. A sea breeze moves across the deck, lifting and rippling the printed hem of her dress over her knees and stirring the ruffle of her collar, while the pearls sway slightly against the fabric. In the background, the blurred passengers walk slowly along the rail from right to left, their dark silhouettes passing behind the railing posts. The shot ends with the man facing her, the pipe still resting in his hand, and the woman holding his gaze with her gentle smile, the black-and-white grain flickering softly across the frame.

overall_soundscape: A steady sea breeze rushes softly across the open deck while waves wash against the hull far below and the ship's engines hum low and constant. Slow footsteps of passengers tap on the wooden deck planks near the rail, faint murmuring voices drift from the background, the bench slats creak slightly as the man shifts, and the fabric of the woman's dress flutters lightly in the wind.

non_diegetic_music: N/A
```

</details>

**You can start with just a photo.** In Example 01, change `provider` from `included example prompt` to [Claude](#claude) or a [local vision model](#local-prompt-writing). Load your photo, clear `idea` and `dialogue` and leave `enhance` on. The writer suggests natural motion from the picture. Add a line of dialogue if you want someone to speak.

Claude sends your photo and text to Anthropic. Writing the original prompt cost about $0.07. A local writer keeps your photo and text on your machine.

## Where to start

**Already using H3?** Insert **Fast Sampling (H3 Pro)** on the `MODEL` wire after **Load Diffusion Model**. Leave `speed` on `auto`. One node handles both passes with your existing weights. [Compare speed and detail](#speed) or [run the benchmark](#09-race-stock-h3-against-h3-pro).

| What you want to do | Workflow |
| --- | --- |
| Make your first clip, then improve the best take | [03. From text, no key needed](#quick-start) → [06. Refine the saved video](#06-add-a-hi-res-pass-to-a-finished-video) |
| Bring a photo to life | [01. Animate a photo](#01-animate-an-old-photo) or [05. Use a voice recording](#05-make-a-photo-speak-a-recording) |
| Control a shot | [02. Keep faces consistent across cuts](#02-keep-faces-through-a-cut) or [04. Supply the first and last frames](#04-fill-the-gap-between-two-frames) |
| Approve a still before rendering a 2K shot | [08. From keyframe to finished film shot](#08-make-a-film-shot-from-text) |
| Edit existing footage | [07. Replace a person](#07-animate-a-new-character-through-a-long-shot), [11. Change the setting](#11-change-the-world-around-a-long-shot) or [12. Composite into the original film](#12-composite-santa-back-into-the-film) |
| Measure speed on your GPU | [09. Generate at 768p](#09-race-stock-h3-against-h3-pro) or [10. Refine at 2K](#10-race-a-2k-hi-res-pass) |

## Requirements

- **Software.** Python 3.10+ and ComfyUI 0.45.0 or newer, which has the built-in MiniMax H3 and H3-Image nodes this pack builds on. The local prompt writers, Fast Sampling and Generate Character References use ComfyUI internals that older builds lack, and the pack logs a warning at startup on an older ComfyUI. The [benchmarks](#speed) used ComfyUI 0.49.2.
- **Disk.** The five [Quick start](#quick-start) files take about **42 GB**. Allow extra space for outputs. You can reuse matching files you already have, including ones in subfolders.
- **Memory.** The examples were run on an **RTX 5080 with 16 GB VRAM and 64 GB system RAM**. Minimum requirements and peak usage are unmeasured. For 8 or 12 GB VRAM or 32 GB system RAM, see [ways to reduce memory use](#out-of-memory).

### GPU support

| Hardware | What Fast Sampling can use |
| --- | --- |
| NVIDIA GTX 16 series, RTX 20 series or newer | INT8 attention and Sol-Attn with CUDA (PyTorch cu130 or newer) |
| AMD with matrix cores, such as Radeon RX 7000 series or newer | INT8 attention and Sol-Attn under ROCm |
| Apple Silicon (MPS) and other devices | Fast blocks only. Speedup is unmeasured. |

Whether a clip fits in memory also depends on its size, duration and the models in use. Check the [Fast Sampling report](#is-fast-sampling-working) after a run.

### Privacy and cost

| How you get the prompt | What leaves your ComfyUI machine for prompt writing | API cost |
| --- | --- | --- |
| Included or finished prompt, the default in **all 12 examples** | Nothing | None |
| [Local vision model](#local-prompt-writing) | Nothing | None. The optional 8B model adds 10.59 GB. |
| [Claude](#claude) for a new prompt | Scene text and any relevant keyframes, references or contact sheets go to Anthropic | About $0.07 to write the prompt for 01 and $0.25 for 07 in the sample runs on Claude Opus 5.5. Sonnet 5.6, the default, costs half as much per token. Costs vary. |

For private footage, use finished prompts or set **every** writer to local before queueing. In 08 and 12, check both `provider` menus. To work offline, download the models first and check which [prompt guides](#prompt-guides-and-caching) you need.

## Install

In **ComfyUI-Manager**, search for **MiniMax H3 Pro**, install it and restart ComfyUI. Search the node library for **Fast Sampling (H3 Pro)** to confirm the install. The pack includes sample media. Download model weights separately.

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

[**Example 03**](#03-make-a-scene-from-text) turns a short idea and two lines of dialogue into a five-second video of a knight ordering ice cream. It needs no input media, API key, prompt writer or other custom node pack. [Watch the result with sound](docs/images/knight.mp4).

1. Click **Templates** in the ComfyUI sidebar, find `minimax-h3-pro` and open **03. Make a scene from text**. Alternatively, open [the workflow JSON](example_workflows/03_make_a_scene_from_text.json) on GitHub, select **Download raw file** and drag the saved file onto the canvas.
2. Download any missing files from the table into the listed folders under `ComfyUI/models/`. If ComfyUI offers the optional **Qwen3-VL 8B** writer, skip it. The **32B** encoder is required even with a finished prompt.
3. Leave `provider` on `included example prompt` and queue the workflow. In group 2, compare the three sentences, two lines of dialogue and music cue in **Context-IR Prompt** with the full text in the green **Prompt** preview. That's what H3 reads.
4. Look for a file starting with `knight` in `ComfyUI/output/h3_pro_examples/`. The result is **1344x768, 124 frames at 24 fps** ([5.167 seconds](#frequently-asked-questions)). The sample took about two minutes on the RTX 5080 with models loaded.

| Folder | Download for Example 03 | GB |
| --- | --- | ---: |
| `diffusion_models/` | [`minimax_h3_fl2va_pruned_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors) | 20.97 |
| `text_encoders/` | [`qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors) | 15.69 |
| `vae/` | [`minimax_h3_video_vae_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_int8_convrot.safetensors) | 2.81 |
| `vae/` | [`minimax_h3_audio_vae_fp32.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_audio_vae_fp32.safetensors) | 0.61 |
| `loras/` | [`minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors`](https://huggingface.co/lightx2v/Minimax-h3-Turbo/resolve/main/minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors) | 1.96 |

### Make it your own

- **Start with one sentence.** On **Context-IR Prompt**, set `provider` to [Claude or a local model](#credentials). Clear `dialogue` and `music`, then replace `idea` with “A tired astronaut at a roadside diner on Mars taps her empty cup on the counter.” [Preview the prompt](#check-a-prompt-before-rendering) before rendering.
- **Change a line without a writer.** Copy the full text from **Prompt** or [the included knight prompt](minimax_h3_pro/example_03.txt) into `idea`. In the pasted text, replace `Obviously. I am not a barbarian.` with `Of course. Make it two.` Keep the surrounding `<d>[English]` and `</d>` tags. The node recognizes a finished prompt, skips the writer and ignores the separate `dialogue` and `music` fields.
- **Try another take.** Change only the **RandomNoise** seed in group 3 to reuse the same prompt. When you like a take, load the saved video in [Example 06](#06-add-a-hi-res-pass-to-a-finished-video) and paste the full text from the green **Prompt** preview into `idea` there. The only extra model is the [0.69 GB latent upscaler](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler/resolve/main/minimax_h3_latent_upscaler_3d_conv_v1/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors).

## Examples

**All 12 examples run without an API key or a local prompt writer.** To change a scene, [choose a writer](#credentials) or edit a copy of the full prompt.

Select a thumbnail for the walkthrough, **Watch** for a clip with sound or **JSON** for the workflow.

<table>
  <tr>
    <td align="center" width="33%">
      <a href="#01-animate-an-old-photo"><img src="example_workflows/01_animate_an_old_photo.jpg" alt="Animate a photo"><br><strong>01. Animate a photo</strong></a><br>
      <a href="docs/images/ship_deck.mp4">Watch</a> &nbsp; <a href="example_workflows/01_animate_an_old_photo.json">JSON</a>
    </td>
    <td align="center" width="33%">
      <a href="#02-keep-faces-through-a-cut"><img src="example_workflows/02_keep_faces_through_a_cut.jpg" alt="Keep faces through a cut"><br><strong>02. Keep faces through a cut</strong></a><br>
      <a href="docs/images/ship_deck_cut.mp4">Watch</a> &nbsp; <a href="example_workflows/02_keep_faces_through_a_cut.json">JSON</a>
    </td>
    <td align="center" width="33%">
      <a href="#03-make-a-scene-from-text"><img src="example_workflows/03_make_a_scene_from_text.jpg" alt="Make a scene from text"><br><strong>03. Make a scene from text</strong></a><br>
      <a href="docs/images/knight.mp4">Watch</a> &nbsp; <a href="example_workflows/03_make_a_scene_from_text.json">JSON</a>
    </td>
  </tr>
  <tr>
    <td align="center" width="33%">
      <a href="#04-fill-the-gap-between-two-frames"><img src="example_workflows/04_fill_the_gap_between_frames.jpg" alt="Connect two frames"><br><strong>04. Connect two frames</strong></a><br>
      <a href="docs/images/paris_carriage.mp4">Watch</a> &nbsp; <a href="example_workflows/04_fill_the_gap_between_frames.json">JSON</a>
    </td>
    <td align="center" width="33%">
      <a href="#05-make-a-photo-speak-a-recording"><img src="example_workflows/05_make_a_photo_speak.jpg" alt="Sync lips to a recording"><br><strong>05. Sync lips to a recording</strong></a><br>
      <a href="docs/images/hope.mp4">Watch</a> &nbsp; <a href="example_workflows/05_make_a_photo_speak.json">JSON</a>
    </td>
    <td align="center" width="33%">
      <a href="#06-add-a-hi-res-pass-to-a-finished-video"><img src="example_workflows/06_hires_pass_on_a_video.jpg" alt="Refine a finished video"><br><strong>06. Refine a finished video</strong></a><br>
      <a href="docs/images/refine.jpg">Before and after</a> &nbsp; <a href="example_workflows/06_hires_pass_on_a_video.json">JSON</a>
    </td>
  </tr>
  <tr>
    <td align="center" width="33%">
      <a href="#07-animate-a-new-character-through-a-long-shot"><img src="example_workflows/07_new_character_long_shot.jpg" alt="Replace a character"><br><strong>07. Replace a character</strong></a><br>
      <a href="docs/images/santa.mp4">Watch</a> &nbsp; <a href="example_workflows/07_new_character_long_shot.json">JSON</a>
    </td>
    <td align="center" width="33%">
      <a href="#08-make-a-film-shot-from-text"><img src="example_workflows/08_make_a_film_shot_from_text.jpg" alt="From keyframe to 2K"><br><strong>08. From keyframe to 2K</strong></a><br>
      <a href="docs/images/wok.mp4">Watch</a> &nbsp; <a href="example_workflows/08_make_a_film_shot_from_text.json">JSON</a>
    </td>
    <td align="center" width="33%">
      <a href="#09-race-stock-h3-against-h3-pro"><img src="example_workflows/09_race_stock_against_pro.jpg" alt="Benchmark 768p"><br><strong>09. Benchmark 768p</strong></a><br>
      <a href="example_workflows/09_race_stock_against_pro.json">JSON</a>
    </td>
  </tr>
  <tr>
    <td align="center" width="33%">
      <a href="#10-race-a-2k-hi-res-pass"><img src="example_workflows/10_race_a_hires_pass.jpg" alt="Benchmark a 2K pass"><br><strong>10. Benchmark a 2K pass</strong></a><br>
      <a href="example_workflows/10_race_a_hires_pass.json">JSON</a>
    </td>
    <td align="center" width="33%">
      <a href="#11-change-the-world-around-a-long-shot"><img src="example_workflows/11_change_the_world_around_a_shot.jpg" alt="Change the setting"><br><strong>11. Change the setting</strong></a><br>
      <a href="docs/images/snow.mp4">Watch</a> &nbsp; <a href="example_workflows/11_change_the_world_around_a_shot.json">JSON</a>
    </td>
    <td align="center" width="33%">
      <a href="#12-composite-santa-back-into-the-film"><img src="example_workflows/12_santa_swap_and_film_composite.jpg" alt="Composite a character"><br><strong>12. Composite a character</strong></a><br>
      <a href="docs/images/santa_filmcomp.mp4">Watch</a> &nbsp; <a href="example_workflows/12_santa_swap_and_film_composite.json">JSON</a>
    </td>
  </tr>
</table>

Opening a template or dragging in its JSON copies any missing [sample media](example_workflows/media) into `ComfyUI/input/`. If you see the wrong file in a preview, [restore the original sample](#restore-a-sample).

Zoom in on **Start here** at the top left. In **Workflow Overview**, the **Parameters** tab collects the first settings to try. Its last entries, `filename_prefix`, set the names of the files you save. Change them for your own clips, except in 09 and 10, where the names say which render is which. Blue nodes are editable, green nodes show previews and red nodes save files.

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

### Downloads and render times

Every workflow uses the **32B text encoder**, **video VAE** and **audio VAE** from [Quick start](#quick-start). All except 02 also need the `fl2va` video model. The table lists the remaining [models](#additional-downloads) and [extra node packs](#extra-node-packs). **GB** is the total size of that workflow's default model files. The optional 8B writer adds 10.59 GB.

| Example | Additional files and packs | GB | RTX 5080 time |
| --- | --- | ---: | ---: |
| [01. Animate a photo](#01-animate-an-old-photo) | Upscaler, fl2v Turbo | 42.72 | 14 min |
| [02. Keep faces through a cut](#02-keep-faces-through-a-cut) | ref2va, H3-Image, upscaler, ref2v Turbo | 64.87 | 27 min |
| [03. Make a scene from text](#03-make-a-scene-from-text) | fl2v Turbo | 42.03 | 2 min (models loaded) |
| [04. Connect two frames](#04-fill-the-gap-between-two-frames) | Upscaler, fl2v Turbo | 42.72 | 16 min |
| [05. Sync lips to a recording](#05-make-a-photo-speak-a-recording) | Upscaler, fl2v Turbo | 42.72 | 20 min |
| [06. Refine a finished video](#06-add-a-hi-res-pass-to-a-finished-video) | Upscaler, fl2v Turbo | 42.72 | 3 min |
| [07. Replace a character](#07-animate-a-new-character-through-a-long-shot) | H3-Image, Remake swap | 65.99 | 5 min |
| [08. From keyframe to 2K](#08-make-a-film-shot-from-text) | H3-Image, upscaler, Photo Finish, FilmComp | 62.91 | 19 min |
| [09. Benchmark 768p](#09-race-stock-h3-against-h3-pro) | fl2v Turbo | 42.03 | 6 min |
| [10. Benchmark a 2K pass](#10-race-a-2k-hi-res-pass) | Upscaler, fl2v Turbo | 42.72 | 11 min |
| [11. Change the setting](#11-change-the-world-around-a-long-shot) | H3-Image, Remake edit | 65.99 | 5 min |
| [12. Composite a character](#12-composite-santa-back-into-the-film) | ref2va, H3-Image, Remake swap, ref2v Turbo, SAM 3.1, FilmComp | 90.67 | Varies by pass |

All examples now use **Fast Sampling** on `auto`. The recorded times include older settings, so use them as estimates. For a controlled comparison, see [Speed](#speed).

<details>
<summary>Which settings were timed?</summary>

- **01, 02, 04 and 05** predate `auto` acceleration.
- **03 and 06** ran on `auto`.
- **07 and 11** include a cold start on `auto` and about a minute for Claude to write the prompts. Both examples now include the prompts and skip that step by default.
- **08** ran at `dense int8` speed. Time spent reviewing the keyframe is extra.
- **09 and 10** include both stock and `auto` runs.

</details>

## Models

Use the [five Quick start downloads](#quick-start) for **03 and 09**. Add the latent upscaler for **01, 04, 05, 06 and 10**. For other workflows, check [the requirements by example](#downloads-and-render-times) before downloading. The workflow files include download links for ComfyUI's missing-model dialog.

| Model | What it does |
| --- | --- |
| [`fl2va`](https://huggingface.co/Comfy-Org/MiniMax-H3) | Generates video from text alone, a first frame, a last frame or both frames. Remake also uses it. |
| `ref2va` | Uses extra character pictures to keep a face consistent across shots. Example 02 uses this video model alone and 12 uses both video models. |
| Qwen3-VL 32B | Encodes the finished prompt for H3. Use `minimax` on **Load CLIP**. |
| [Qwen3-VL 8B](https://huggingface.co/Comfy-Org/Boogu-Image) | Optional local writer that turns an idea into a prompt. The examples use `stable_diffusion` on its separate **Load CLIP** node. |
| Video and audio VAEs | Convert pictures and sound to and from the compressed representation H3 works with, called a latent. |
| [Turbo LoRA](https://huggingface.co/lightx2v/Minimax-h3-Turbo) | Adapts a model to run in fewer steps. Match `fl2v` to `fl2va` and `ref2v` to `ref2va`, then check the [preset resolution](#sampling-hi-res-and-refinement). |
| [Latent upscaler](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler) | Enlarges the first pass for refinement at higher resolution. |
| [H3-Image and its VAE](https://huggingface.co/Comfy-Org/MiniMax-H3-Image) | Generate stills, reference views and repainted frames. They share H3's 32B encoder. |
| [Viggle Remake LoRAs](https://huggingface.co/Viggle/Viggle-Remake) | Use **swap** to replace a person and **edit** to change the setting or objects. |
| [SAM 3.1 Multiplex](https://huggingface.co/Comfy-Org/sam3.1) | Tracks the performer and face in Example 12. |

### Additional downloads

Save each file under `ComfyUI/models/` in the folder shown. The default workflows together use **97.09 GB** of unique model files, or **107.68 GB** including the optional writer. Sizes use decimal GB and exclude outputs, caches and any downloads by other packs.

| Folder | Download | GB |
| --- | --- | ---: |
| `latent_upscale_models/` | [`minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors`](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler/resolve/main/minimax_h3_latent_upscaler_3d_conv_v1/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors) | 0.69 |
| `diffusion_models/` | [`minimax_h3_ref2va_pruned_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors) | 20.97 |
| `loras/` | [`minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors`](https://huggingface.co/lightx2v/Minimax-h3-Turbo/resolve/main/minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors) | 1.96 |
| `diffusion_models/` | [`minimax_h3_image_pruned_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3-Image/resolve/main/diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors) | 20.98 |
| `vae/` | [`minimax_h3_image_vae_fp16.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3-Image/resolve/main/vae/minimax_h3_image_vae_fp16.safetensors) | 1.17 |
| `loras/` | [`viggle_remake_swap_comfyui.safetensors`](https://huggingface.co/Viggle/Viggle-Remake/resolve/main/comfyui/viggle_remake_swap_comfyui.safetensors) | 3.77 |
| `loras/` | [`viggle_remake_edit_comfyui.safetensors`](https://huggingface.co/Viggle/Viggle-Remake/resolve/main/comfyui/viggle_remake_edit_comfyui.safetensors) | 3.77 |
| `checkpoints/` | [`sam3.1_multiplex_fp16.safetensors`](https://huggingface.co/Comfy-Org/sam3.1/resolve/main/checkpoints/sam3.1_multiplex_fp16.safetensors) | 1.75 |
| `text_encoders/` | [`qwen3vl_8b_fp8_scaled.safetensors`](https://huggingface.co/Comfy-Org/Boogu-Image/resolve/main/text_encoders/qwen3vl_8b_fp8_scaled.safetensors) | 10.59 |

### Extra node packs

[Photo Finish](https://github.com/bardisty/comfyui-photo-finish) adds optional identity scores in Example 02. Example 08 uses Photo Finish for keyframe approval and [FilmComp](https://github.com/bardisty/comfyui-filmcomp) for ProRes export. Example 12 uses FilmComp.

## Speed

[![The same 2K hi-res pass side by side. Stock H3 took 7 minutes 31 seconds and H3 Pro took 1 minute 20 seconds.](docs/images/race_hires.webp)](#10-race-a-2k-hi-res-pass)

<p align="center">
  <strong>7m 31s → 1m 20s</strong> for all four sampling steps, including the first, compared with ComfyUI's default attention.<br>
  <a href="example_workflows/09_race_stock_against_pro.json">Run the 768p benchmark</a>&emsp;
  <a href="example_workflows/10_race_a_hires_pass.json">Run the 2K benchmark</a>
</p>

**Fast Sampling** controls how H3 computes each step. **Sampling Preset** controls the step count, sampler and Turbo LoRA. You can change them independently. If you already have a stock H3 workflow, add **Fast Sampling** to the `MODEL` wire after **Load Diffusion Model** (`UNETLoader`). It also works with H3-Image and Viggle Remake.

The table shows **seconds per step** on the RTX 5080 with ComfyUI 0.49.2 and dynamic VRAM enabled. Each run contributes its average time from step 2 onward. The table reports the median of up to four runs. Step 1 can include loading weights onto the GPU. The races in [09](#09-race-stock-h3-against-h3-pro) and [10](#10-race-a-2k-hi-res-pass) show individual runs, including the first step.

ComfyUI also ships the same INT8 and Sol-Attn kernels as two experimental nodes, **Model Attention Backend** (set to `comfy kitchen attention`) and **Model Sparse Attention**. The table compares **Fast Sampling** with those nodes too.

| Benchmark | Stock | Stock INT8 node | Stock INT8 + sparse nodes | `dense int8` | `auto` (default) |
| --- | ---: | ---: | ---: | ---: | ---: |
| [768p from text](#09-race-stock-h3-against-h3-pro), 8 Turbo steps | 24.1 s | 12.0 s (2.0x) | 8.2 s (2.9x) | 12.1 s (2.0x) | 7.4 s (**3.3x**) |
| 768p from a first frame, 8 Turbo steps | 29.0 s | 16.1 s (1.8x) | 9.6 s (3.0x) | 13.8 s (2.1x) | 8.7 s (**3.3x**) |
| [2K hi-res pass](#10-race-a-2k-hi-res-pass), 4 Turbo steps | 104.3 s | 43.8 s (2.4x) | 21.8 s (4.8x) | 43.4 s (2.4x) | 17.9 s (**5.8x**) |
| [Viggle Remake edit](#11-change-the-world-around-a-long-shot), 480p, 6 steps | 14.3 s | 9.0 s (1.6x) | 7.0 s (2.0x) | 7.7 s (1.9x) | 5.5 s (**2.6x**) |

`auto` runs 1.1x to 1.3x faster than stock's two nodes together, and it sets its own schedule. From noise, it uses full INT8 attention for the first steps and sparse attention after that. On a hi-res pass, every step uses sparse attention. `dense int8` matches stock's INT8 node from text and at 2K. With a pinned first frame, or with the reference video in Remake, it runs 1.17x faster. SageAttention 2.2 (`--use-sage-attention`) timed within 2% of stock's INT8 node.

### Full RTX 5080 benchmarks

The chart also measures similarity to the stock 2K render. PSNR covers all 124 frames and SSIM samples every fourth frame. Higher scores mean a closer match to stock.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/benchmarks_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/images/benchmarks_light.png">
  <img alt="On an RTX 5080 with ComfyUI 0.49.2, a 2K hi-res pass takes 104.3 s per step with stock attention, 21.8 s with stock's INT8 and sparse attention nodes and 17.9 s with Fast Sampling auto. Dense INT8 attention stays closest to stock detail." src="docs/images/benchmarks_light.png">
</picture>

**What changes on screen?** In this 2K test, every setup kept the framing and motion. Dense INT8 attention stays closest to stock detail. Against the stock render, `dense int8`, stock's INT8 node and SageAttention all score SSIM 0.97. `auto` and stock's sparse node both score 0.88. Starting from noise at 768p can change poses and framing even with the same seed, and sparse attention also varies slightly from run to run.

### Choosing a preset

Start with **Turbo LoRA 768p** to try several takes. If you want to preserve fine detail, try `dense int8` on **Fast Sampling**. Use `off (stock)` for a baseline.

| First pass | When to use it | What to check |
| --- | --- | --- |
| Turbo, 4 steps | A quick motion check. Set `steps` to `4` on the 8-step preset. | Speech started to slur in the knight scene. |
| Turbo, 8 steps | Fast takes with a matching LoRA. Return `steps` to `0` to use the preset. | [Listen to both lines](docs/images/knight.mp4) in the 768p render. |
| Draft, 20 steps | Preview with the stock template settings when you have no Turbo LoRA. | Check the framing and timing before spending more steps. |
| Quality, 30 steps | A full pass without a LoRA. | Compare the face before and after refinement in [Example 01](#01-animate-an-old-photo). |
| Reference, 50 steps | Reproduce MiniMax's Euler settings. | Use as a baseline for your own scene. |

**What does a second pass add?** The left crop shows the saved 8-step Turbo clip enlarged 1.5x. The right crop shows the same frame after four Turbo refinement steps in [Example 06](#06-add-a-hi-res-pass-to-a-finished-video). Look at the chain mail and the edges of the visor. The original soundtrack stays in place.

![The same frame at delivery size before and after the 2K pass, with finer detail on the knight's helmet and chain mail](docs/images/refine.jpg)

<details>
<summary>Compare all five first-pass settings on your own GPU</summary>

Open [Example 03](example_workflows/03_make_a_scene_from_text.json). Keep the finished prompt, canvas, **RandomNoise** seed and **Fast Sampling** mode fixed. Queue once for each row above. For Draft, Quality and Reference, set `turbo_lora` to `none` and `steps` to `0`. Save each take with its preset name. Compare faces, hand movement, speech and elapsed time. A fixed seed can still give different compositions across samplers.

To compare refinement alone, run [Example 06](example_workflows/06_hires_pass_on_a_video.json) on the same take twice. Try the 4-step Turbo preset and the 12-step Euler preset with `turbo_lora` set to `none` for Euler. Leave denoise at `0.3` for both.

</details>

## Prompting

**Context-IR** is the structured text H3 reads. It describes what happens on screen, what the microphone picks up and what music plays. [See the short idea, finished prompt and video together](#from-an-idea-to-a-talking-photograph).

### Write your own scene

[Choose Claude or a local vision model](#credentials) before you queue. Open **Context-IR Prompt** and leave `enabled` and `enhance` on.

- **With a photo**, the writer can see the people and the setting. In [Example 01](example_workflows/01_animate_an_old_photo.json), set `provider` to your writer. Keep the ship-deck photo, clear `dialogue` and change `idea` to “She points to the horizon. He lowers his pipe and follows her gaze.”
- **With a cut**, describe what the next shot shows. In [Example 02](#02-keep-faces-through-a-cut), try “She points out to sea. Cut to the man in close-up as he lowers his pipe and follows her gaze.” Clear `dialogue` and keep the four reference views.
- **With text alone**, open [Example 03](example_workflows/03_make_a_scene_from_text.json) and set `provider` to your writer. Give `idea` a setting, a subject and an action. Replace or clear the sample `dialogue` and `music`. For the [astronaut scene](#make-it-your-own), try adding `astronaut: [English] Another cup, please.` to `dialogue`.
- **With two frames**, open [Example 04](example_workflows/04_fill_the_gap_between_frames.json) and set `provider` to your writer. The pictures already show how the shot starts and ends. Use `idea` to describe what happens in between, such as “She gives him a quick sideways glance, then goes back to watching the passing cars.”
- **With a recording**, open [Example 05](example_workflows/05_make_a_photo_speak.json) and set `provider` to your writer. Keep the recording and `dialogue` together. Change just `idea` to “She looks into the camera and smiles as she finishes speaking.”
- **With a finished video**, reuse the prompt from the original take in [Example 06](example_workflows/06_hires_pass_on_a_video.json). If you don't have it, choose a writer and describe what happens on screen in `idea`. For example, “The camera slowly moves closer as a knight in a sunny ice cream shop nods at the server holding a pink cone.” The writer gets only your text.

The **Prompt** preview shows the full text H3 uses. To change the action, edit your short idea and queue again. To keep the script and get a different take, change only the **RandomNoise** seed.

### Direct the shot

- **Action.** Give the subject a starting pose, an action and a reaction. H3 has no negative prompt. Write “the camera stays fixed” to hold the frame. Try `camera` set to `static` and `motion` set to `subtle` for a living portrait.
- **Dialogue.** Enter one line per speaker, for example `knight: [English] Obviously. I am not a barbarian.` The report warns when the lines are too long for the clip, even for a fast speaker. If the last word still gets cut off, shorten the line or increase `seconds`. To keep a particular voice, [use a recording](#05-make-a-photo-speak-a-recording).
- **Sound.** Choose `effects & ambience, no music` for natural sound. For silence, select `silent` and clear the dialogue. Remove any `<d>` lines from a finished prompt, since speech lives in the scene description. To export without an audio track, disconnect `audio` on **Create Video**.
- **Cuts and faces.** Describe one continuous shot if you want the camera to stay with the subject. For a cut to a new angle, use [character references](#02-keep-faces-through-a-cut) and check the picture numbers and cut times.

### Check a prompt before rendering

Select a green preview node, such as **Prompt**, and press the blue play button above it. ComfyUI runs only the nodes that preview needs, so no video is rendered. Nothing has to be muted.

| Example | What to preview |
| --- | --- |
| [01](#01-animate-an-old-photo), [03](#03-make-a-scene-from-text), [04](#04-fill-the-gap-between-two-frames), [06](#06-add-a-hi-res-pass-to-a-finished-video) | **Prompt**. In 01 and 04, the fitted frames work the same way. |
| [02](#02-keep-faces-through-a-cut) | **Pictures 2 and 3** and **Pictures 4 and 5** make just those portraits. **Prompt** makes all four, then shows the full text. Leave **Render the video** on. |
| [05](#05-make-a-photo-speak-a-recording) | **Trimmed recording** plays the excerpt without running a writer. Compare it with the words in **Prompt**. |
| [07](#07-animate-a-new-character-through-a-long-shot), [11](#11-change-the-world-around-a-long-shot) | **Repainted frame** runs just the repaint. **Prompt** adds the text for all three windows. Leave **Render the video** on. |
| [08](#08-make-a-film-shot-from-text) | **Keyframe caption** shows the caption. **Video prompt** renders the still and waits for you to approve it in **QA Gate**. |
| [12](#12-composite-santa-back-into-the-film) | **Repainted frame** in 04, then **Swap prompts** in 05. **Face prompt** in 11 depends on the rendered swap, so read the [included face prompt](minimax_h3_pro/example_12_face.txt) instead. |

Green text previews start blank. Check each writer's report for warnings. Claude can still charge for writing a new prompt. To edit the text directly, paste the full prompt into `idea` and make your changes there. When you're ready to render, queue the whole workflow. It reuses the prompt you just checked.

| Control | What happens when you turn it off |
| --- | --- |
| `enhance` on **Context-IR Prompt** | The node formats and checks the text in `idea` without calling a writer. Include dialogue and music in the text itself. The `sound` setting still applies. |
| `enabled` on **Context-IR Prompt** or **Remake Prompt** | The writer and the nodes that depend on it stop. Independent branches, including some loaders, can still run. |
| **Render the video** in 02, 07 and 11 | Stops at the reference views or repaint so you can check them before prompt writing and sampling. |
| **Run hi-res pass** in 01, 02, 04 and 05 | Saves the first pass and skips refinement. |

## Credentials

You can skip this section for all 12 examples as supplied. To write a new prompt from a short idea, choose a local model or Claude.

### Local prompt writing

1. Save [Qwen3-VL 8B](https://huggingface.co/Comfy-Org/Boogu-Image/resolve/main/text_encoders/qwen3vl_8b_fp8_scaled.safetensors) in `ComfyUI/models/text_encoders/`. Keep the required 32B H3 text encoder in place.
2. Set `provider` to `local LLM (llm input)` on each writer. This turns on the bypassed **Local prompt LLM** loader (**Optional local writer** in 12) if its file is installed. The writer tells you when the file is missing. In your own graph, connect the loader's `CLIP` output to `llm` on the writer.
3. Review the text for missing dialogue or unwanted cuts. Start lines in `dialogue` that aren't in English with their language, such as `[French]`. H3's speech tags name it, and the node adds them when the model forgets. If the node can't tell a line's language, it asks you before the model loads. If a reply leaves out dialogue or changes its order, **Context-IR Prompt** asks again with up to two more seeds and keeps the best reply. If nobody would speak even then, or a reply isn't a complete prompt, the run stops before rendering and says why. Try a new `seed` or a stronger model, or a higher `max_tokens` if the reply was cut off.

### Claude

New prompt nodes default to Claude Sonnet 5.6. The example workflows open with their included prompts, and use the same model if you switch `provider` to Claude. [Review what gets sent](#privacy-and-cost) before queueing with Claude. Create a key in the [Claude Console](https://platform.claude.com). The writers use the first available credential in this order.

1. `ComfyUI/user/anthropic_api_key.txt` (read only by ComfyUI, handy if you want a dedicated key separate from your shell).
2. The `ANTHROPIC_API_KEY` or `ANTHROPIC_AUTH_TOKEN` environment variable. ComfyUI only sees variables set before it starts, so restart ComfyUI after adding one.
3. A profile from `ant auth login` (the Anthropic CLI sign-in).

Keys stay out of workflow JSON, prompt caches and node reports.

## Prompt guides and caching

For **offline use**, all 12 examples work as supplied once you have the required models and node packs. Their prompts ship with the pack and stay available if you clear the Claude cache. Local Context-IR and Remake writers use instructions bundled with the pack. To write your own captions offline, run **H3-Image Prompt** once while online with the local writer selected and `enhance` on. This caches its two reference files. The included caption in 08 skips this download.

- **Video prompt guides.** Claude writers download these on first use from a pinned commit of [MiniMax-AI/MiniMax-H3](https://github.com/MiniMax-AI/MiniMax-H3) and cache them in `ComfyUI/user/minimax_h3_pro/guides/`.
- **H3-Image expander prompts.** `system_prompt.txt` and `task_prompt.txt` are downloaded from [MiniMaxAI/MiniMax-H3-Image-PE](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image-PE), verified against MiniMax's published SHA-256 hashes, and cached in `ComfyUI/user/minimax_h3_pro/guides/h3_image_pe/`.

Prompts and captions from Claude and local models are kept in `ComfyUI/user/minimax_h3_pro/prompts/` across restarts. Repeating the same request reuses the text without calling Claude or loading the local model. Changing the idea, images, settings or the writer's `seed` writes a new prompt, as can an update to the writer's instructions. With Claude, that's a new API call.

## Troubleshooting

### Out of memory

1. **Skip refinement.** Turn off **Run hi-res pass** in 01, 02, 04 or 05. If you only need a text-to-video test, start with 03.
2. **Reduce the canvas.** For a non-Turbo pass, try `640p` on **Canvas & Timing**. For `544p` Turbo, change the canvas, preset and LoRA together. The 768p LoRA in 03 belongs to the 768p preset.
3. **Shorten the shot.** Try five seconds before attempting a longer clip. Motion can suffer below about 4.5 seconds.
4. **Reduce other work.** Mute unneeded preview players with <kbd>Ctrl</kbd>+<kbd>M</kbd>. A finished prompt lets you bypass the optional local writer. Keep the H3 text encoder enabled.
5. **For Remake**, keep `short_edge` at `480` and try `chunk_frames` of `107` or `90` with `overlap_frames` of `39` and `hold_frames` of `17`. Change the window size on **Remake Prompt** if it supplies the sampler. In Examples 07, 11 and 12 this changes three windows to four or five. [Choose a writer](#credentials) for the new windows. Claude charges for new prompts.

### Is Fast Sampling working?

Read the report on **Fast Sampling** after running. On H3 video with `auto`, `INT8 + Sol-Attn` means both optimizations are available. `INT8` alone is expected for H3-Image or `dense int8`. When something is missing, the node says why, such as a PyTorch build older than cu130, a ComfyUI older than 0.47 or a GPU that isn't [supported](#gpu-support). `upstream attention kept` means that another node already chose the attention backend. [Example 09](#09-race-stock-h3-against-h3-pro) measures your own speedup.

### Restore a sample

Opening the original template resets its settings and copies missing files. **The pack never overwrites a file in `ComfyUI/input/`.**

1. If you replaced a sample with your own file under the same name, rename your copy in `ComfyUI/input/` first. For example, rename your version of `knight_turbo.mp4` to `my_knight.mp4`.
2. Click **Templates** in the ComfyUI sidebar and reopen the original example. Switching back to an open tab skips the copy.
3. If the file is still missing, copy it from the pack's [example_workflows/media](example_workflows/media) folder into `ComfyUI/input/` under its original name. Open the template again.

If a download link in an older workflow returns 404, look for the same file in [example_workflows/media](example_workflows/media).

### Common problems

| Symptom | What to try |
| --- | --- |
| A model is missing | Check the file and folder in [Quick start](#quick-start) or [Additional downloads](#additional-downloads). Refresh the model list or restart ComfyUI. Files in subfolders are found by name when you open the workflow. If two folders hold a file with the same name, select one in the loader. |
| A sample is missing or the preview shows the wrong file | [Restore the original sample](#restore-a-sample). Rename any different file with the same name first. |
| A node says `Run failed` | The reason is in the same box. For memory errors, see [Out of memory](#out-of-memory). |
| ComfyUI asks for Claude credentials | [Switch each active writer to local](#local-prompt-writing), use a finished prompt or [configure Claude](#claude). Enabling the local loader alone leaves the provider unchanged. |
| Example 01, 03, 04 or 05 says the included prompt no longer matches | [Choose a writer](#credentials) for your changes or reopen the original template to reset the settings. If you replaced a photo or recording, [restore the sample](#restore-a-sample). In 04, check the frame order. In 05, check the start time (13.55) and length (6.45). |
| Example 02 stops after the portraits | Turn on **Render the video** in group 2. If the prompt no longer matches, check the ship photo and [picture order](#02-keep-faces-through-a-cut). Choose a writer for changed subjects, views or dialogue. |
| Example 06 stops when I load another video | Paste the full prompt for that take into `idea`, or [choose a writer](#credentials) and describe the clip. To use the included prompt, [restore](#restore-a-sample) the original [knight video](example_workflows/media/knight_turbo.mp4). |
| Example 07 or 11 says the included prompt no longer matches | Check the source and reference frame (dancer at 72 in 07, Santa at 84 in 11). The task, repaint instructions, idea, soundtrack and window settings must also match. [Choose a writer](#credentials) for your changes or [restore the original clip and settings](#restore-a-sample). |
| Example 08 stops at the still or video prompt | At **QA Gate**, click **Approve & continue**. If a prompt no longer matches, [choose a writer](#credentials) in group 4 for new action or dialogue. For a new keyframe idea or aspect ratio, change the writer in both groups 1 and 4. |
| Example 12 stops after I change the character | [Choose a writer](#credentials) on **Remake Prompt** in 05 and **Context-IR Prompt** in 11. If you turn off **Refine face** in 01, only 05 needs a writer. The included Santa prompts use frame 72 of the [original dancer clip](example_workflows/media/dancer_1949.mp4). [Restore the sample](#restore-a-sample) to try it again. |
| I changed the idea but got the knight again | Older copies of 03 and 06 use a **Write a new prompt** switch. Turn it on to use your chosen writer, or click **Templates** in the sidebar and open the updated example. |
| The run stopped after a repaint or reference sheet | Turn **Render the video** back on. In a custom graph, check `enabled` on the writer. |
| Faces or fine details look soft | Try `dense int8`. If identity changes across cuts, check [the reference views](#02-keep-faces-through-a-cut). |
| My video plays at the wrong speed or the node reports an fps error | Put **Video to 24 fps** right after **Load Video**. Connect the `fps` of **Get Video Components** so the nodes can check it. |
| Repeating a benchmark takes no time | ComfyUI reused the previous result. Change **Shared seed** to run both branches again. |

### Frequently asked questions

**Can I make a vertical video?** With no image attached, set `aspect_without_image` to `9:16` on **Canvas & Timing**. When you supply a photo, its aspect ratio sets the canvas. Check the fitted preview for cropping.

**Why is five seconds 5.167 seconds?** H3 works at 24 fps in lengths of `17k+5` frames. The next valid length after 120 frames is 124. Eight seconds fits exactly at 192 frames. For an exact five-second delivery, trim the result to 120 frames and trim the audio to match.

**Can I make a longer shot?** **Canvas & Timing** accepts about 15 seconds per generation. To transform a longer existing take, [Remake](#long-shots-viggle-remake) splits the source into overlapping windows. It needs source footage to guide the motion.

**Can I generate just a still?** In [Example 08](#08-make-a-film-shot-from-text), mute **Video prompt**, **Save the finished 2K shot** and **Write the ProRes master**. Leave **Before the 2K pass** muted. For a caption you wrote yourself, turn off `enhance` on **H3-Image Prompt** and set the aspect ratio. Approve the still in **QA Gate** to send it to **Save the keyframe**.

**Can I use other weights or LoRAs?** The [model list](#models) gives the exact files used in the examples. For other quantizations or GGUF loaders, check that the model works with stock H3, then compare `auto` with `off (stock)`. Compatibility with every third-party loader hasn't been verified. Fast Sampling can go before or after a compatible LoRA.

**How do I repeat a take?** Save the workflow, finished prompt, source media, model filenames, software versions and seeds. Keep the original render too. Sparse attention can vary slightly even with a fixed seed.

## Help and updates

If sampling fails, set **Fast Sampling** to `off (stock)` and try again. Include the result, example number, node report, GPU, VRAM, system RAM, OS and software versions in your [bug report](https://github.com/bardisty/comfyui-minimax-h3-pro/issues/new?template=bug_report.yml).

[Changelog](CHANGELOG.md)&emsp;[Contributing](CONTRIBUTING.md)&emsp;[Report a security issue](SECURITY.md)

## Workflow walkthroughs

### 01. Animate an old photo

[Workflow JSON](example_workflows/01_animate_an_old_photo.json)&emsp;[Ship deck](example_workflows/media/ship_deck_couple_1930s.jpg)&emsp;[All examples](#examples)

[Watch with sound](docs/images/ship_deck.mp4) or [see the original idea beside the animation](#from-an-idea-to-a-talking-photograph).

1. **Run the sample.** Leave `provider` on `included example prompt` and queue. You can [preview the prompt alone](#check-a-prompt-before-rendering) first. Older copies of the workflow still use their saved provider. Reopen the updated template to get the included prompt.
2. **Try another take.** Change the **RandomNoise** seed, resolution, sampling preset or **Run hi-res pass**. These reuse the included prompt.
3. **Change the scene.** [Select a writer](#credentials) to change the photo, action, dialogue, camera, motion, sound or duration. If you leave the included prompt selected, the node stops before sampling and tells you what changed. It never switches to a paid writer automatically.

**Canvas & Timing** fits the photograph to `960x768` and snaps 5 seconds to 124 frames. On **Context-IR Prompt**, `camera` is `auto`, `motion` is `natural` and `sound` is `effects & ambience, no music`.

**Image to Video** locks frame 0 to the original photograph so the clip opens on the couple exactly as framed on the canvas. Pass 1 renders in 30 steps at 768p, then **Hi-Res Pass** refines the video at `1440x1152` in 4 Turbo steps while keeping pass 1's audio untouched. To try another size, change `hires_scale` on **Hi-Res Size**. If pass 1 is still in ComfyUI's cache, only the hi-res pass runs again.

![The man's face in pass 1, enlarged, and after the Hi-Res Pass](docs/images/hires.jpg)

![The workflow in ComfyUI from the photo to the saved video, shown in two bands. Hi-Res Size sits at the start of the optional hi-res pass.](docs/images/workflow_animate.png)

### 02. Keep faces through a cut

[Workflow JSON](example_workflows/02_keep_faces_through_a_cut.json)&emsp;[Ship deck](example_workflows/media/ship_deck_couple_1930s.jpg)&emsp;[All examples](#examples)

**Queue the example as supplied to cut from the couple on deck to the woman smiling in close-up.** The photo and prompt are included. You need the [eight models for Example 02](#downloads-and-render-times). No API key, local writer or other node pack is required.

The photo shows the woman looking down. To help H3 recognize her from the front, **Generate Character References** in group 2 makes two portraits of each person. It matches the photo's black-and-white tones so color stays consistent across the cut.

| Picture | What H3 sees |
| --- | --- |
| 1 | The ship photo, fitted to the first frame |
| 2 and 3 | The man in round glasses, from the front and at a three-quarter angle |
| 4 and 5 | The woman in the dark hat, from the front and at a three-quarter angle |

![Front and three-quarter views of the man and the woman, with their identity scores](docs/images/references.jpg)

The scores shown here come from [Photo Finish](https://github.com/bardisty/comfyui-photo-finish), which is optional. To check the portraits first, turn **Render the video** off and queue. Change either person's `seed` to try new views, then turn **Render the video** back on.

**What went into the prompt?**

Group 3 keeps the short `idea` and `dialogue` visible on **Context-IR Prompt**.

> On the deck of an ocean liner. The man turns to the woman and speaks to her quietly. Then cut to a close-up of the woman from the front: she turns toward him, her face lighting up in a smile, the pearls catching the light. The picture stays black and white, like the photo.

> The man, softly: "We'll see the harbor lights tonight."

The `reference_notes` field tells the writer which pictures belong to each person. Claude used those inputs and the five pictures to write the [994-word prompt](minimax_h3_pro/example_02.txt), including a cut at 3.5 seconds.

Leave `provider` on `included example prompt`. If an older copy still shows `claude`, reopen the updated template before queueing. The green **Prompt** preview starts blank and fills after you queue. You can [preview it without rendering video](#check-a-prompt-before-rendering).

![The couple on the deck, then a cut to a close-up of the woman smiling](docs/images/example_cut.webp)

[Watch an earlier take with sound](docs/images/ship_deck_cut.mp4). The included prompt comes from a later run of the same scene.

**Try a close-up of the man**

1. Keep the four portraits. [Choose Claude or a local vision model](#credentials) in `provider`. Claude receives your text, the photo and the connected portraits. Writing the included prompt cost about $0.18.
2. Clear `dialogue` and replace `idea` with “She points out to sea. Cut to the man in close-up as he lowers his pipe and follows her gaze.”
3. Queue the workflow. Turn off **Run hi-res pass** in group 1 to save just the first pass.

For your own photo, change `subject` on each reference node. Connect each view to the same numbered slot on **Context-IR Prompt** and **Image + References to Video**. H3 numbers the active views consecutively. If you turn one off, update `reference_notes` to match the new numbers.

### 03. Make a scene from text

[Workflow JSON](example_workflows/03_make_a_scene_from_text.json)&emsp;[All examples](#examples)

Open **Context-IR Prompt** in group 2 to see what went into the shot. Claude used the three-sentence idea, two lines of dialogue and a music cue to write the [full knight prompt](minimax_h3_pro/example_03.txt). Leave `provider` on `included example prompt` to run it without an API key or local writer. The green **Prompt** preview shows exactly what **Image to Video** receives.

![A scoop-shop worker offers a cotton-candy ice cream cone to a stern medieval knight in plate armor across a sunlit mint-tiled parlor counter](docs/images/knight.webp)

[Watch with sound](docs/images/knight.mp4). The worker asks, "Want rainbow sprinkles on the cotton candy?" and the knight answers, "Obviously. I am not a barbarian." The music and armor sounds requested in the prompt are missing from this take.

With no image connected, **Canvas & Timing** creates a `16:9` 768p canvas. The Turbo preset uses 8 steps. At 4 steps, the speech started to slur. You can try a different preset or seed with the included prompt.

To [make your own scene](#make-it-your-own), select a writer before changing the idea, dialogue, music or duration. If you keep the included prompt selected, the node stops before sampling and explains what changed. In testing, Qwen3-VL 8B and Qwen3.5 9B sometimes added unrequested cuts or dropped dialogue lines. [Check the prompt before rendering](#check-a-prompt-before-rendering).

### 04. Fill the gap between two frames

[Workflow JSON](example_workflows/04_fill_the_gap_between_frames.json)&emsp;[First frame](example_workflows/media/paris_carriage_1950_first.jpg)&emsp;[Last frame](example_workflows/media/paris_carriage_1950_last.jpg)&emsp;[All examples](#examples)

In the first and last frames of this 1950 clip, a woman looks out at a Paris street from an open car. To recreate the laugh in the middle, I gave Claude both pictures and four sentences. Here's the one that describes the action.

> She looks out at the street, then turns to him and laughs at something he says, and by the end she looks out at the street again while he keeps smiling.

Open **Context-IR Prompt** in group 2 to see all four sentences. Leave `provider` on `included example prompt` to run without an API key or local writer. The green **Prompt** preview starts blank. Queue once to see [Claude's description and sound cues](minimax_h3_pro/example_04.txt) with a timing line that places the two frames at the start and end of the 124-frame shot.

![H3's video from the two frames, next to the real 1950 shot](docs/images/example_gap.webp)

[Watch H3's version with sound](docs/images/paris_carriage.mp4). H3 generates the audio too, including the car engine, street ambience, and her laugh. The original 1950 shot is in [FilmComp](https://github.com/bardisty/comfyui-filmcomp)'s examples, where Example 05 replaces the young man with an older one.

**Image to Video** locks the first frame. The last frame guides the ending, so details can vary. **Hi-Res Pass** uses both frames again at 1536x1152. For another take, change only the **RandomNoise** seed in group 3.

[Choose a writer](#write-your-own-scene) before changing the action, either frame or the duration. Claude receives both frames and your text. The original prompt cost about $0.08. A [local writer](#local-prompt-writing) keeps both frames on your machine. [Check the fitted frames and prompt](#check-a-prompt-before-rendering) before rendering.

### 05. Make a photo speak a recording

[Workflow JSON](example_workflows/05_make_a_photo_speak.json)&emsp;[Portrait](example_workflows/media/cabinet_card_woman_1890.jpg)&emsp;[Recording](example_workflows/media/hope_is_the_thing_librivox.mp3)&emsp;[All examples](#examples)

An 1890 portrait recites the opening of Emily Dickinson's “Hope is the Thing with Feathers.” The voice comes from Becky Miller's LibriVox recording. I gave Claude the portrait, a short description of the performance and the exact words in `dialogue`.

> woman: [English] Hope is the thing with feathers that perches in the soul, and sings the tune without the words

Leave `provider` on `included example prompt` to run without an API key or local writer. The green previews start blank. [Queue without rendering](#check-a-prompt-before-rendering) to hear **Trimmed recording** and compare the idea and dialogue in **Context-IR Prompt** with [the full prompt](minimax_h3_pro/example_05.txt) beside it.

![The cabinet card, then the woman reciting the line](docs/images/example_speak.webp)

[Watch with sound](docs/images/hope.mp4). Her lips close on the "p" in "perches" and round on the "w" in "without" and "words", right where Whisper places those words in the recording.

**Trim Audio Duration** takes 6.45 seconds starting at 13.55 seconds. **Image to Video** uses that excerpt on `drive_audio` to guide the mouth movements. Both saved videos use the excerpt directly. **Canvas & Timing** rounds the video up to 158 frames (6.583 seconds).

**To use your own recording**

1. Load your portrait and recording in group 1. Set `start_index` to the start of the line, or `0` if the file starts there. **Length (seconds)** controls both the trim and the video duration.
2. Select **Trimmed recording** and press the blue play button above it, then play the excerpt. You can adjust the trim and listen again without running a writer.
3. Type the words you hear into `dialogue` and describe [how the person speaks](#write-your-own-scene) in `idea`. [Choose a writer](#credentials). Select **Prompt** and press the play button to check the text. Queue when you're ready to render.

Claude receives the portrait and text. The recording stays on your ComfyUI machine. Writing the original prompt cost about $0.07. Changing the recording, trim, portrait or direction with the included prompt selected stops the run before sampling.

### 06. Add a hi-res pass to a finished video

[Workflow JSON](example_workflows/06_hires_pass_on_a_video.json)&emsp;[Knight clip](example_workflows/media/knight_turbo.mp4)&emsp;[All examples](#examples)

Try a few seeds at 768p and refine just the take you like. Example 06 starts with the saved [Example 03](#03-make-a-scene-from-text) clip. Four Turbo steps at `denoise` 0.3 take it from `1344x768` to `2016x1152` and keep the original soundtrack. [Compare the visor and chain mail in the same frame before and after refinement](docs/images/refine.jpg).

Leave `provider` on `included example prompt` and queue once. In group 2, compare the short idea and dialogue in **Context-IR Prompt** with the [full prompt](minimax_h3_pro/example_03.txt) in the green **Prompt** preview. Both examples use the same text. You can [preview it without rendering](#check-a-prompt-before-rendering). No API key or local writer is needed.

**Use your own video**

Load your clip in **Finished video**. **Video to 24 fps** converts it if it has another frame rate. The workflow counts the frames and sets the duration automatically. The included prompt checks for the original knight clip, so choose one of these options for your own take.

- **Have the original prompt?** Copy the full text from the green **Prompt** preview in the workflow that created the clip. Paste it into `idea` in Example 06. This skips the writer.
- **No prompt?** [Choose a writer](#credentials), describe the shot in `idea` and replace or clear the knight's `dialogue` and `music`. With the default wiring the writer sees only your text. The saved video keeps your clip's audio.

**If you started with a photo**, connect that photo to `first_frame` on **Canvas & Timing** in place of the video frames, and to `first_frame` on **Hi-Res Size**. Connect the `first_frame` output of **Canvas & Timing** to **Context-IR Prompt** and **Image to Video**. Connect the `hires_first_frame` output of **Hi-Res Size** to **Hi-Res Pass** and turn on `lock_first_frame` there to keep the photo as frame 0.

**Why does the canvas sometimes show extra frames?** **Frames to AV Latent** repeats the last frame to reach H3's `17k+5` grid. **Image From Batch** trims the decoded video back to the original frame count before saving.

### 07. Animate a new character through a long shot

[Workflow JSON](example_workflows/07_new_character_long_shot.json)&emsp;[Dancer clip](example_workflows/media/dancer_1949.mp4)&emsp;[All examples](#examples)

Queue the example as supplied to replace a dancer with Santa while keeping the original performance and sound. You need the [H3, H3-Image and Remake swap models](#downloads-and-render-times). The clip and prompts are included. No API key, local writer or other node pack is required.

In group 2, **Repaint instructions** tell H3-Image how to put Santa in the dancer's pose in frame 72. Compare **Original frame** and **Repainted frame** side by side. With the repaint and the footage connected, the entire `idea` on **Remake Prompt** in group 3 is one sentence.

> The dancer becomes a man dressed as Santa Claus.

Claude used that sentence, the repaint and frames from the clip to write **over 2,300 words** across [three prompts](minimax_h3_pro/example_07.txt). Leave `provider` on `included example prompt` to reuse them. The green **Prompt** preview starts blank. After you queue, it shows the full text [Viggle Remake](https://huggingface.co/Viggle/Viggle-Remake) uses for the 294-frame shot.

![The 1949 dancer next to the Santa Claus that Viggle Remake rendered in her place](docs/images/example_viggle.webp)

[Watch with sound](docs/images/santa.mp4). Faces this small in wide shots come out soft. [Example 12](#12-composite-santa-back-into-the-film) composites Santa back onto the original footage and offers a tracked face pass.

**Try a different character**

1. Turn **Render the video** off. In **Repaint instructions**, replace “a man dressed as Santa Claus” with “a sailor in a white uniform and cap”. Queue once and check the sailor's pose, size and position against the original frame.
2. In **Remake Prompt**, set `idea` to “The dancer becomes a sailor in a white uniform and cap.” [Choose Claude or a local vision model](#credentials) in `provider`. The writer sees your text, the repaint and a contact sheet for each window. Writing the three original prompts with Claude cost about $0.25.
3. Turn **Render the video** on. [Check the prompts](#check-a-prompt-before-rendering) before you queue the render.

For your own clip, choose a clear **Reference frame** in group 1. Counting starts at zero, after **Video to 24 fps** has converted the clip. The same control sets the frame to repaint and the frame where Remake uses it as a keyframe. Update the person and background in **Repaint instructions** to match your shot.

<details>
<summary>Why are there three prompts?</summary>

The sampler renders frames 0 to 123, 85 to 208 and 170 to 293. Each window overlaps the previous one by 39 frames and starts its timestamps at zero. To carry the motion across a join, the sampler reuses 17 frames of the previous window's latent. The repaint acts as a keyframe in the first window and a visual reference in the other two.

To edit a window by hand, copy all three parts from **Prompt** into `idea`. Keep the lines containing only `---` between parts. The node checks the finished text and skips the writer.

</details>

### 08. Make a film shot from text

[Workflow JSON](example_workflows/08_make_a_film_shot_from_text.json)&emsp;[All examples](#examples)

Start with a still, then decide what happens in the next five seconds. Here's the entire idea for the opening frame in **H3-Image Prompt**.

> A street-food cook in her fifties glances at the camera mid-toss, noodles in the air above a blackened wok. Her sleeves are rolled up and a cloth holds back her hair. Waist-up film still at a busy night market, with flames under the wok and steam rising through warm lantern light.

Leave both `provider` menus on `included example prompt`. You'll need [seven models](#downloads-and-render-times), [Photo Finish](https://github.com/bardisty/comfyui-photo-finish) and [FilmComp](https://github.com/bardisty/comfyui-filmcomp). No input media, API key or local prompt writer needed.

1. **Queue the workflow.** Both green previews start blank. In group 1, compare the idea with the [full keyframe caption](minimax_h3_pro/example_08_caption.txt) beside it. H3-Image renders that caption at 16 MP (`5344x3008`). This took under a minute on the test machine and gave more natural eyes than the 4 MP drafts.
2. **Choose the opening frame.** The run pauses at **QA Gate** in group 3. Click **New seed & run** to try another composition with the same caption. Click **Approve & continue** when you like the framing and expression.
3. **Check the action and dialogue.** In group 4, compare the three sentences and spoken line in **Context-IR Prompt** with the [full video prompt](minimax_h3_pro/example_08.txt). The included text stays fixed across takes. You can [check both prompts before rendering video](#check-a-prompt-before-rendering).

![A street-food cook tosses noodles in a flaring wok at a night market, then looks up at the camera and speaks](docs/images/wok.webp)

[Watch the earlier render with sound](docs/images/wok.mp4). The new sample prompts describe the same setup and keep her line, “Thirty seconds on the fire. Any longer and they go soft.”

**Try one change**

- **Keep the still and change her line.** [Choose a writer](#credentials) in group 4 only. Replace `dialogue` with `cook: [English] Hungry? Grab a bowl.` The writer sees your approved frame and text.
- **Direct a new shot.** Choose a writer in both groups. In group 1, try “A baker holds up a fresh loaf in the morning light.” In group 4, try “She breaks it in half and smiles as steam rises.” Clear the cook's dialogue. If you select Claude for both, Anthropic receives the still idea first, then the approved frame and video instructions.
- **Edit the text yourself.** Paste the caption into `idea` in group 1 and turn off `enhance` there. Paste the full video prompt into `idea` in group 4. Edit the words inside the `<d>` tags to change what she says.

**How the two passes work**

**Image to Video** locks the approved still to frame 0 and renders at 768p with sound using Quality (30 steps). **Hi-Res Pass** uses the base `fl2va` model at `2016x1152` with 12 `euler` steps, denoise `0.45` and no Turbo LoRA. Here, `euler` avoided the sharpening halos seen with `res_multistep`. The second pass uses the original still for the larger first frame and keeps the first pass's audio. FilmComp saves a 10-bit ProRes 422 HQ master alongside the MP4.

To inspect the first pass, select **Before the 2K pass** and press <kbd>Ctrl</kbd>+<kbd>M</kbd>. It starts muted to skip the extra decode.

If you need 4K delivery, upscale the 2K ProRes master with a temporal video upscaler such as FilmComp's **Topaz Video Upscale** or NVIDIA RTX Video Super Resolution. Single-step diffusion upscalers like SeedVR2 do well on stills and static textures, but they add an animated-painting crawl to moving faces.

### 09. Race stock H3 against H3 Pro

[Workflow JSON](example_workflows/09_race_stock_against_pro.json)&emsp;[All examples](#examples)

**Queue once to measure the speedup on your GPU.** Both rows render the knight ordering ice cream at `1344x768` for 124 frames. The race uses the [five Quick start downloads](#quick-start) and takes about six minutes on an RTX 5080. No input media, API key, prompt writer or other node pack needed.

1. **See the prompt before you queue.** Group 1 puts the three sentences, dialogue and music cue from [Example 03](#03-make-a-scene-from-text) beside the [full prompt](minimax_h3_pro/example_03.txt). **Shared prompt & canvas** is ComfyUI's **MiniMax H3 Image to Video** with both frame inputs empty. It encodes the text once for both runs.
2. **Compare the rows.** Group 2 supplies the Turbo LoRA, video and audio shifts of `6/3`, a `simple` schedule and 8 `euler` steps. Follow the model wire into **Stopwatch** in each row. Only the bottom row adds **Fast Sampling** on `auto`. Its report shows [which optimizations ran](#is-fast-sampling-working).
3. **Read Race Results in group 4.** The last line compares the two samplers. Look in `ComfyUI/output/h3_pro_examples/` for `race_stock`, `race_pro` and `race_side_by_side`. The comparison plays H3 Pro's audio. Play the individual videos to hear each take.

**RTX 5080 results (H3 Pro ran first)**

```text
stock: 8 steps in 3:30 (first step 26.8 s, then 26.2 s/step)
H3 Pro: 8 steps in 1:22 (first step 27.1 s, then 7.9 s/step)
H3 Pro sampled 3.3x faster than stock per step after the first (2.6x in total)
```

**Why two numbers?** Step 1 can include moving weights onto the GPU, especially for whichever row ComfyUI runs first. Comparing steps 2 through 8 gives **3.3x** (26.2 s divided by 7.9 s). The times above the videos include step 1, giving **2.6x** for all eight steps. Both measurements exclude prompt encoding, decoding and saving.

![Side-by-side 768p knight render: stock nodes in 3:30 on the left, H3 Pro in 1:22 on the right](docs/images/race.webp)

The shared seed gives both rows the same starting noise. INT8 and sparse attention can change poses, framing and motion over the eight steps. Expect two takes of the same scene.

**Try another race**

- **Run both rows again.** Change **Shared seed** in group 1. Queueing unchanged settings can reuse both videos and their times.
- **Compare attention modes.** Keep the seed and change only `speed` on **Fast Sampling** to `dense int8`. If the stock result is still cached, only H3 Pro runs again.
- **Use your own idea.** In [Example 03](#make-it-your-own), choose a writer and [preview your prompt without rendering](#check-a-prompt-before-rendering). Copy the full text from the green **Prompt** preview into **Shared prompt & canvas** in 09. Both rows will use it.

### 10. Race a 2K hi-res pass

[Workflow JSON](example_workflows/10_race_a_hires_pass.json)&emsp;[Knight clip](example_workflows/media/knight_turbo.mp4)&emsp;[All examples](#examples)

**Queue once to compare two 2K passes on the same clip.** The knight video and its prompt are included. Both runs together took about 11 minutes on an RTX 5080.

If you ran [Example 06](#06-add-a-hi-res-pass-to-a-finished-video), you have all six files. If you ran [Example 09](#09-race-stock-h3-against-h3-pro), add just the [latent upscaler](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler/resolve/main/minimax_h3_latent_upscaler_3d_conv_v1/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors) to `ComfyUI/models/latent_upscale_models/`. Starting here? Get the [five Quick start downloads](#quick-start) and the upscaler.

1. **Check the source.** Opening the example copies `knight_turbo.mp4` into `ComfyUI/input/`. Play it in **Finished video** in group 1. Group 2 shows [Example 03](#03-make-a-scene-from-text)'s short idea, dialogue and music cue beside the [full prompt](minimax_h3_pro/example_03.txt). Both are visible before you queue.
2. **Follow the shared inputs.** **Frames to AV Latent** encodes the clip and audio once. The upscaler takes the picture from `1344x768` to `2016x1152`, then **Hi-Res Pass** freezes the audio. Group 3 sets the Turbo LoRA, shifts of `12/3` and four `res_multistep` steps at denoise `0.3`.
3. **Compare the samplers.** Both start from the same upscaled clip and seed. Only the lower row adds **Fast Sampling** on `auto`. Read **Race Results** in group 5 and pause the side-by-side video to compare the visor and chain mail. Stock is on the left and H3 Pro is on the right.

**RTX 5080 results (H3 Pro ran first)**

```text
stock: 4 steps in 7:31 (first step 1:53, then 112.7 s/step)
H3 Pro: 4 steps in 1:20 (first step 23.2 s, then 19.0 s/step)
H3 Pro sampled 5.9x faster than stock per step after the first (5.6x in total)
```

The **5.9x** figure compares the average time for steps 2 through 4. The **5.6x** figure includes step 1, which can also move weights onto the GPU. Both measure sampling alone. Preparing the clip, decoding and saving happen outside the timers.

[Compare the two 2K results side by side](#speed). Look in `ComfyUI/output/h3_pro_examples/` for `race_hires_stock`, `race_hires_pro` and `race_hires_side_by_side`. All three keep the original soundtrack.

**Try another race**

- **Run both rows again.** Change **Shared seed** in group 2. Queueing unchanged settings can reuse both results and their times.
- **Compare attention modes.** Keep the seed and change only `speed` in group 4B to `dense int8`. ComfyUI can then reuse the cached stock result.
- **Use your own clip.** Load a short video in group 1. **Video to 24 fps** converts other frame rates. The workflow counts its frames to set the duration and trims any padding before saving. Replace the knight text in **Shared prompt** with the full prompt for your clip. Changing dialogue here leaves the recorded voices intact.
- **Need a prompt?** Load the same clip in [Example 06](#06-add-a-hi-res-pass-to-a-finished-video), choose a writer and describe the shot. Replace or clear the sample dialogue and music. [Preview without rendering](#check-a-prompt-before-rendering), then copy the green **Prompt** text into **Shared prompt** in 10.

### 11. Change the world around a long shot

[Workflow JSON](example_workflows/11_change_the_world_around_a_shot.json)&emsp;[Santa clip](example_workflows/media/santa_1949.mp4)&emsp;[All examples](#examples)

**Queue the example as supplied to turn a summer afternoon into a snowy winter evening.** The Santa clip and prompts are included, so you can skip [Example 07](#07-animate-a-new-character-through-a-long-shot). You need the [H3, H3-Image and Remake edit models](#downloads-and-render-times). No API key, local writer or other node pack is required.

In group 2, **Repaint instructions** tell H3-Image how to change one frame. Frame 84 shows Santa with his arms spread wide. Compare **Original frame** and **Repainted frame** side by side. Look for snow on the hedges and light in the windows. Santa's pose should match.

In group 3, these two sentences are the entire `idea` on **Remake Prompt**.

> The summer afternoon becomes a snowy winter evening after a snowfall: deep snow on the lawn, on top of the hedges and along the roof, a soft gray evening sky and bright lamplight in every window. The man dressed as Santa Claus and his dance stay exactly the same, and his arms, hands and legs stay clearly visible against the snow in every frame.

Claude used the idea, the repaint and frames from the clip to write **over 3,200 words** across [three prompts](minimax_h3_pro/example_11.txt). Leave `provider` on `included example prompt` to reuse them. The green **Prompt** preview starts blank. After you queue, it shows the full text for three overlapping parts of the shot, called windows. Frame 84 sets the pose in the first window and serves as a visual reference in the other two.

![Example 07's Santa on the summer lawn next to the same shot as a snowy winter evening](docs/images/example_snow.webp)

[Watch with sound](docs/images/snow.mp4). Remake follows the motion in the source clip and keeps its audio. Falling snow came out faint, so this scene shows the lawn just after a snowfall.

**Try autumn instead**

1. Turn **Render the video** off. Replace **Repaint instructions** with “Edit `<Picture 1>`. Cover the lawn with dry autumn leaves. Keep Santa, his pose, the house and the black-and-white film grain unchanged.” Queue and compare the two frames.
2. Set `idea` to “Dry autumn leaves cover the lawn. Santa keeps dancing exactly as before.” Keep `task` on `edit (objects, setting, weather, light)` and [choose Claude or a local vision model](#credentials) in `provider`. Writing the three winter prompts with Claude cost about $0.27.
3. Turn **Render the video** on. [Check the prompts](#check-a-prompt-before-rendering) before you queue the render.

For your own clip, pick a clear **Reference frame** in group 1, counting from zero after **Video to 24 fps** has converted it. Update both text fields and choose a writer. To edit the prompts by hand, paste all three parts from **Prompt** into `idea` and keep the `---` lines between them.

### 12. Composite Santa back into the film

[Workflow JSON](example_workflows/12_santa_swap_and_film_composite.json)&emsp;[Dancer clip](example_workflows/media/dancer_1949.mp4)&emsp;[All examples](#examples)

**Queue the example as supplied to replace a dancer with Santa and blend him back into the original film.** The clip and all four prompts are included. You can skip Example 07. No API key or local prompt writer is needed.

Install [FilmComp](https://github.com/bardisty/comfyui-filmcomp) 0.4.0 or later, update MiniMax H3 Pro and restart ComfyUI. Check the [models for 12](#downloads-and-render-times) or see **Dependencies** in 01. Opening the workflow copies the dancer clip into `ComfyUI/input/`.

**Change the character here** in 01 is the only place you need to describe the replacement.

> Turn the dancer into a man dressed as Santa Claus.

The workflow adds instructions to preserve the dancer's pose in frame 72. Claude used that sentence, sample frames and the repaint to write **over 3,400 words** for the swap and face pass.

| Section | What to look for |
| --- | --- |
| **04** | Compare **Original frame** with **Repainted frame**. Santa should match the dancer's pose, size and position. |
| **05** | [Three swap prompts](minimax_h3_pro/example_12.txt) describe overlapping parts of the stabilized dance. The sampler renders the new performer in 06. |
| **11** | The [face prompt](minimax_h3_pro/example_12_face.txt) describes a close-up using the cropped head and the full repaint. Turn off **Refine face** in 01 to skip this pass. |

Leave both providers on `included example prompt`. The green text previews start blank. You'll see **Swap prompts** before the swap renders and **Face prompt** once FilmComp has tracked the head.

![Cleanup coverage and the finished Santa](example_workflows/12_santa_swap_and_film_composite.jpg)

[Watch the finished composite with sound](docs/images/santa_filmcomp.mp4). The shot keeps the original 640x480 framing, all 294 frames and the 24 fps timing. The [FilmComp Example 09 guide](https://github.com/bardisty/comfyui-filmcomp#09-advanced-character-replacement-with-minimax-h3) explains the matte and shadow choices.

**Try a different character**

1. In 01, change the sentence to “Turn the dancer into a sailor in a white uniform and cap.” Turn off `enabled` on **Remake Prompt** in 05 and queue to check the repaint in 04.
2. [Choose Claude or a local vision model](#credentials) in `provider` on **Remake Prompt** in 05 and **Context-IR Prompt** in 11. With **Refine face** off, only 05 needs a writer.
3. Turn `enabled` back on and queue. Check the raw swap in 06 and the finished composite in 16.

<details>
<summary><strong>Adapt the workflow to your own footage and choose an export resolution</strong></summary>

1. In 01, load one short, continuous take at a constant frame rate. A mostly static background with small camera shifts works best. Use 24 fps footage for Remake. FilmComp reads the original file, so convert other frame rates first. Connect **Load Video**, **Video to 24 fps** and **Save Video** in a new workflow, then load the saved copy here.
2. Replace the sentence in **Change the character here**. For example, “Turn the man leaning on the tree into a park ranger.” Choose a writer as shown above.
3. Pick a clear reference frame, counting from zero. This sets the camera reference, repaint, swap pin, head reference and comparison frame.
4. Turn off **Replace ground and shadow** and **Use face exclusions** until you've adapted the ground matte in 09 and the frame ranges in 13. Set **Match monochrome print** independently for your footage.
5. Choose a new name for the output files in `filename_prefix`, at the bottom of the **Parameters** tab.

**Working resolution and delivery**

- **Working resolution** sets the short edge during decode. At the default 720p, 16:9 footage at 1080p or UHD becomes 1280x720 for tracking, generation and previews. Several frame batches share memory, so try 480p or a shorter take if memory is tight.
- `prevent_upscaling` keeps smaller clips at their original size. The dancer stays at 640x480.
- `deliver_at_source_resolution` makes the writer reread larger originals one frame at a time for the master and review copy. The original background stays intact outside the replacement, cleanup and enabled ground mask. Generated regions retain working-size detail. Keep the source available until both files finish writing. Turn this setting off for working-size exports.

</details>

<details>
<summary><strong>Configure Claude or the local prompt writer</strong></summary>

Skip this setup for the included prompts. For a new character, **Claude** sends your text, the repaint and one contact sheet per window to Anthropic. The face writer sends the close-up instructions, head crop and full repaint. Writing all four original prompts cost about $0.37. [Set up credentials](#credentials) before running with Claude.

**To write prompts locally**

1. Put [Qwen3-VL 8B](https://huggingface.co/Comfy-Org/Boogu-Image/resolve/main/text_encoders/qwen3vl_8b_fp8_scaled.safetensors) in `ComfyUI/models/text_encoders/`.
2. Set `provider` to `local LLM (llm input)` on both prompt writers in 05 and 11. This turns on **Optional local writer** in 05.

</details>

<details>
<summary><strong>Check the swap, clean plate and face pass by section</strong></summary>

Read across each row. All the nodes are on the canvas. A name beside an input or output, such as `PLATE`, is a hidden link, and hovering over it shows the wire. ComfyUI 0.48 and later show one name for all the hidden links of an output. Older versions repeat it for each link.

1. **01 to 04**. Check the yellow removal mask and the repaint. Tracking defaults to one person. If it selects the wrong person, adjust the SAM text in 02 and check the rendered track in 07 too. The repaint keeps the shot's aspect ratio subject to model rounding.
2. **05 to 06**. To edit by hand, disconnect `idea` on **Remake Prompt** and paste all three parts from **Swap prompts** there. Keep the `---` lines between parts. For a changed swap, also update the face prompt or turn off **Refine face**.
3. **07 to 09**. Check the clean plate and matte in 08a. **Replace ground and shadow** adds a full-width lawn to carry Santa's shadow. With it off, inspect the ground for old shadows and design a separate ground matte if needed.
4. **10 to 14**. To edit the close-up by hand, disconnect `idea` on **Context-IR Prompt** in 11 and paste the full **Face prompt** there. Compare the tracked face pass with the base composite before finishing.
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

All **17 nodes** appear under **MiniMax H3 Pro** with `(H3 Pro)` at the end of each name. After a run, check the node for the actual canvas size and duration, prompt warnings, acceleration settings or window boundaries. While a long node runs, the same box shows the stage it's on, such as the window **Remake Chunked Sampler** is rendering or the prompt Claude is writing. If a node fails, the box says why.

[Canvas and prompts](#canvas-and-prompts)&emsp;[Generation](#generation-and-character-references)&emsp;[Sampling and refinement](#sampling-hi-res-and-refinement)&emsp;[Long shots](#long-shots-viggle-remake)&emsp;[Benchmarking](#benchmarking)

<img src="docs/images/nodes/chain.webp" width="944" alt="Canvas &amp; Timing wired into Context-IR Prompt after a run. Canvas &amp; Timing reads 960x768, 124 frames = 5.167 s. Context-IR Prompt reports the task, the sound setting, that it used the included example prompt, and the dialogue line it read.">

*Canvas & Timing and Context-IR Prompt from [Example 01](#01-animate-an-old-photo), after a run.*

### Canvas and prompts

**Canvas & Timing** fits the canvas to your image's aspect ratio and crops to fill by default. At the native setting, the short edge targets `768` px, the area tops out at `768x1344`, and both dimensions are multiples of `32`. The node snaps duration to H3's `17k+5` frame grid at 24 fps. The size of the second pass is set on [**Hi-Res Size**](#sampling-hi-res-and-refinement). The four `hires_` outputs here are for older workflows, and their `hires_scale` setting appears only while one of them is connected.

<details>
<summary>View the Canvas &amp; Timing node</summary>

<img src="docs/images/nodes/canvas_timing.webp" width="334" alt="Canvas &amp; Timing node with first_frame and last_frame inputs, its canvas and keyframe outputs, and the resolution, seconds, fit and aspect_without_image settings">

</details>

**Context-IR Prompt** writes H3's structured prompt from an idea and your keyframes. With a first frame connected and `enhance` on, you can leave `idea` blank to let the writer suggest motion. Text-to-video needs an idea. You can also paste a finished prompt for validation.

- **Provider.** The **Context-IR Prompt** nodes in the supplied workflows open with `included example prompt`. For a new prompt, choose `claude` or `local LLM (llm input)`. The node shows `claude_model` and `claude_effort` for Claude, or `temperature` and `max_tokens` for local writing. Only the local option loads the connected vision LLM. This node is separate from ComfyUI's paid partner node **MiniMax H3 Context IR (Prompt Enhancer)**.
- **Recording.** The optional `example_audio` input checks the trimmed recording locally in Example 05. For lip sync in your own workflow, connect audio to `drive_audio` on **Image to Video**. The prompt writer uses the words you enter in `dialogue`.
- **Video.** The optional `example_video` input checks the file locally before reusing the knight prompt in Example 06. Neither writer receives video through this input. In Example 12, `example_swap` checks the three swap prompts before reusing the face prompt.
- **Creative controls.** Set `sound`, `music`, `camera`, `motion` and verbatim `dialogue` to override the idea. The node enforces `sound` by setting disallowed music or soundscape fields to `N/A`.
- **Output.** Finished prompts skip generation. The node adds the alignment line and returns a lint report on every run.
- **Off switch.** With `enabled` off, the node writes nothing, makes no Claude call and skips every node after it, so a run stops there. Nodes that don't wait on it, such as the video model loaders, still run, and the next run reuses what they loaded. Example 02 wires it to **Render the video** so you can check the reference views first.
- **Checks.** Review negative phrasing, unwanted music, missing or altered dialogue, dialogue too long for the clip, short descriptions and cut timestamps beyond the end of the clip.

<details>
<summary>View the Context-IR Prompt node</summary>

<img src="docs/images/nodes/context_ir_prompt.webp" width="444" alt="Context-IR Prompt node with its canvas, frame and llm inputs, the idea and dialogue boxes, and the provider, sound, music, camera, motion and enhance settings, and the enabled switch">

</details>

**H3-Image Prompt** expands a short idea into the long caption H3-Image was trained on by running MiniMax's own prompt expander instructions (`MiniMax-H3-Image-PE`) on Claude or a local LLM. Keeps quoted text, names, counts, and stated styles intact, picks one of H3-Image's aspect ratios unless you set one yourself, and outputs canvas dimensions for a draft (4 MP by default) and a hi-res pass (2x width and height, H3-Image's native 16 MP).

[Example 08](#08-make-a-film-shot-from-text) opens with an included 16:9 caption. Select a writer to expand a different idea, or turn off `enhance` and set `aspect_ratio` to use your own text word for word.

<details>
<summary>View the H3-Image Prompt node</summary>

<img src="docs/images/nodes/h3_image_prompt.webp" width="444" alt="H3-Image Prompt node with the idea box, aspect_ratio, megapixels, hires_scale and provider settings, and its caption and canvas size outputs">

</details>

### Generation and character references

**Video to 24 fps** brings a clip to the only frame rate H3 works at. Put it right after **Load Video**. Examples 06, 07, 10 and 11 have it in place.

- **How it converts.** It picks the frame filmed nearest to each 24 fps frame, so speed, length and sound stay the same. Phone clips whose frame rate varies stay in sync, too.
- **What you may notice.** Dropping every fifth frame of a 30 fps clip can make a fast pan stutter slightly. A clip below 24 fps repeats frames.
- **24 fps clips** pass through untouched, including 23.976 fps.

<details>
<summary>View the Video to 24 fps node</summary>

<img src="docs/images/nodes/video_to_24.webp" width="369" alt="Video to 24 fps node with its video input and output">

</details>

**Image to Video** uses ComfyUI's native H3 conditioning. Leave both frame inputs disconnected for text-to-video.

- **First frame.** With `lock_first_frame` on by default, a zero denoise mask keeps the encoded first frame in the target latent. The advanced settings also expose `first_frame_strength`.
- **Lip sync.** Connect a recording to `drive_audio` and the audio VAE to `audio_vae`. H3 keeps the recording fixed and animates lips and motion to match it.

<details>
<summary>View the Image to Video node</summary>

<img src="docs/images/nodes/image_to_video.webp" width="321" alt="Image to Video node with its clip, vae, prompt, canvas and frame inputs, the drive_audio and audio_vae inputs, lock_first_frame, and the advanced first_frame_strength setting shown">

</details>

**Image + References to Video** feeds the `ref2va` model your first frame (`<Picture 1>`, anchored at frame 0 by default) plus up to eight character reference slots (`picture_2` through `picture_9`) so faces stay consistent across cuts and new camera angles.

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

See [Speed](#speed) for RTX 5080 benchmarks comparing `auto`, `dense int8`, and stock sampling, and [GPU support](#gpu-support) for acceleration requirements. If another node sets a custom attention backend upstream or downstream, **Fast Sampling** leaves it alone and only applies the fast blocks.

<details>
<summary>View the Fast Sampling node</summary>

<img src="docs/images/nodes/fast_sampling.webp" width="344" alt="Fast Sampling node with its model input, MODEL output, and speed setting">

</details>

[Choose a preset by looking at the results](#choosing-a-preset). **Sampling Preset** returns `model`, `sampler` and `sigmas` with the flow shift and optional Turbo LoRA for the selected H3 variant.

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

**Hi-Res Size** sets how large the second pass is. Connect `width` and `height` from **Canvas & Timing** and the original photo, not the fitted one, to `first_frame`. Its outputs go to **MiniMax H3 Latent Upscale With Model** and **Hi-Res Pass**.

- **Scale.** `hires_scale` multiplies the canvas. At `1.5`, 768p becomes about 2K. The latent upscaler gets worse below that.
- **Try another size.** The setting is separate from **Canvas & Timing** so that a change here leaves pass 1 and the prompt alone.
- **Older workflows.** Copies that use the `hires_` outputs on **Canvas & Timing** still work, but a new size renders pass 1 again. Reopen the template, or add this node and move those connections to it.

<details>
<summary>View the Hi-Res Size node</summary>

<img src="docs/images/nodes/hires_size.webp" width="394" alt="Hi-Res Size node with its width, height and frame inputs, the hires_scale setting, and the hi-res size and keyframe outputs">

</details>

**Hi-Res Pass** takes the first pass's audio and video latent from **MiniMax H3 Latent Upscale With Model**. It re-encodes keyframes at the larger size, optionally locks frame 0 again and freezes the audio by default. It reuses pass 1's text conditioning so Qwen3-VL doesn't run again. If the latent already has a strength mask, the node preserves it and reports when the mask controls frame 0.

<details>
<summary>View the Hi-Res Pass node</summary>

<img src="docs/images/nodes/hires_pass.webp" width="314" alt="Hi-Res Pass node with its positive, vae, samples and frame inputs, and the lock_first_frame and freeze_audio switches">

</details>

**Frames to AV Latent** prepares an existing video for refinement in H3's joint audio and video latent.

- **Frame rate.** Use 24 fps footage or [**Video to 24 fps**](#generation-and-character-references). A connected `fps` input with another value raises an error.
- **Soundtrack.** Connect audio to keep it frozen during refinement.
- **Length.** The node repeats the last frame to reach H3's `17k+5` grid. Trim the decoded result to the original `frame_count` output.
- **Regional control.** Connect a `strength` mask. A value of `0` preserves a region and `1` refines it fully. The mask applies at the footage's own size. **MiniMax H3 Latent Upscale With Model** drops it during resizing. For regional refinement, encode the footage at the target size and use **Region Hi-Res Latent**.

<details>
<summary>View the Frames to AV Latent node</summary>

<img src="docs/images/nodes/frames_to_av_latent.webp" width="344" alt="Frames to AV Latent node with frames, vae, strength, audio, audio_vae and fps inputs, and its LATENT and frame_count outputs">

</details>

**Region Hi-Res Latent** prepares a second pass for masked regional edits. It places an upscaled low-res preview latent into the full-res footage latent inside the masked region while leaving everything outside untouched for a refine pass around denoise `0.4`. Used in [FilmComp](https://github.com/bardisty/comfyui-filmcomp)'s Example 06 (*Change a sign in a moving shot*).

### Long shots (Viggle Remake)

**Remake Chunked Sampler, latent hold** re-renders a shot of any length with [Viggle Remake](https://huggingface.co/Viggle/Viggle-Remake). The source supplies motion, camera movement, framing and audio. Up to four pictures, often repainted frames, supply the new look.

Use H3 `fl2va` with Remake's swap or edit LoRA through **Load LoRA (Bypass, Model Only)**, the H3 text encoder and both VAEs. The node includes Viggle's conditioning, ported under Apache 2.0, so no separate Viggle node pack is required.

- **Window size.** Set `chunk_frames` to fit available VRAM. Try 124 frames at `short_edge` 480 on a 16 GB card. A single window covers up to 345 frames.
- **Overlap.** `overlap_frames` sets how much footage adjacent windows share. With `hold_frames` at 17, each new window holds a cycle of the previous window's raw latent from before its degraded tail. This keeps motion smooth across joins.
- **Keyframes.** Use `pins` to assign each picture to a frame. It acts as a keyframe in the window containing that frame and a look reference elsewhere. Repaint a pinned frame at the shot's aspect ratio, for example with **Scale Image to Total Pixels**, so it lines up with the frame. The sampler warns when the shapes differ.
- **Schedule.** The swap and edit LoRAs each have their own 6-step schedule. The sampler picks the one that fits the prompt, by the tag at the start of its summary: `[video editing + character replacement]` for swap or `[video editing]` for edit. **Remake Prompt** writes that tag. To use your own steps or sampler, connect `sigmas` or `sampler`. If the prompt doesn't fit the LoRA or the connected `sigmas`, the node says so before the first window renders.
- **Frame rate.** Connect **Get Video Components**' `fps` to `fps` here and on **Remake Prompt**, so footage that isn't 24 fps stops with an error before Claude writes or the sampler renders. [**Video to 24 fps**](#generation-and-character-references) converts it.
- **Prompt timing.** Timestamps restart in each window. Give `prompt` one part per window, separated by lines containing only `---`. **Remake Prompt** writes these parts automatically. Check `window_map` for the window boundaries.
- **Check the look first.** Set `windows_to_render` to 1 to render only the first window. Set it back to 0 for the whole shot, and the sampler reuses the finished window. **Remake Prompt** still writes every window's prompt before the first one renders. In Example 12, the compositing needs the whole shot. Check the first windows there by playing just the green **Raw swap before compositing** preview in 06.
- **Retries.** Keep `seed` fixed and give single windows another seed in `window_seeds`, counting from 1. `2:900` renders window 2 again with seed 900. If you like it, `2:900, 3:901` keeps it while you try window 3. Each window continues the one before it, so every window after a changed one renders again. Work from the first window to the last, with `windows_to_render` at the window you're working on.
- **Finished windows.** The sampler keeps up to 48 of them in memory, even if you stop a run. Restarting ComfyUI clears them, and so can running another workflow in between. The report lists each window's seed and render time. From the second window on, the node also estimates how long the rest will take.

<details>
<summary>View the Remake Chunked Sampler node</summary>

<img src="docs/images/nodes/remake_latent_hold.webp" width="454" alt="Remake Chunked Sampler, latent hold node with its model, text encoder, VAE, source and picture inputs, the prompt, and the window and retry settings">

</details>

**Remake Prompt** writes a six-section prompt for each window from one description of the change, such as “the dancer becomes a man dressed as Santa Claus”.

- **Included prompts.** Examples [07](#07-animate-a-new-character-through-a-long-shot), [11](#11-change-the-world-around-a-long-shot) and [12](#12-composite-santa-back-into-the-film) check the source clip and H3-Image instructions locally through `example_video` and `example_edit`. Choose a writer before changing the shot, repaint, idea or windows.
- **Input.** Set `task` for a character swap or scene edit. Paste a finished prompt into `idea` to check it without rewriting it.
- **Visual references.** For each window, Claude or a local vision LLM receives the repaints, a timestamped contact sheet sampled every half second and any detected cuts. The writer distinguishes pinned pictures from look references.
- **Sound.** Remake keeps the original audio. The LLM can't hear it, so describe it in `soundtrack` if you want it mentioned.
- **Validation.** The report flags missing sections or pictures, timestamps past the window's end and the word “dim”, which can darken the render.
- **Sampler wiring.** Connect the prompt, `chunk_frames`, `overlap_frames`, `hold_frames` and `pins` to **Remake Chunked Sampler** so its windows match the text.
- **Caching.** Claude writes windows in parallel. The 12-second example cost about 25 cents on Claude Opus 5.5. Unchanged windows can reuse cached prompts.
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

## Credits

MiniMax H3 Pro is a community project independent of MiniMax. The [sample media](example_workflows/media) comes from public-domain archives.

- The ship-deck photograph (1927-1939) is from the [Australian National Maritime Museum](https://www.flickr.com/photos/anmm_thecommons/7586565384/) on Flickr Commons.
- The two Paris frames are from [*Europe at Your Window*](https://archive.org/details/202272_Europe_At_Your_Window) (Kenneth Richter for Linjebuss, 1950), a 16 mm film in the Prelinger Archives.
- The cabinet card portrait (c. 1890) is by James N. Walton of Aurora, Indiana, [scanned by William Alden](https://commons.wikimedia.org/wiki/File:Unidentified_woman_(front_of_undated_cabinet_card)_(54422077792).jpg) and placed in the public domain.
- The Emily Dickinson reading is from [Selected Poems of Emily Dickinson](https://archive.org/details/dickinson_poems_bm_librivox), read by Becky Miller for LibriVox.
- The 1949 dancer clip is from [*Exercise and Health*](https://archive.org/details/Exercise1949) (Coronet Instructional Films), in the Prelinger Archives. The Santa clip in `example_workflows/media` is Example 07's render of it.

## License

`GPL-3.0-or-later`, matching ComfyUI. See [LICENSE](LICENSE). The MiniMax H3 models are distributed under MiniMax's own license.

<p align="center">
  <a href="#top"><img src="docs/images/icon.png" width="48" alt="MiniMax H3 Pro"><br>Back to top</a>
</p>
