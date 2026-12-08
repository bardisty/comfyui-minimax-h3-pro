<p align="center"><img src="docs/images/icon.png" width="128" alt=""></p>

<h1 align="center">MiniMax H3 Pro</h1>

MiniMax H3 Pro is a set of ComfyUI nodes for the MiniMax H3 video model. They fix what ComfyUI's H3 templates get
wrong, add a hi-res pass and character references, and run long shots through Viggle-Animate without visible joins.
It is a community pack and isn't made by MiniMax.

![A 1930s photo of a couple on a ship's deck, then the video that starts from it](docs/images/hero.webp)

*A photo from 1927 to 1939, animated with Context-IR Prompt, Image to Video and the Hi-Res Pass. The man says "We'll
see the harbor lights tonight" and the woman turns to him. [Watch it with sound](docs/images/ship_deck.mp4).*

## Install

Search for MiniMax H3 Pro in ComfyUI-Manager and install it, then restart ComfyUI. To install it by hand, clone this
repo into `ComfyUI/custom_nodes/`. The nodes need no Python packages beyond the ones that ComfyUI already has.

- The Context-IR and reference prompt writers can use Claude, which needs the `anthropic` package
  (`pip install anthropic` with ComfyUI's Python) and an API key. See Credentials below. They also work with a local
  vision LLM instead.
- The Viggle sampler also needs the
  [ComfyUI-Viggle-Animate-H3](https://github.com/Saganaki22/ComfyUI-Viggle-Animate-H3) pack.
- The H3 models come from [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3), and the Turbo LoRAs
  from [lightx2v/Minimax-h3-Turbo](https://huggingface.co/lightx2v/Minimax-h3-Turbo).

## Examples

The workflows are in [examples/](examples). Copy [examples/media/ship_deck_couple_1930s.jpg](examples/media) to
`ComfyUI/input/h3_pro_examples/` and drag a workflow into ComfyUI. The times below are from an RTX 5080.

### Animate an old photo

[01_animate_an_old_photo.json](examples/01_animate_an_old_photo.json) made the video at the top. Canvas & Timing fits
the photo to 960×768 and 124 frames. Context-IR Prompt sends the idea, one line of dialogue and the photo to Claude,
which wrote H3's structured prompt for about 7 cents. Image to Video locks frame 0 to the photo, so the video opens on
the real picture. Pass 1 renders in 30 steps, then the Hi-Res Pass refines it at 1440×1152 in 4 Turbo steps and keeps
pass 1's sound. The run took 14 minutes.

![The man's face in pass 1, enlarged, and after the Hi-Res Pass](docs/images/hires.jpg)

<details>
<summary>The prompt that Claude wrote</summary>

```text
For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.

integrated_multimodal_description: [Shot 1] Live-action, vintage black-and-white film with fine grain and soft contrast, a medium shot frames a man and a woman seated side by side on a wooden slatted bench on the deck of an ocean liner, exactly as shown in <Picture 1>, preserving their appearance, clothing, poses, the monochrome tonality and the deck layout. On the left sits a heavyset middle-aged man with short, slicked-back dark hair and round wire-rimmed glasses, wearing a dark wool suit jacket, a pale shirt, a dark striped tie and a white folded pocket square; his right hand rests on his thigh, loosely holding a tobacco pipe with its bowl pointing toward the lower left. On the right sits a woman in a dark cloche hat fastened with a round decorative pin, short dark curls framing her cheek, a long strand of pearls, and a dark long-sleeved dress printed with small light flowers, its ruffled collar pinned with a small bow brooch at the shoulder; her hands are clasped in her lap and her eyes are lowered toward them. Behind them, the white painted superstructure of the ship rises with a round porthole and a circular emblem, a deck railing runs across the middle distance, and soft-focus passengers in suits stand along the rail on the right, while a covered dark bench and bare deck planks fill the left background. Soft, diffuse daylight falls from the upper left across their faces. The camera pushes in with small amplitude at slow speed toward the couple. The man turns his head slowly to his left, his chin lifting slightly as his gaze settles on the woman's face, and the middle-aged man with a low, warm, unhurried baritone voice (S1) says softly: <d>[English] We'll see the harbor lights tonight.</d> His thumb shifts along the pipe stem as he speaks. The woman's eyelids rise, her head turns a few degrees toward him, and her eyes meet his; the corners of her mouth draw upward into a small, closed-lip smile while her clasped fingers loosen and resettle against her lap. A sea breeze moves across the deck, lifting and rippling the printed hem of her dress over her knees and stirring the ruffle of her collar, while the pearls sway slightly against the fabric. In the background, the blurred passengers walk slowly along the rail from right to left, their dark silhouettes passing behind the railing posts. The shot ends with the man facing her, the pipe still resting in his hand, and the woman holding his gaze with her gentle smile, the black-and-white grain flickering softly across the frame.

overall_soundscape: A steady sea breeze rushes softly across the open deck while waves wash against the hull far below and the ship's engines hum low and constant. Slow footsteps of passengers tap on the wooden deck planks near the rail, faint murmuring voices drift from the background, the bench slats creak slightly as the man shifts, and the fabric of the woman's dress flutters lightly in the wind.

non_diegetic_music: N/A
```

</details>

![The workflow in ComfyUI, one row from the photo to the saved video, shown in two bands](docs/images/workflow_animate.png)

### Keep faces through a cut

[02_keep_faces_through_a_cut.json](examples/02_keep_faces_through_a_cut.json) renders 6.6 seconds of video that cuts
from the couple to a close-up of the woman. In the close-up her face is larger and seen from a new angle, so H3 has to
draw detail that the photo doesn't have. Generate Character References makes front and three-quarter views of each person from
the photo with H3-Image. Image + References to Video gives the ref2va model the photo as the first frame and the four
views as references, and Context-IR Prompt writes the prompt in ref2va's format so that it names them. The run took
27 minutes.

![Front and three-quarter views of the man and the woman, with their identity scores](docs/images/references.jpg)

![The couple on the deck, then a cut to a close-up of the woman smiling](docs/images/example_cut.webp)

[Watch it with sound](docs/images/ship_deck_cut.mp4).

## Nodes

**Canvas & Timing** applies H3's own canvas rule (768 px short edge, at most 768×1344, multiples of 32) to your image's
aspect ratio and crops instead of stretching. It snaps the length to H3's 17k+5 frame grid, and outputs the size and
keyframes for the hi-res pass.

**Context-IR Prompt** writes the structured prompt that H3 was trained on (H3-Context-IR) from an idea and the
keyframes, using Claude or a local vision LLM. You set the sound, camera, motion and dialogue, which is used word for
word, and code enforces the sound setting. Finished prompts pass through unchanged. Every prompt gets the alignment
line and a report that flags negative phrasing, music leaks, reworded dialogue, low detail and cut times past the end.

**Image to Video** is the stock conditioning plus a first-frame lock, which keeps frame 0 your image instead of a
regenerated copy. It can also lock an audio track into the latent, so the video is generated to match it.

**Image + References to Video** gives the ref2va model the first frame and up to eight character references, so faces
stay the same through cuts and new angles.

**Generate Character References** turns one photo into up to three reference views on a plain backdrop with H3-Image.
With Photo Finish installed, it scores each view against the face that it matches best in the photo. When the photo is
black and white or sepia, the views are toned to match, because ref2va copies their color into the video. The report
shows the color score the node used to decide, and the tone setting overrides it.

**Hi-Res Pass** takes the first pass's upscaled latent, places the keyframes again at the new size, and keeps the
first pass's audio, so only the picture is refined.

**Sampling Preset** returns the model, sampler and sigmas for a preset. The presets are 30 steps of res_multistep,
MiniMax's 50-step Euler reference, and the Turbo LoRAs with the sampler and shift that each was trained with.

**Frames to AV Latent** encodes existing video for a refine, with an optional strength per region (0 keeps a region
exactly, 1 refines it fully) and the real audio frozen.

**Region Hi-Res Latent** is the second pass of a region regeneration. It puts the upscaled preview into the
footage's latent inside the region and keeps the footage everywhere else.

**Viggle Chunked Sampler (latent hold)** renders long Viggle-Animate shots in overlapping windows. Each window starts
from the previous window's last 17 frames as raw latent, so the joins don't show. It also runs a hi-res pass from an
upscaled preview, and can switch to a second reference still for later windows, for example when an arm only comes
into frame late in the shot.

## Credentials

The Claude writers look for a key in this order and use the first one they find.

1. The file `anthropic_api_key.txt` in the ComfyUI user folder (`ComfyUI/user/`). Only ComfyUI reads it, so it can
   hold a key that you keep for ComfyUI alone.
2. `ANTHROPIC_API_KEY` or `ANTHROPIC_AUTH_TOKEN` in ComfyUI's environment.
3. `ANTHROPIC_API_KEY` in Windows' user or system environment variables.
4. An `ant auth login` profile.

No key is ever saved in a workflow.

## MiniMax's prompt guides

The Claude writers send MiniMax's official H3 prompt-writing guides with each request. The guides belong to MiniMax
and aren't included in this repo. They are downloaded from
[MiniMax-AI/MiniMax-H3](https://github.com/MiniMax-AI/MiniMax-H3) the first time they're needed, pinned to one
commit, and cached in `ComfyUI/user/minimax_h3_pro/guides/`.

## Photo credit

The photo is from the [Australian National Maritime Museum](https://www.flickr.com/photos/anmm_thecommons/7586565384/)
on Flickr Commons.

## License

GPL-3.0-or-later, the same license as ComfyUI. See [LICENSE](LICENSE). The H3 models are under MiniMax's own license.
