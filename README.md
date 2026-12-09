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
repo into `ComfyUI/custom_nodes/` and install `requirements.txt` with ComfyUI's Python. The only package it adds is
`anthropic`, for the Claude prompt writers. The nodes are in the node library under MiniMax H3 Pro, and each name ends
in (H3 Pro).

The pack builds on ComfyUI's own H3 support, so it needs a ComfyUI recent enough to have the MiniMax H3 nodes (MiniMax
H3 Image to Video, for example). If ComfyUI lists the pack as IMPORT FAILED, update ComfyUI.

Versions 0.1.0 to 0.2.2 were flagged by the registry's security scan, which reacts to code patterns such as downloads
and reading API keys; 0.2.3 and later pass it. The pack's only network calls are to the Claude API and a one-time
download of MiniMax's prompt guides from GitHub. If ComfyUI listens on your network (`--listen 0.0.0.0`, for example)
and ComfyUI-Manager still refuses to install the pack, add the line `minimax-h3-pro` to `nodepack-whitelist.list` next
to ComfyUI-Manager's `config.ini` (in `ComfyUI/user/__manager/`).

- The Context-IR and reference prompt writers can use Claude, which needs an API key. See Credentials below. They
  also work with a local vision LLM instead.
- The Viggle sampler also needs the
  [ComfyUI-Viggle-Animate-H3](https://github.com/Saganaki22/ComfyUI-Viggle-Animate-H3) pack.
- Models lists the files each example needs and where they go.

## Models

Each example's Models note names the exact files it loads. They come from these repos.

| Model | Folder in `ComfyUI/models/` | From |
| --- | --- | --- |
| H3 video models (fl2va, ref2va), text encoder, video and audio VAEs | `diffusion_models/`, `text_encoders/`, `vae/` | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) |
| Turbo LoRAs, for the Turbo presets and the hi-res pass | `loras/` | [lightx2v/Minimax-h3-Turbo](https://huggingface.co/lightx2v/Minimax-h3-Turbo) |
| Latent upscaler, for the hi-res pass | `latent_upscale_models/` | [LBH-123-AI/Minimax_h3_latent_Upscaler](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler) |
| H3-Image and its VAE, for Generate Character References, example 07's repaint and examples 08 and 09 | `diffusion_models/`, `vae/` | [Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image) |
| SAM 3.1, for the face passes of examples 08 and 09 | `checkpoints/` | [Comfy-Org/sam3.1](https://huggingface.co/Comfy-Org/sam3.1/resolve/main/checkpoints/sam3.1_multiplex_fp16.safetensors) |
| Viggle-Animate model, LoRA and text embedding, for example 07 | `diffusion_models/`, `loras/`, `text_cond/` | [drbaph/Viggle-Animate-ComfyUI](https://huggingface.co/drbaph/Viggle-Animate-ComfyUI) |
| A local vision LLM such as qwen3vl_8b_fp8_scaled, to write prompts without Claude | `text_encoders/` | [Comfy-Org/Boogu-Image](https://huggingface.co/Comfy-Org/Boogu-Image) |

## Examples

The workflows are in [examples/](examples). Drag one into ComfyUI, or open it from Workflow > Browse Templates, under
this pack's name (minimax-h3-pro when it came from ComfyUI-Manager). All but 03, 08 and 09 start from files in
[examples/media](https://github.com/bardisty/comfyui-minimax-h3-pro/tree/main/examples/media), so download the ones
they use to `ComfyUI/input/` first. If you're new to H3, run 03 first. It's the quickest, and it needs
no photo and no API key, though its models are about 42 GB to download. The times are from an RTX 5080 with 16 GB of
VRAM and 64 GB of RAM.

| Example | Shows | Needs, besides the H3 models | Time |
| --- | --- | --- | --- |
| [01 Animate an old photo](examples/01_animate_an_old_photo.json) | Canvas & Timing, Context-IR Prompt, Image to Video, Hi-Res Pass | Claude API key, latent upscaler, Turbo LoRA | 14 min |
| [02 Keep faces through a cut](examples/02_keep_faces_through_a_cut.json) | Generate Character References, Image + References to Video | H3-Image, Claude API key, latent upscaler, Turbo LoRA | 27 min |
| [03 Make a scene from text](examples/03_make_a_scene_from_text.json) | Text to video, a finished prompt, the Turbo preset | Turbo LoRA | 4 min |
| [04 Fill the gap between two frames](examples/04_fill_the_gap_between_frames.json) | First and last frame, Hi-Res Pass with both frames | Claude API key, latent upscaler, Turbo LoRA | 16 min |
| [05 Make a photo speak a recording](examples/05_make_a_photo_speak.json) | Image to Video with drive_audio, Hi-Res Pass with frozen audio | Claude API key, latent upscaler, Turbo LoRA | 20 min |
| [06 Add a hi-res pass to a finished video](examples/06_hires_pass_on_a_video.json) | Frames to AV Latent, Hi-Res Pass on a saved video | Latent upscaler, Turbo LoRA | 9 min |
| [07 Animate a new character through a long shot](examples/07_new_character_long_shot.json) | Viggle Chunked Sampler, latent hold | The Viggle-Animate pack and models, H3-Image | 17 min |
| [08 Make a still from text](examples/08_make_a_still_from_text.json) | H3-Image Prompt, a hi-res pass and a face pass as H3-Image edits | H3-Image, Claude API key, SAM 3.1, the FilmComp and Photo Finish packs | 3 min |
| [09 Make a film shot from text](examples/09_make_a_film_shot_from_text.json) | An approved H3-Image keyframe, Image to Video, Hi-Res Pass, a head and eyes pass that keeps the lip sync, RTX 4K and a ProRes master | H3-Image, Claude API key, latent upscaler, Turbo LoRA, SAM 3.1, the FilmComp, Photo Finish and NVIDIA RTX packs | 32 min |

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

### Make a scene from text

[03_make_a_scene_from_text.json](examples/03_make_a_scene_from_text.json) renders a 5-second scene in a French bakery
from text alone, with two speakers, rain, oven noise and a quiet piano. Canvas & Timing makes a 16:9 canvas at 768p
because there's no image. Context-IR Prompt holds a finished prompt, so it passes it through without calling an LLM.
The render uses the Turbo preset, which is the Turbo LoRA at 8 steps. At 4 steps it took about 2 minutes, but the speech
came out slurred. The run took 4 minutes with the models already loaded.

![An old woman in a raincoat comes into a bakery, where the baker slides a tray of croissants onto the counter](docs/images/bakery.webp)

[Watch it with sound](docs/images/bakery.mp4). The woman says "Deux croissants, s'il vous plaît" and the baker answers
"Ils sortent du four, madame."

Claude wrote the prompt with Context-IR Prompt, from a four-sentence idea, the two lines of dialogue and a music
direction. The workflow's Read me note has all three. To make your own scene, replace the prompt with an idea like
that and fill in the dialogue and music. A small local LLM can write the prompt too, but in tests Qwen3-VL 8B and
Qwen3.5 9B added cuts that the idea didn't ask for, or dropped the dialogue, so check the report.

### Fill the gap between two frames

[04_fill_the_gap_between_frames.json](examples/04_fill_the_gap_between_frames.json) gives H3 the first and the
last frame of a real shot from 1950 and lets it make the 124 frames in between. The couple rides through Paris in an
open car. In the real shot she looks out at the street, turns to laugh with him, and looks away again. Context-IR
Prompt sees both frames, so Claude wrote an fl2va prompt about how the scene gets from one to the other, for about 8
cents. Image to Video locks frame 0 to the first frame. The last frame is conditioned but not locked, so the video
ends very close to it but not on the exact pixels. The Hi-Res Pass places both frames again at its size. The run took
16 minutes.

![H3's video from the two frames, next to the real 1950 shot](docs/images/example_gap.webp)

[Watch H3's version with sound](docs/images/paris_carriage.mp4). H3 made the sound too: the engine, the street and her
laugh. The real shot is in [FilmComp](https://github.com/bardisty/comfyui-filmcomp)'s examples, where example 05
replaces the young man with an older one.

### Make a photo speak a recording

[05_make_a_photo_speak.json](examples/05_make_a_photo_speak.json) makes the woman in a
cabinet card from about 1890 recite the first line of Emily Dickinson's "Hope is the Thing with Feathers", in the
voice of a LibriVox reading. Trim Audio Duration cuts the line out of the full track, because H3 starts the audio at
0:00. Image to Video gets it as drive_audio, which locks the recording into the latent and keeps it out of denoising,
so H3 draws her mouth to match the sound instead of making its own. Context-IR Prompt gets the same line as dialogue,
so the prompt describes that speech. Claude wrote it for about 7 cents. The run took 20 minutes.

![The cabinet card, then the woman reciting the line](docs/images/example_speak.webp)

[Watch it with sound](docs/images/hope.mp4). Her lips close for the "p" in "perches" and round for the "w" in
"without" and "words", at the times that Whisper finds those words in the recording.

To use your own recording, load it, set the trim to the part you want and seconds to the same length, and put the
words in dialogue.

### Add a hi-res pass to a finished video

[06_hires_pass_on_a_video.json](examples/06_hires_pass_on_a_video.json) runs the hi-res
pass on a video you already have, here example 03's Turbo render. You can try seeds quickly at 768p and refine only
the take you keep. Frames to AV Latent encodes the saved frames and sound into H3's latent, and the Hi-Res Pass
refines the picture in 4 Turbo steps with the sound frozen. Example 03's finished prompt goes with it, so no API key
is needed. The run took 9 minutes.

![A crop of example 03's Turbo render enlarged 1.5x, next to the same frame after the hi-res pass](docs/images/refine.jpg)

Frames to AV Latent takes any frame count. It pads up to H3's frame grid by repeating the last frame, and Image From
Batch trims the result back to the original count. For your own video, use the prompt from the run that made it, or
write one that describes it, because the hi-res pass follows the prompt as well as the picture. Set seconds on Canvas &
Timing to the video's length, and keep it at 24 fps. If the video started from a photo, connect the photo to Canvas &
Timing's first_frame, then first_frame to Context-IR Prompt and Image to Video and hires_first_frame to Hi-Res Pass,
and turn lock_first_frame on in Hi-Res Pass, so the refine keeps the photo as frame 0.

### Animate a new character through a long shot

[07_new_character_long_shot.json](examples/07_new_character_long_shot.json)
turns a dancer in a 12-second shot from 1949 into a 1920s flapper. H3-Image repaints one frame with the flapper in
her place, and Viggle-Animate renders the whole shot from that repaint, with the dancer's motion. The shot is 294
frames, so the Viggle Chunked Sampler renders it in three overlapping windows. Each window starts from the previous
window's raw latent, so the joins don't jump: at both joins the change from one frame to the next is the same as in
the original shot. It needs the
[ComfyUI-Viggle-Animate-H3](https://github.com/Saganaki22/ComfyUI-Viggle-Animate-H3) pack and its models. The run
took 17 minutes.

![The 1949 dancer next to the flapper that Viggle-Animate rendered in her place](docs/images/example_viggle.webp)

[Watch it with sound](docs/images/flapper.mp4). A face this small comes out soft, and
[FilmComp](https://github.com/bardisty/comfyui-filmcomp)'s example 05 shows how to refine one and put a new person
back on the original footage.

### Make a still from text

[08_make_a_still_from_text.json](examples/08_make_a_still_from_text.json)
turns one line of text into a finished 16 MP photograph with H3-Image. H3-Image Prompt has Claude write the long caption
that the model was trained on, using the instructions from MiniMax's own prompt expander, and picks the aspect ratio.
The caption costs about 4 cents. A 4 MP draft renders in 25 seconds, and Photo Finish's QA Gate holds the run there
until you approve it. The hi-res pass then redraws the draft at H3-Image's native 16 MP. A full-length figure's face is
small even at 16 MP, so SAM 3 finds the head, FilmComp's Person Crop cuts it out at 1536 px, H3-Image redraws it sharp,
and a second pass refines the eyes, which FilmComp's Detail Strength Mask blends in across the eyes only. Photo Finish
adds the tone, halation and grain. With the gate bypassed, the run took 2 minutes 12 seconds.

![The 4 MP draft, the 16 MP hi-res pass and the finished still, then her face before and after the face pass](docs/images/still.jpg)

The hi-res pass and the face pass are H3-Image edits: the picture goes in as `<Picture 1>` and comes out redrawn at full
denoise. The usual hi-res pass re-samples an upscale at a low denoise. On this model it gave crinkled skin and wormy
texture at denoise 0.3, 0.35 and 0.45. For the same reason the idea asks for a clean, noise-free photograph, and the grain
comes last.

### Make a film shot from text

[09_make_a_film_shot_from_text.json](examples/09_make_a_film_shot_from_text.json)
turns two lines of text, one for the picture and one for what happens, into a finished 4K shot with sound. It starts
from a keyframe instead of from text alone. H3-Image Prompt writes the keyframe's caption, H3-Image renders it at 4 MP
in 25 seconds, and Photo Finish's QA Gate holds the run there, so you choose the composition and the face on a still
instead of on an 8-minute render. Smart Tone and Smart Saturation grade the keyframe, and the video inherits the grade.
Context-IR Prompt looks at the keyframe and writes the video prompt with the line of dialogue. Image to Video locks
frame 0 to the keyframe, pass 1 renders at 768p, and Hi-Res Pass refines it at 2016×1152 with the keyframe at full
size and the sound frozen.

Then comes the head pass from FilmComp's example 05, Replace a person. SAM 3 tracks the head, Person Crop follows it at
768 px, and H3 refines the crop at denoise 0.4. Its conditioning anchors frame 0 to the same crop of the sharp
keyframe, Detail Strength Mask holds the mouth at 0.35 so the lips stay in sync with the frozen sound, and a second
pass refines only the band across the eyes. Paste Crop puts the head back through a feathered mask. Smart Halation
and Smart Grain add the glow and moving grain, RTX Video Super Resolution doubles the shot to 4032×2304, and FilmComp's
Write Video saves a 10-bit ProRes 422 HQ master next to the MP4. The run took 32 minutes, 16 of them for pass 1.

![The lighthouse keeper looks out to sea, turns to the camera and speaks while the lamp's beam sweeps the dusk sky](docs/images/keeper.webp)

[Watch it with sound](docs/images/keeper.mp4). He says "Forty years, and she has never once gone dark."

![His face in the hi-res pass, enlarged 2x, next to the finished 4K frame after the head and eyes pass](docs/images/keeper_face.jpg)

The grain goes on before the upscale. At 4K, 124 frames are 14 GB per copy, and grain after the upscale would need
three copies at once. RTX VSR's HIGHBITRATE_ULTRA mode keeps the grain; it comes out a little coarser than grain added
at 4K. To skip the upscale, bypass RTX Video Super Resolution.

## Nodes

**Canvas & Timing** applies H3's own canvas rule (768 px short edge, at most 768×1344, multiples of 32) to your image's
aspect ratio and crops instead of stretching. It snaps the length to H3's 17k+5 frame grid, and outputs the size and
keyframes for the hi-res pass.

**Context-IR Prompt** writes the structured prompt that H3 was trained on (H3-Context-IR) from an idea and the
keyframes, using Claude or a local vision LLM. You set the sound, camera, motion and dialogue, which is used word for
word, and code enforces the sound setting. Finished prompts pass through unchanged. Every prompt gets the alignment
line and a report that flags negative phrasing, music leaks, reworded dialogue, low detail and cut times past the end.
ComfyUI's partner node MiniMax H3 Context IR (Prompt Enhancer) writes the same format as a paid API call to MiniMax;
this node writes it with your own Claude key or a local model, and shows what it changed.

**H3-Image Prompt** writes the long caption that H3-Image was trained on from a short idea. It runs the instructions of
MiniMax's own prompt expander (MiniMax-H3-Image-PE) on Claude or a local LLM, instead of the expander model itself,
keeps text, names and counts from the idea exactly, and picks one of H3-Image's aspect ratios unless you fix one. It
outputs the canvas at that ratio for a draft (4 MP by default) and for a hi-res pass (twice the draft's width and
height, H3-Image's native 16 MP).

**Image to Video** is the stock conditioning plus a first-frame lock, which keeps frame 0 your image instead of a
regenerated copy. It can also lock an audio track into the latent, so the video is generated to match it.

**Image + References to Video** gives the ref2va model the first frame and up to eight character references, so faces
stay the same through cuts and new angles.

**Generate Character References** turns one photo into up to three reference views on a plain backdrop with H3-Image.
With the [Photo Finish](https://github.com/bardisty/comfyui-photo-finish) pack installed, it scores each view against the face that it matches best in the photo. When the photo is
black and white or sepia, the views are toned to match, because ref2va copies their color into the video. The report
shows the color score the node used to decide, and the tone setting overrides it.

**Hi-Res Pass** takes the first pass's upscaled latent, places the keyframes again at the new size, and keeps the
first pass's audio, so only the picture is refined.

**Sampling Preset** returns the model, sampler and sigmas for a preset. The presets are 30 steps of res_multistep,
MiniMax's 50-step Euler reference, and the Turbo LoRAs with the sampler and shift that each was trained with. Steps and
denoise at 0 use the preset's own values, so the hi-res preset runs at denoise 0.3 unless you set another.

**Frames to AV Latent** encodes existing 24 fps video for a refine, with an optional strength per region (0 keeps a region
exactly, 1 refines it fully) and the real audio frozen. Any frame count works. It pads up to H3's frame grid by
repeating the last frame, and its frame_count output gives the original count, to trim the decoded video back.

**Region Hi-Res Latent** is the second pass of a region regeneration. It puts the upscaled preview into the
footage's latent inside the region and keeps the footage everywhere else.
[FilmComp](https://github.com/bardisty/comfyui-filmcomp)'s example 06, Change a sign in a moving shot, uses it from
start to finish: a low-res preview of the region, upscaled, then this node and a refine at denoise 0.4.

**Viggle Chunked Sampler, latent hold** renders long Viggle-Animate shots in overlapping windows. Each window starts
from 17 frames of the previous window's raw latent, taken from before its degraded tail, so the joins don't show. It
also runs a hi-res pass from an upscaled preview, and can switch to a second reference still for later windows, for
example when an arm only comes into frame late in the shot.

After a run, most nodes show what they did on the node itself: the canvas size and the real duration, the prompt's
report, the padding, the sampler settings, the windows and joins.

## Credentials

The Claude writers look for a key in this order and use the first one they find. Create a key in the Claude Console
at [platform.claude.com](https://platform.claude.com), or sign in with `ant auth login` (3 below).

1. The file `anthropic_api_key.txt` in the ComfyUI user folder (`ComfyUI/user/`). Only ComfyUI reads it, so it can
   hold a key that you keep for ComfyUI alone.
2. `ANTHROPIC_API_KEY` or `ANTHROPIC_AUTH_TOKEN` in ComfyUI's environment. ComfyUI only sees a variable that was set
   before it started, so restart it after setting one.
3. A profile from `ant auth login`, the Anthropic command-line tool's sign-in.

No key is ever saved in a workflow.

## MiniMax's prompt guides

The Claude writers send MiniMax's official H3 prompt-writing guides with each request. The guides belong to MiniMax
and aren't included in this repo. They are downloaded from
[MiniMax-AI/MiniMax-H3](https://github.com/MiniMax-AI/MiniMax-H3) the first time they're needed, pinned to one
commit, and cached in `ComfyUI/user/minimax_h3_pro/guides/`. H3-Image Prompt uses the system and task prompts of
MiniMax's H3-Image prompt expander the same way, from
[MiniMaxAI/MiniMax-H3-Image-PE](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image-PE), checked against the hashes
that MiniMax publishes with them.

Each prompt Claude writes is kept in `ComfyUI/user/minimax_h3_pro/prompts/`, so running the same idea, settings, images
and seed again reuses it instead of paying for a new one, also after a restart. Change the seed for a new take.

## Credits

The photo of the couple on the ship is from the
[Australian National Maritime Museum](https://www.flickr.com/photos/anmm_thecommons/7586565384/) on Flickr Commons.
The two frames from Paris are from [*Europe at Your Window*](https://archive.org/details/202272_Europe_At_Your_Window)
(Kenneth Richter for Linjebuss, 1950), a public-domain 16 mm film in the Prelinger Archives.
The cabinet card is by James N. Walton of Aurora, Indiana, from about 1890, and was
[scanned by William Alden](https://commons.wikimedia.org/wiki/File:Unidentified_woman_(front_of_undated_cabinet_card)_(54422077792).jpg),
who put it in the public domain. The reading is from
[Selected Poems of Emily Dickinson](https://archive.org/details/dickinson_poems_bm_librivox), read by Becky Miller
for LibriVox, also in the public domain. The dancer is from
[*Exercise and Health*](https://archive.org/details/Exercise1949) (Coronet Instructional Films, 1949), a public-domain
film in the Prelinger Archives.

## License

GPL-3.0-or-later, the same license as ComfyUI. See [LICENSE](LICENSE). The H3 models are under MiniMax's own license.
