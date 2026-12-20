"""Included prompts belong to the shipped scenes, independent of the user's Claude cache."""

import filecmp
from pathlib import Path

import torch

PROVIDER = "included example prompt"
MEDIA = Path(__file__).resolve().parents[1] / "example_workflows" / "media"
FILM_IDEA = "Turn the dancer into a man dressed as Santa Claus."
# The editor uses the example number for immediate feedback. API runs can omit workflow metadata, so the
# server identifies the scene by its original idea and media before reading any prompt.
IMAGE_SCENES = {
    "08": {
        "inputs": {
            "idea": "A street-food cook in her fifties glances at the camera mid-toss, noodles in the air above a "
                    "blackened wok. Her sleeves are rolled up and a cloth holds back her hair. Waist-up film still "
                    "at a busy night market, with flames under the wok and steam rising through warm lantern light.",
            "aspect_ratio": "16:9",
        },
    },
}

SCENES = {
    "01": {
        "first_frame": "ship_deck_couple_1930s.jpg",
        "last_frame": None,
        "length": 124,
        "inputs": {
            "idea": "On the deck of an ocean liner. The man turns his head toward the woman and speaks to her quietly. "
                    "She lifts her eyes from her hands, looks at him and smiles a little. A sea breeze stirs the hem of "
                    "her dress, and the passengers behind them walk slowly along the rail. The picture stays black and "
                    "white, like the photo.",
            "dialogue": 'The man, softly: "We\'ll see the harbor lights tonight."',
            "camera": "auto",
            "motion": "natural",
            "sound": "effects & ambience, no music",
            "music": "",
            "reference_notes": "",
            "prompt_format": "auto",
        },
    },
    "02": {
        "first_frame": "ship_deck_couple_1930s.jpg",
        "last_frame": None,
        "length": 158,
        "portraits": [
            {"subject": "the man in round glasses", "view_1": "front portrait", "view_2": "three-quarter right",
             "enabled": True, "extra": "", "tone": "auto"},
            {"subject": "the woman in the dark hat", "view_1": "front portrait", "view_2": "three-quarter left",
             "enabled": True, "extra": "", "tone": "auto"},
        ],
        "inputs": {
            "idea": "On the deck of an ocean liner. The man turns to the woman and speaks to her quietly. Then cut "
                    "to a close-up of the woman from the front: she turns toward him, her face lighting up in a smile, "
                    "the pearls catching the light. The picture stays black and white, like the photo.",
            "dialogue": 'The man, softly: "We\'ll see the harbor lights tonight."',
            "camera": "auto",
            "motion": "natural",
            "sound": "effects & ambience, no music",
            "music": "",
            "reference_notes": "<Picture 2> and <Picture 3> are the man, <Picture 4> and <Picture 5> the woman, "
                               "made from the photo.",
            "prompt_format": "ref2va",
        },
    },
    "03": {
        "first_frame": None,
        "last_frame": None,
        "length": 124,
        "inputs": {
            "idea": "Live-action 35mm film in crisp bright afternoon sunlight inside a cheerful retro ice cream parlor "
                    "with mint-green subway tiles, chrome fixtures, and a glass counter filled with colorful pastel "
                    "scoops. On the right stands a stern medieval knight in heavily weathered, gleaming steel plate "
                    "armor and chainmail with his helmet visor flipped up, holding a small paper napkin politely in "
                    "his gauntleted hand. On the left behind the counter, a casual young scoop-shop worker in a pink "
                    "striped apron holds up a pastel pink cotton-candy ice cream cone as the camera slowly pushes in "
                    "on their deadpan exchange.",
            "dialogue": "worker: [English] Want rainbow sprinkles on the cotton candy?\n"
                        "knight: [English] Obviously. I am not a barbarian.",
            "camera": "auto",
            "motion": "auto",
            "sound": "auto",
            "music": "Playful, light plucked pizzicato strings at a jaunty unhurried tempo, staying quiet beneath the "
                     "voices and the soft clink of steel armor.",
            "reference_notes": "",
            "prompt_format": "auto",
        },
    },
    "04": {
        "first_frame": "paris_carriage_1950_first.jpg",
        "last_frame": "paris_carriage_1950_last.jpg",
        "length": 124,
        "inputs": {
            "idea": "A young couple rides through central Paris in 1950, moving forward down a busy street. She looks "
                    "out at the street, then turns to him and laughs at something he says, and by the end she looks out "
                    "at the street again while he keeps smiling. The street, the cars and the people on the pavement "
                    "slide past as they ride. Keep the look of the 16 mm color film: its grain, its colors and the edges "
                    "of the film frame.",
            "dialogue": "",
            "camera": "auto",
            "motion": "natural",
            "sound": "effects & ambience, no music",
            "music": "",
            "reference_notes": "",
            "prompt_format": "auto",
        },
    },
    "05": {
        "first_frame": "cabinet_card_woman_1890.jpg",
        "last_frame": None,
        "length": 158,
        "audio": {"file": "hope_is_the_thing_librivox.mp3", "start_index": 13.55, "duration": 6.45},
        "inputs": {
            "idea": "A studio portrait from about 1890. The woman recites a poem aloud in a calm, warm voice, looking "
                    "just past the camera. Her lips form each word; she blinks and her head moves a little as she speaks, "
                    "and her eyes brighten on the last words. The picture stays black and white, with the soft vignette "
                    "and paper texture of the cabinet card.",
            "dialogue": "woman: [English] Hope is the thing with feathers that perches in the soul, and sings the tune "
                        "without the words",
            "camera": "static",
            "motion": "subtle",
            "sound": "effects & ambience, no music",
            "music": "",
            "reference_notes": "",
            "prompt_format": "auto",
        },
    },
    "08": {
        "caption": "08",
        "last_frame": None,
        "length": 124,
        "inputs": {
            "idea": "She tosses the noodles high in the wok and flames flare up around the pan, then she looks up at "
                    "the camera with a sly smile and speaks. Steam drifts through the lantern light, and out-of-focus "
                    "customers move past the stalls behind her. The camera holds still.",
            "dialogue": 'The cook, with a sly smile: "Thirty seconds on the fire. Any longer and they go soft."',
            "camera": "static",
            "motion": "natural",
            "sound": "effects & ambience, no music",
            "music": "",
            "reference_notes": "",
            "prompt_format": "auto",
        },
    },
    "12": {
        "swap": "12",
        "prompt": "12_face",
        "length": 294,
        "inputs": {
            "idea": FILM_IDEA + " Show the resulting character throughout, as a continuous close-up. Match the "
                    "reference identity, expression, lighting and film texture. No transformation on screen.",
            "dialogue": "",
            "camera": "auto",
            "motion": "natural",
            "sound": "effects & ambience, no music",
            "music": "",
            "reference_notes": "Picture 1 is the head crop. Picture 2 shows the same character in the full shot. "
                               "Keep the identity and costume consistent.",
            "prompt_format": "ref2va",
        },
    },
}
# Example 06 refines the saved take from 03. The two workflows share one prompt and its original inputs.
SCENES["06"] = dict(SCENES["03"], video="knight_turbo.mp4", prompt="03")

# Remake uses a different prompt format and restarts its timestamps in every window.
REMAKE_SCENES = {
    "07": {
        "video": "dancer_1949.mp4",
        "length": 294,
        "pins": [72],
        "edit": "Edit <Picture 1>. Replace the young woman in the light blouse and dark shorts who is dancing on the "
                "lawn with a man dressed as Santa Claus. He stands in exactly the same pose, at the same size and in the "
                "same place on the lawn, with his arms spread the same way and his hands empty. The lawn, the hedges "
                "and the white house behind him are unchanged. Everything else in <Picture 1> stays exactly the same, "
                "including the black-and-white tones, the bright sunlight and the soft focus and fine grain of the "
                "1949 16 mm film frame.",
        "inputs": {
            "idea": "The dancer becomes a man dressed as Santa Claus.",
            "task": "swap (people)",
            "chunk_frames": 124,
            "overlap_frames": 39,
            "hold_frames": 17,
            "soundtrack": "",
        },
    },
    "11": {
        "video": "santa_1949.mp4",
        "length": 294,
        "pins": [84],
        "edit": "Edit <Picture 1>. Turn the sunny summer afternoon into a snowy winter evening after a snowfall. "
                "Deep fresh snow covers the whole lawn, sits in a thick layer on top of the hedges with their dark "
                "leaves still showing below it, and lies on the window sills, on the door step and along the edge "
                "of the roof. The sky is the soft gray of early evening, and bright lamplight glows white in every "
                "window of the white house and in the lamp beside the door. The man dressed as Santa Claus dancing "
                "on the lawn stays exactly the same: the same pose, at the same size and in the same place, with "
                "his arms spread wide to both sides as in <Picture 1>, in the same Santa suit, hat, beard, belt and "
                "boots. Everything else in <Picture 1> stays the same: the whole frame stays black and white, with "
                "the same gray tones, the framing and the soft focus and fine grain of the 1949 16 mm film frame.",
        "inputs": {
            "idea": "The summer afternoon becomes a snowy winter evening after a snowfall: deep snow on the lawn, on "
                    "top of the hedges and along the roof, a soft gray evening sky and bright lamplight in every "
                    "window. The man dressed as Santa Claus and his dance stay exactly the same, and his arms, hands "
                    "and legs stay clearly visible against the snow in every frame.",
            "task": "edit (objects, setting, weather, light)",
            "chunk_frames": 124,
            "overlap_frames": 39,
            "hold_frames": 17,
            "soundtrack": "",
        },
    },
    "12": {
        "video": "dancer_1949.mp4",
        "length": 294,
        "pins": [72],
        "edit": "Edit <Picture 1>. " + FILM_IDEA + " Keep the exact pose, gaze, hand positions, framing, light, "
                "color palette and texture of the photograph. Preserve the background and everyone else.",
        "inputs": {
            "idea": FILM_IDEA,
            "task": "swap (people)",
            "chunk_frames": 124,
            "overlap_frames": 39,
            "hold_frames": 17,
            "soundtrack": "",
        },
    },
}


def _matches_photo(frame, filename):
    if filename is None:
        return frame is None
    if frame is None or frame.ndim != 4:
        return False

    from comfy_api.latest import InputImpl
    from .nodes import FITS, RESOLUTIONS, fit_image, h3_canvas

    # Decode the pack's own JPEG the same way as Load Image, then fit it like Canvas & Timing. This allows draft
    # resolutions and both fit settings without hardcoding pixel hashes tied to a particular JPEG decoder.
    path = MEDIA / filename
    photo = InputImpl.VideoFromFile(str(path)).get_components().images.to(dtype=frame.dtype, device="cpu")
    height, width = frame.shape[1:3]
    if (width, height) not in {h3_canvas(photo.shape[2], photo.shape[1], edge) for edge in RESOLUTIONS.values()}:
        return False
    actual = frame.detach().cpu()
    return any(torch.equal(actual, fit_image(photo, width, height, fit)) for fit in FITS)


def _queued_writer(hidden):
    graph = getattr(hidden, "prompt", None) or {}
    return graph, graph.get(str(getattr(hidden, "unique_id", "")), {}).get("inputs", {})


def _matches_portraits(hidden, ref_names, portraits):
    # Example 02 lets users reroll either person's views. Check the source and wiring of the views
    # in the queued graph, since comparing generated pixels would tie the prompt to one seed and GPU.
    graph, writer = _queued_writer(hidden)
    slots = [f"picture_{i}" for i in range(2, 2 + 2 * len(portraits))]
    if ref_names != slots:
        return False
    first = writer.get("first_frame")
    if not first or first[1] != 0:
        return False
    photo = graph.get(first[0], {}).get("inputs", {}).get("first_frame")
    for i, expected in enumerate(portraits):
        front = writer.get("character_refs." + slots[2 * i])
        side = writer.get("character_refs." + slots[2 * i + 1])
        if not front or front[1] != 0 or side != [front[0], 1]:
            return False
        generator = graph.get(front[0], {})
        inputs = generator.get("inputs", {})
        if generator.get("class_type") != "MiniMaxH3ProGenerateReferences" or not photo or inputs.get("image") != photo:
            return False
        if any(inputs.get(name) != value for name, value in expected.items()):
            return False
    return True


def _matches_audio(audio, sample):
    if sample is None:
        return audio is None
    if audio is None:
        return False

    # Use Load Audio's decoder and Trim Audio Duration's sample boundaries. The canvas rounds
    # to whole frame groups, so two different excerpts can have the same video length.
    from comfy_extras.nodes_audio import load

    waveform, rate = load(str(MEDIA / sample["file"]))
    start = round(sample["start_index"] * rate)
    end = start + round(sample["duration"] * rate)
    return audio["sample_rate"] == rate and torch.equal(audio["waveform"].cpu(), waveform[None, :, start:end])


def _check_refine_source(hidden, video):
    # Examples 03 and 06 share the knight prompt and duration. Follow this writer's canvas
    # in the queued graph so disconnecting example_video cannot turn 06 into 03, even in API exports.
    graph, writer = _queued_writer(hidden)

    def upstream(link, kind):
        if not isinstance(link, (list, tuple)) or len(link) != 2:
            return {}
        node = graph.get(link[0], {})
        return node.get("inputs", {}) if node.get("class_type") == kind else {}

    canvas = upstream(writer.get("length"), "MiniMaxH3ProCanvas")
    clip = upstream(canvas.get("first_frame"), "GetVideoComponents").get("video")
    if clip and (video is None or writer.get("example_video") != clip):
        raise ValueError("Example 06 needs the same Finished video connected to example_video and Get Video Components. "
                         "Reconnect it, paste your clip's full prompt into idea, or select a writer. No API call was made.")


def _matches_video(video, filename):
    if video is None:
        return False
    from comfy_api.latest import InputImpl

    # Load Video holds a path. Compare the small shipped file without decoding a second batch of frames.
    if not isinstance(video, InputImpl.VideoFromFile):
        return False
    source = video.get_stream_source()
    if not isinstance(source, str) or video.get_active_trim_window() != (0, 0):
        return False
    if not filecmp.cmp(source, MEDIA / filename, shallow=False):
        return False
    if hasattr(video, "get_active_crop_rect"):
        return video.get_active_crop_rect() is None
    # Before ComfyUI 0.46.2 a crop only shows up in the reported dimensions.
    return video.get_dimensions() == InputImpl.VideoFromFile(source).get_dimensions()


def _prompt(number):
    return Path(__file__).with_name(f"example_{number}.txt").read_text(encoding="utf-8").strip()


def read_remake(video, edit, length, pins, n_refs, **inputs):
    number = next((key for key, scene in REMAKE_SCENES.items() if scene["inputs"]["idea"] == inputs["idea"]), None)
    if number is None:
        raise _mismatch("idea")
    scene = REMAKE_SCENES[number]
    changed = [name for name, value in scene["inputs"].items() if inputs[name] != value]
    clip_changed = length != scene["length"] or not _matches_video(video, scene["video"])
    if clip_changed:
        changed.append("source clip")
    if pins != scene["pins"] or n_refs != len(scene["pins"]):
        changed.append("reference frame")
    # H3-Image can produce slightly different pixels on different machines. Check the shared edit text.
    if edit != scene["edit"]:
        changed.append("repaint instructions")
    if changed:
        raise _mismatch(", ".join(changed), scene["video"] if clip_changed else None)
    return _prompt(number)


def _caption(number):
    return Path(__file__).with_name(f"example_{number}_caption.txt").read_text(encoding="utf-8").strip()


def read_caption(idea, aspect_ratio):
    inputs = IMAGE_SCENES["08"]["inputs"]
    if idea != inputs["idea"]:
        raise _mismatch("keyframe idea")
    if aspect_ratio != inputs["aspect_ratio"]:
        raise _mismatch("keyframe aspect ratio")
    return _caption("08")


def read(first_frame, last_frame, ref_names, length, example_audio=None, example_video=None, example_caption=None,
         example_swap=None, hidden=None, **inputs):
    number = next((key for key, scene in SCENES.items() if scene["inputs"]["idea"] == inputs["idea"]
                   and ("video" in scene) == (example_video is not None)), None)
    if number is None:
        raise _mismatch("idea")
    scene = SCENES[number]
    if number in ("03", "06"):
        _check_refine_source(hidden, example_video)
    if example_video is not None and not _matches_video(example_video, scene["video"]):
        raise ValueError("The included example prompt is for the original knight video. Paste your clip's full prompt "
                         "into idea, or describe the shot and select claude or local LLM (llm input) in provider. "
                         f"{_restore(scene['video'])} "
                         "No API call was made.")
    changed = [name for name, value in scene["inputs"].items() if inputs[name] != value]
    if length != scene["length"]:
        changed.append("duration")
    if "swap" in scene:
        # Both views come from the repaint. Check the upstream swap text and the two reference slots,
        # allowing the generated pixels and tracked crop to vary between runs.
        if example_swap != _prompt(scene["swap"]):
            changed.append("swap prompt")
        if first_frame is None or last_frame is not None or ref_names != ["picture_2"]:
            changed.append("head crop or full repaint")
        if changed:
            raise _mismatch(", ".join(changed))
        return _prompt(scene["prompt"])
    if "portraits" in scene:
        if not _matches_portraits(hidden, ref_names, scene["portraits"]):
            changed.append("character references or picture order")
    elif ref_names:
        changed.append("additional images")
    samples = []
    if not changed:
        if "caption" in scene:
            # The cook's keyframe is generated. Let QA Gate reroll the still without tying it to exact pixels.
            if first_frame is None:
                changed.append("first frame")
            if example_caption != _caption(scene["caption"]):
                changed.append("keyframe caption")
        elif not _matches_photo(first_frame, scene["first_frame"]):
            changed.append("first frame" if scene["last_frame"] else "photo")
            samples.append(scene["first_frame"])
        if not _matches_photo(last_frame, scene["last_frame"]):
            changed.append("last frame")
            samples.append(scene["last_frame"])
        if not _matches_audio(example_audio, scene.get("audio")):
            changed.append("recording or trim")
            samples.append(scene.get("audio", {}).get("file"))
    if changed:
        raise _mismatch(", ".join(changed), *samples)
    return _prompt(scene.get("prompt", number))


def _restore(*samples):
    files = " or ".join(name for name in samples if name)
    if files:
        return (f"If you replaced {files} in ComfyUI/input/, rename your copy first. "
                "Open the original template to copy any missing samples.")
    return "Open the original template to reset the settings."


def _mismatch(changed, *samples):
    return ValueError(f"The included example prompt no longer matches your {changed}. Choose claude or local LLM "
                      f"(llm input) in provider to write a new prompt. {_restore(*samples)} This node made no API call.")
