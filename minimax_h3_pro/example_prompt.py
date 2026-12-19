"""The included prompt belongs to the shipped scene, independent of the user's Claude cache."""

from pathlib import Path

import torch

PROVIDER = "included example prompt"
# Share the scene with the frontend for immediate feedback. Always check the actual inputs again at execution,
# including API runs without workflow metadata and photos replaced under the same filename.
SCENE = {
    "id": "01",
    "photo": "ship_deck_couple_1930s.jpg",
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
}


def _matches_photo(frame):
    from comfy_api.latest import InputImpl
    from .nodes import FITS, RESOLUTIONS, fit_image, h3_canvas

    if frame is None:
        return False
    # Decode the pack's own JPEG the same way as Load Image, then fit it like Canvas & Timing. This allows draft
    # resolutions and both fit settings without hardcoding pixel hashes tied to a particular JPEG decoder.
    path = Path(__file__).resolve().parents[1] / "examples" / "media" / SCENE["photo"]
    photo = InputImpl.VideoFromFile(str(path)).get_components().images.to(dtype=frame.dtype, device="cpu")
    height, width = frame.shape[1:3]
    if (width, height) not in {h3_canvas(photo.shape[2], photo.shape[1], edge) for edge in RESOLUTIONS.values()}:
        return False
    actual = frame.detach().cpu()
    return any(torch.equal(actual, fit_image(photo, width, height, fit)) for fit in FITS)


def read(first_frame, last_frame, refs, length, **inputs):
    changed = [name for name, value in SCENE["inputs"].items() if inputs[name] != value]
    if length != SCENE["length"]:
        changed.append("duration")
    if last_frame is not None or refs:
        changed.append("additional images")
    if not changed and not _matches_photo(first_frame):
        changed.append("photo")
    if changed:
        raise ValueError("The included example prompt no longer matches your %s. Choose claude or local LLM (llm input) "
                         "in provider to write a new prompt, or reopen Example 01 to restore the sample. "
                         "No API call was made." % ", ".join(changed))
    return Path(__file__).with_name("example_01.txt").read_text(encoding="utf-8").strip()
