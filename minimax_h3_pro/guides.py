"""MiniMax's official H3 prompt-writing guides, which the Claude writers send as reference, and the H3-Image prompt
expander's task prompt.

The guides and prompts belong to MiniMax and are not part of this pack. They are downloaded on first use from MiniMax's
repositories, pinned to one commit so the text never changes under a workflow, and cached in the ComfyUI user folder.
"""

import hashlib
import http.client
import os

import torch

REPO = "MiniMax-AI/MiniMax-H3"
COMMIT = "1ce88e916de7c15b63cbaf347642503f9bc21d3d"
FILES = {"base": ".claude/skills/h3-prompt-writing/references/base-en.txt",   # T2VA / I2VA / FL2VA / L2VA
         "ref": ".claude/skills/h3-prompt-writing/references/ref-en.txt"}     # full reference (Ref2VA)


def _cache_dir():
    try:
        import folder_paths
        root = folder_paths.get_user_directory()
    except Exception:
        root = os.path.expanduser("~")
    return os.path.join(root, "minimax_h3_pro", "guides", COMMIT[:12])


_CACHE = {}


def load(name):
    path = os.path.join(_cache_dir(), name + "-en.txt")
    hit = _CACHE.get(path)
    if hit is not None:
        return hit
    if not os.path.exists(path):
        url = "https://github.com/%s/raw/%s/%s" % (REPO, COMMIT, FILES[name])
        os.makedirs(os.path.dirname(path), exist_ok=True)
        try:
            # writes to a temporary file and moves it into place, so a failed download leaves no partial guide
            torch.hub.download_url_to_file(url, path, progress=False)
        except (OSError, http.client.HTTPException) as e:
            raise RuntimeError("Couldn't download MiniMax's %s prompt guide (%s). Download it yourself from %s and save it "
                               "as %s" % (name, e, url, path)) from e
    with open(path, encoding="utf-8") as f:
        text = f.read()
    _CACHE[path] = text
    return text


# MiniMax-H3-Image-PE, the fine-tuned Qwen that expands a short idea into the caption H3-Image was trained on. Its
# system and task prompts drive the same expansion on Claude or a local LLM. The hashes are the ones in the repo's
# prompt/manifest.json at this commit.
IMAGE_PE_REPO = "MiniMaxAI/MiniMax-H3-Image-PE"
IMAGE_PE_COMMIT = "35603d4b63949afa12cb098227fffefedf081afa"
IMAGE_PE_FILES = {
    "system": ("prompt/t2i/system_prompt.txt", "818ab3f652ec36b3b489b55c29f072f87e14af703cd11a4f3bff75f423d0beac"),
    "task": ("prompt/t2i/task_prompt.txt", "890213ad61e143bbd5b7906a802430296e82ca5c61ba16df717dcef5477bbcf4"),
}


def _read_verified(path, digest):
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        raw = f.read()
    return raw.decode("utf-8") if hashlib.sha256(raw).hexdigest() == digest else None


def load_image_pe(name):
    """The H3-Image prompt expander's t2i system ("system") or task ("task") prompt, exactly as MiniMax wrote it."""
    rel, digest = IMAGE_PE_FILES[name]
    path = os.path.join(os.path.dirname(_cache_dir()), "h3_image_pe", IMAGE_PE_COMMIT[:12], os.path.basename(rel))
    hit = _CACHE.get(path)
    if hit is not None:
        return hit
    text = _read_verified(path, digest)
    if text is None:
        url = "https://huggingface.co/%s/resolve/%s/%s" % (IMAGE_PE_REPO, IMAGE_PE_COMMIT, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        try:
            torch.hub.download_url_to_file(url, path, progress=False)
        except (OSError, http.client.HTTPException) as e:
            raise RuntimeError("Couldn't download the H3-Image prompt expander's %s prompt (%s). Download it yourself "
                               "from %s and save it as %s" % (name, e, url, path)) from e
        text = _read_verified(path, digest)
        if text is None:
            os.remove(path)
            raise RuntimeError("The H3-Image prompt expander's %s prompt from %s isn't the pinned version; download "
                               "it again" % (name, url))
    _CACHE[path] = text
    return text
