"""MiniMax's official H3 prompt-writing guides, which the Claude writers send as reference.

The guides belong to MiniMax and are not part of this pack. They are downloaded on first use from MiniMax's repository,
pinned to one commit so the text never changes under a workflow, and cached in the ComfyUI user folder.
"""

import os
import urllib.request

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


def load(name):
    path = os.path.join(_cache_dir(), name + "-en.txt")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return f.read()
    url = "https://raw.githubusercontent.com/%s/%s/%s" % (REPO, COMMIT, FILES[name])
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "comfyui-minimax-h3-pro"})
        with urllib.request.urlopen(req, timeout=30) as r:
            text = r.read().decode("utf-8")
    except OSError as e:
        raise RuntimeError("Couldn't download MiniMax's %s prompt guide (%s). Download it yourself from %s and save it "
                           "as %s" % (name, e, url, path)) from e
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return text
