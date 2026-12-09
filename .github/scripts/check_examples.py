"""Checks the example workflows: each one parses, has a template thumbnail next to it, and names the pack of every
node that comes from a custom node pack, so ComfyUI's missing-node dialog can offer to install it."""

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
PACKS = {"MiniMaxH3Pro": "minimax-h3-pro", "FilmComp": "filmcomp", "PhotoFinish": "photo-finish",
         "RTX": "comfyui_nvidia_rtx_nodes", "ViggleTextCondLoader": "comfyui-viggle-animate-h3",
         "ViggleAnimateConditioningWindowed": "comfyui-viggle-animate-h3"}

problems = []
examples = sorted((ROOT / "examples").glob("*.json"))
if not examples:
    problems.append("no example workflows in examples/")
for path in examples:
    try:
        wf = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        problems.append("%s: not valid JSON (%s)" % (path.name, e))
        continue
    if not wf.get("nodes"):
        problems.append("%s: no nodes" % path.name)
    if not path.with_suffix(".jpg").exists():
        problems.append("%s: no template thumbnail %s" % (path.name, path.with_suffix(".jpg").name))
    for node in wf.get("nodes", []):
        pack = next((v for k, v in PACKS.items() if node["type"].startswith(k)), None)
        got = node.get("properties", {}).get("cnr_id")
        if pack and got != pack:
            problems.append("%s: node %s (%s) has cnr_id %r, expected %r" % (path.name, node["id"], node["type"], got, pack))

print("\n".join(problems) or "%d example workflows OK" % len(examples))
sys.exit(1 if problems else 0)
