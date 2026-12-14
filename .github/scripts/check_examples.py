"""Checks the example workflows: each one parses, has a template thumbnail next to it, names the pack of every node
that comes from a custom node pack, so ComfyUI's missing-node dialog can offer to install it, and gives a download
link for every model a node loads, so the missing-model dialog can offer to download it."""

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
PACKS = {"MiniMaxH3Pro": "minimax-h3-pro", "FilmComp": "filmcomp", "PhotoFinish": "photo-finish",
         "RTX": "comfyui_nvidia_rtx_nodes", "SetNode": "comfyui-kjnodes", "GetNode": "comfyui-kjnodes"}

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
    nodes = list(wf.get("nodes", []))
    for subgraph in (wf.get("definitions") or {}).get("subgraphs", []):
        nodes.extend(subgraph.get("nodes", []))
    for node in nodes:
        pack = next((v for k, v in PACKS.items() if node["type"].startswith(k)), None)
        got = node.get("properties", {}).get("cnr_id")
        if pack and got != pack:
            problems.append("%s: node %s (%s) has cnr_id %r, expected %r" % (path.name, node["id"], node["type"], got, pack))
        files = [v for v in node.get("widgets_values") or [] if isinstance(v, str) and v.endswith(".safetensors")]
        listed = {m.get("name"): m for m in node.get("properties", {}).get("models") or []}
        for f in files:
            m = listed.get(f)
            if not m or not str(m.get("url", "")).startswith("https://") or not m.get("directory"):
                problems.append("%s: node %s (%s) loads %s without a download link in properties.models"
                                % (path.name, node["id"], node["type"], f))

print("\n".join(problems) or "%d example workflows OK" % len(examples))
sys.exit(1 if problems else 0)
