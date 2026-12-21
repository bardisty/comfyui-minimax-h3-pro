"""Checks the example workflows: each one parses, has a template thumbnail next to it, names the pack of every node
that comes from a custom node pack, so ComfyUI's missing-node dialog can offer to install it, gives a download
link for every model a node loads, so the missing-model dialog can offer to download it, and has consistent wiring:
every link joins slots that exist, both slots name the link, and the types fit. Checking the slots against the nodes'
real schemas needs a ComfyUI, so the ComfyUI compatibility job does that part.
Every file a Load Image, Load Video or Load Audio node opens with ships in example_workflows/media/ and is listed in
extra.minimax_h3_pro_samples, which web/samples.js copies into ComfyUI/input/ when the example opens. Every file in
example_workflows/media/ is listed somewhere, and the folder stays small, since every install downloads it."""

import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
PACKS = {"MiniMaxH3Pro": "minimax-h3-pro", "FilmComp": "filmcomp", "PhotoFinish": "photo-finish",
         "RTX": "comfyui_nvidia_rtx_nodes"}
LINK_FIELDS = ("id", "origin_id", "origin_slot", "target_id", "target_slot", "type")
SUBGRAPH_INPUT, SUBGRAPH_OUTPUT = -10, -20  # a subgraph's own input and output nodes, which its node list leaves out
SAMPLES = "minimax_h3_pro_samples"
SAMPLE_WIDGET = {"LoadImage": "image", "LoadVideo": "file", "LoadAudio": "audio"}
# every Manager install and update downloads example_workflows/media/
MAX_SAMPLE_BYTES, MAX_MEDIA_BYTES = 5_000_000, 20_000_000


def pack_id(node_type):
    # PromptWeight also starts with MiniMaxH3Pro. Resolve KJNodes' exact IDs first.
    if node_type in ("SetNode", "GetNode", "MiniMaxH3PromptWeight"):
        return "comfyui-kjnodes"
    return next((pack for prefix, pack in PACKS.items() if node_type.startswith(prefix)), None)


def types_fit(a, b):
    """litegraph's rule: "*" or no type fits anything, and "A,B" fits either part"""
    a, b = (str(t or "*").upper() for t in (a, b))
    return "*" in (a, b) or bool(set(a.split(",")) & set(b.split(",")))


def check_wiring(where, graph):
    """every link joins an output and an input that exist and name it, and every slot that names a link is its end;
    the top-level graph stores links as lists, a subgraph as objects"""
    found = []
    nodes = {n["id"]: n for n in graph.get("nodes", [])}

    def describe(node_id):
        return "node %s (%s)" % (node_id, nodes[node_id]["type"])

    def slot(node_id, kind, index):
        """the node's slot, or None after reporting why there is none"""
        slots = nodes[node_id].get(kind) or []
        if isinstance(index, int) and 0 <= index < len(slots):
            return slots[index]
        found.append("%s: %s has no %s %r" % (where, describe(node_id), kind[:-1], index))

    links = {}
    for link in graph.get("links") or []:
        if isinstance(link, dict):
            link = [link.get(k) for k in LINK_FIELDS]
        if not isinstance(link, list) or len(link) != len(LINK_FIELDS):
            found.append("%s: malformed link %r" % (where, link))
            continue
        lid, origin, origin_slot, target, target_slot, kind = link
        if lid in links:
            found.append("%s: two links have id %s" % (where, lid))
        links[lid] = link
        for end, node_id in (("starts", origin), ("ends", target)):
            if node_id not in nodes and node_id not in (SUBGRAPH_INPUT, SUBGRAPH_OUTPUT):
                found.append("%s: link %s %s at node %s, which doesn't exist" % (where, lid, end, node_id))
        if origin in nodes:
            out = slot(origin, "outputs", origin_slot)
            if out is not None:
                if lid not in (out.get("links") or []):
                    found.append("%s: link %s starts at %s output %r, which doesn't list it"
                                 % (where, lid, describe(origin), out.get("name")))
                if not types_fit(kind, out.get("type")):
                    found.append("%s: link %s is %s but %s output %r is %s"
                                 % (where, lid, kind, describe(origin), out.get("name"), out.get("type")))
        if target in nodes:
            inp = slot(target, "inputs", target_slot)
            if inp is not None:
                if inp.get("link") != lid:
                    held = "no link" if inp.get("link") is None else "link %s" % inp["link"]
                    found.append("%s: link %s ends at %s input %r, which holds %s"
                                 % (where, lid, describe(target), inp.get("name"), held))
                if not types_fit(kind, inp.get("type")):
                    found.append("%s: link %s is %s but %s input %r takes %s"
                                 % (where, lid, kind, describe(target), inp.get("name"), inp.get("type")))
    for node_id, node in nodes.items():
        for index, inp in enumerate(node.get("inputs") or []):
            lid = inp.get("link")
            if lid is not None and (lid not in links or links[lid][3:5] != [node_id, index]):
                found.append("%s: %s input %r holds link %s, which doesn't end there"
                             % (where, describe(node_id), inp.get("name"), lid))
        for index, out in enumerate(node.get("outputs") or []):
            for lid in out.get("links") or []:
                if lid not in links or links[lid][1:3] != [node_id, index]:
                    found.append("%s: %s output %r lists link %s, which doesn't start there"
                                 % (where, describe(node_id), out.get("name"), lid))
    return found


def check_counters(where, wf):
    """the editor numbers the next node or link from last_node_id and last_link_id, so neither may be lower than an
    id already in use"""
    found = []
    links = [link if isinstance(link, dict) else dict(zip(LINK_FIELDS, link)) for link in wf.get("links") or []
             if isinstance(link, (dict, list))]
    nodes = [n.get("id") for n in wf.get("nodes", [])]
    for kind, used in (("node", nodes), ("link", [link.get("id") for link in links])):
        used = [i for i in used if isinstance(i, int)]
        last = wf.get("last_%s_id" % kind)
        if used and isinstance(last, int) and last < max(used):
            found.append("%s: last_%s_id is %s but %s %s exists" % (where, kind, last, kind, max(used)))
    return found


def check_samples(where, wf, media):
    """extra.minimax_h3_pro_samples: one entry per top-level loader node, naming the widget that holds the file and a
    file directly in example_workflows/media/ (web/samples.js copies it into input/ under the same name); returns the problems
    and the files listed"""
    found, listed, covered = [], set(), set()
    nodes = {str(n["id"]): n for n in wf.get("nodes", [])}
    for s in (wf.get("extra") or {}).get(SAMPLES) or []:
        node = nodes.get(str(s.get("nodeId")))
        if node is None:
            found.append("%s: sample entry %r names no node" % (where, s))
            continue
        widget, f = s.get("widget"), s.get("file")
        if SAMPLE_WIDGET.get(node["type"]) != widget:
            found.append("%s: node %s (%s) has a sample entry for widget %r" % (where, node["id"], node["type"], widget))
            continue
        if str(node["id"]) in covered:
            found.append("%s: node %s has a second sample entry; give each loader one" % (where, node["id"]))
            continue
        covered.add(str(node["id"]))
        name = f.rpartition("/")[2] if isinstance(f, str) else None
        if isinstance(f, str) and f == "media/" + name and name not in ("", ".", "..") and (media / name).is_file():
            listed.add(name)
        else:
            found.append("%s: node %s's sample %r is not a file in example_workflows/media/" % (where, node["id"], f))
        value = (node.get("widgets_values_named") or {}).get(widget)
        if value != name:
            found.append("%s: node %s's %s is %r, but its sample entry expects %r" % (where, node["id"], widget, value, name))
        # the frontend loads the positional values; the file is the first value on all three loaders
        values = node.get("widgets_values")
        if isinstance(values, list) and values and values[0] != value:
            found.append("%s: node %s's widgets_values[0] is %r, but widgets_values_named.%s is %r"
                         % (where, node["id"], values[0], widget, value))
    for node in wf.get("nodes", []):
        if node["type"] in SAMPLE_WIDGET and str(node["id"]) not in covered:
            found.append("%s: node %s (%s) has no sample in extra.%s" % (where, node["id"], node["type"], SAMPLES))
    for sub in (wf.get("definitions") or {}).get("subgraphs", []):
        for node in sub.get("nodes", []):
            if node["type"] in SAMPLE_WIDGET:
                found.append("%s: node %s (%s) is inside subgraph %r, where web/samples.js can't give it a sample"
                             % (where, node["id"], node["type"], sub.get("name")))
    return found, listed


def check_media(media, used):
    """every file in example_workflows/media/ is some example's sample, and the folder stays small"""
    found, total = [], 0
    for f in sorted(media.rglob("*")) if media.is_dir() else []:
        if not f.is_file():
            continue
        rel, size = f.relative_to(media.parent).as_posix(), f.stat().st_size
        total += size
        if f.parent != media:
            found.append("example_workflows/%s is in a subfolder; samples go directly in example_workflows/media/" % rel)
        elif f.name not in used:
            found.append("example_workflows/%s ships with the pack, but no example lists it in extra.%s" % (rel, SAMPLES))
        if size > MAX_SAMPLE_BYTES:
            found.append("example_workflows/%s is %.1f MB; keep each sample under %.0f MB, since every install downloads it"
                         % (rel, size / 1e6, MAX_SAMPLE_BYTES / 1e6))
    if total > MAX_MEDIA_BYTES:
        found.append("example_workflows/media/ holds %.1f MB; keep it under %.0f MB, since every install downloads it"
                     % (total / 1e6, MAX_MEDIA_BYTES / 1e6))
    return found


# a GitHub link to a branch, which can break when a folder moves; notes link samples at a commit
BRANCH_LINK = re.compile(r"https://(?:github\.com/[^/\s]+/[^/\s]+/(?:blob|raw|tree)"
                         r"|raw\.githubusercontent\.com/[^/\s]+/[^/\s]+)/(?:refs/heads/)?(?:main|master)\b[^\s)\]]*")


def check_note_links(where, node):
    texts = [v for v in node.get("widgets_values") or [] if isinstance(v, str)]
    texts += [v for v in (node.get("widgets_values_named") or {}).values() if isinstance(v, str)]
    return ["%s: node %s links to a branch, not a commit: %s" % (where, node["id"], m.group(0))
            for t in texts for m in BRANCH_LINK.finditer(t)]


def main():
    problems, used = [], set()
    media = ROOT / "example_workflows" / "media"
    examples = sorted((ROOT / "example_workflows").glob("*.json"))
    if not examples:
        problems.append("no example workflows in example_workflows/")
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
        problems.extend(check_wiring(path.name, wf))
        problems.extend(check_counters(path.name, wf))
        found, listed = check_samples(path.name, wf, media)
        problems.extend(found)
        used |= listed
        nodes = list(wf.get("nodes", []))
        for subgraph in (wf.get("definitions") or {}).get("subgraphs", []):
            problems.extend(check_wiring("%s subgraph %r" % (path.name, subgraph.get("name")), subgraph))
            nodes.extend(subgraph.get("nodes", []))
        for node in nodes:
            if node.get("type") in ("Note", "MarkdownNote"):
                problems.extend(check_note_links(path.name, node))
            pack = pack_id(node["type"])
            got = node.get("properties", {}).get("cnr_id")
            if pack and got != pack:
                problems.append("%s: node %s (%s) has cnr_id %r, expected %r"
                                % (path.name, node["id"], node["type"], got, pack))
            files = [v for v in node.get("widgets_values") or [] if isinstance(v, str) and v.endswith(".safetensors")]
            listed = {m.get("name"): m for m in node.get("properties", {}).get("models") or []}
            for f in files:
                m = listed.get(f)
                if not m or not str(m.get("url", "")).startswith("https://") or not m.get("directory"):
                    problems.append("%s: node %s (%s) loads %s without a download link in properties.models"
                                    % (path.name, node["id"], node["type"], f))
    problems.extend(check_media(media, used))
    return problems, len(examples)


if __name__ == "__main__":
    problems, count = main()
    print("\n".join(problems) or "%d example workflows OK" % count)
    sys.exit(1 if problems else 0)
