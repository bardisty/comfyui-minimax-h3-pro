"""Example 12 hides the links between its groups behind names, in ComfyUI's own format. It needs no KJNodes Set and Get."""

import json
import pathlib

WORKFLOW = pathlib.Path(__file__).resolve().parents[1] / "example_workflows/12_santa_swap_and_film_composite.json"


def group(wf, node):
    x, y = node["pos"][0] + node["size"][0] / 2, node["pos"][1] + node["size"][1] / 2
    return next(i for i, g in enumerate(wf["groups"])
                if 0 <= x - g["bounding"][0] <= g["bounding"][2] and 0 <= y - g["bounding"][1] <= g["bounding"][3])


def test_links_between_groups_have_a_name():
    wf = json.loads(WORKFLOW.read_text(encoding="utf-8"))
    nodes, hidden = {n["id"]: n for n in wf["nodes"]}, wf["extra"]["linkPresentation"]
    assert not {"SetNode", "GetNode"} & {n["type"] for n in wf["nodes"]}
    assert {int(i) for i in hidden} <= {link[0] for link in wf["links"]}
    outputs = {}
    for link, source, slot, target, _, _ in wf["links"]:
        name = hidden.get(str(link))
        if name:
            assert name["hidden"] is True
            outputs.setdefault(name["label"], set()).add((source, slot))
        else:
            assert group(wf, nodes[source]) == group(wf, nodes[target]), (nodes[source]["title"], nodes[target]["title"])
    # ComfyUI (frontend 1.62.3 and later) names the output after the label, and a name can only be used once
    assert all(name and len(places) == 1 for name, places in outputs.items()), outputs
