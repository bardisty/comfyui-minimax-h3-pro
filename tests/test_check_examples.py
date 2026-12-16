"""Tests for the wiring checks in .github/scripts/check_examples.py, which CI runs on every example workflow."""

import copy
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("check_examples", ROOT / ".github" / "scripts" / "check_examples.py")
ce = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ce)


def _graph():
    """LoadVideo -> GetVideoComponents -> ImageFromBatch, plus the frame rate into a node that takes any type"""
    return {
        "last_node_id": 4,
        "last_link_id": 3,
        "nodes": [
            {"id": 1, "type": "LoadVideo", "inputs": [],
             "outputs": [{"name": "VIDEO", "type": "VIDEO", "links": [1]}]},
            {"id": 2, "type": "GetVideoComponents", "inputs": [{"name": "video", "type": "VIDEO", "link": 1}],
             "outputs": [{"name": "images", "type": "IMAGE", "links": [2]},
                         {"name": "fps", "type": "FLOAT", "links": [3]}]},
            {"id": 3, "type": "ImageFromBatch",
             "inputs": [{"name": "image", "type": "IMAGE", "link": 2},
                        {"name": "batch_index", "type": "INT", "widget": {"name": "batch_index"}, "link": None}],
             "outputs": [{"name": "IMAGE", "type": "IMAGE", "links": []}]},
            {"id": 4, "type": "PreviewAny", "inputs": [{"name": "source", "type": "*", "link": 3}], "outputs": []},
        ],
        "links": [[1, 1, 0, 2, 0, "VIDEO"], [2, 2, 0, 3, 0, "IMAGE"], [3, 2, 1, 4, 0, "FLOAT"]],
    }


def _node(graph, node_id):
    return next(n for n in graph["nodes"] if n["id"] == node_id)


def _problems(graph):
    return ce.check_wiring("wf.json", graph) + ce.check_counters("wf.json", graph)


def test_a_consistent_graph_passes():
    assert _problems(_graph()) == []


def test_types_fit_like_litegraph():
    assert ce.types_fit("IMAGE", "IMAGE")
    assert ce.types_fit("image", "IMAGE")
    assert ce.types_fit("FLOAT", "*")
    assert ce.types_fit("", "MASK")
    assert ce.types_fit("INT,FLOAT", "FLOAT")
    assert not ce.types_fit("IMAGE", "MASK")


def test_a_link_to_the_wrong_slot():
    graph = _graph()
    graph["links"][1][4] = 1  # the frames now land on batch_index
    found = _problems(graph)
    assert "wf.json: link 2 ends at node 3 (ImageFromBatch) input 'batch_index', which holds no link" in found
    assert "wf.json: link 2 is IMAGE but node 3 (ImageFromBatch) input 'batch_index' takes INT" in found
    assert "wf.json: node 3 (ImageFromBatch) input 'image' holds link 2, which doesn't end there" in found


def test_a_slot_that_forgot_its_link():
    graph = _graph()
    _node(graph, 1)["outputs"][0]["links"] = []
    _node(graph, 2)["inputs"][0]["link"] = None
    assert _problems(graph) == [
        "wf.json: link 1 starts at node 1 (LoadVideo) output 'VIDEO', which doesn't list it",
        "wf.json: link 1 ends at node 2 (GetVideoComponents) input 'video', which holds no link",
    ]


def test_a_link_removed_from_the_list_but_not_from_its_slots():
    graph = _graph()
    del graph["links"][0]
    assert _problems(graph) == [
        "wf.json: node 1 (LoadVideo) output 'VIDEO' lists link 1, which doesn't start there",
        "wf.json: node 2 (GetVideoComponents) input 'video' holds link 1, which doesn't end there",
    ]


def test_a_type_that_does_not_fit():
    graph = _graph()
    graph["links"][0][5] = "IMAGE"
    assert _problems(graph) == [
        "wf.json: link 1 is IMAGE but node 1 (LoadVideo) output 'VIDEO' is VIDEO",
        "wf.json: link 1 is IMAGE but node 2 (GetVideoComponents) input 'video' takes VIDEO",
    ]


def test_missing_nodes_and_slots():
    graph = _graph()
    graph["links"][0][3] = 99
    graph["links"][1][2] = 5
    found = _problems(graph)
    assert "wf.json: link 1 ends at node 99, which doesn't exist" in found
    assert "wf.json: node 2 (GetVideoComponents) has no output 5" in found


def test_duplicate_ids_and_stale_counters():
    graph = _graph()
    graph["links"].append(copy.deepcopy(graph["links"][0]))
    graph["last_link_id"] = 2
    graph["last_node_id"] = 3
    found = _problems(graph)
    assert "wf.json: two links have id 1" in found
    assert "wf.json: last_link_id is 2 but link 3 exists" in found
    assert "wf.json: last_node_id is 3 but node 4 exists" in found


def test_a_subgraph_stores_links_as_objects_and_its_own_inputs_and_outputs_are_not_nodes():
    subgraph = {
        "nodes": [{"id": 1, "type": "ImageInvert", "inputs": [{"name": "image", "type": "IMAGE", "link": 1}],
                   "outputs": [{"name": "IMAGE", "type": "IMAGE", "links": [2]}]}],
        "links": [{"id": 1, "origin_id": -10, "origin_slot": 0, "target_id": 1, "target_slot": 0, "type": "IMAGE"},
                  {"id": 2, "origin_id": 1, "origin_slot": 0, "target_id": -20, "target_slot": 0, "type": "IMAGE"}],
    }
    assert ce.check_wiring("sub", subgraph) == []
    subgraph["links"][1]["type"] = "MASK"
    assert ce.check_wiring("sub", subgraph) == ["sub: link 2 is MASK but node 1 (ImageInvert) output 'IMAGE' is IMAGE"]
