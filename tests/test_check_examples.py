"""Tests for the wiring, sample and media checks in .github/scripts/check_examples.py, which CI runs on every example
workflow."""

import copy
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("check_examples", ROOT / ".github" / "scripts" / "check_examples.py")
ce = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ce)


def test_prompt_weight_belongs_to_kjnodes_despite_the_shared_prefix():
    assert ce.pack_id("MiniMaxH3PromptWeight") == "comfyui-kjnodes"
    assert ce.pack_id("MiniMaxH3ProCanvas") == "minimax-h3-pro"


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


def _sampled(media):
    """a Load Video and a Load Audio whose files are in media/, each with its sample entry"""
    (media / "clip.mp4").write_bytes(b"v")
    (media / "speech.mp3").write_bytes(b"a")
    return {
        "nodes": [{"id": 3, "type": "LoadVideo", "widgets_values_named": {"file": "clip.mp4", "upload": "image"}},
                  {"id": 7, "type": "LoadAudio", "widgets_values_named": {"audio": "speech.mp3", "upload": ""}}],
        "extra": {"minimax_h3_pro_samples": [{"nodeId": 3, "widget": "file", "file": "media/clip.mp4"},
                                             {"nodeId": 7, "widget": "audio", "file": "media/speech.mp3"}]},
    }


def test_samples_that_match_their_loaders_pass(tmp_path):
    wf = _sampled(tmp_path)
    assert ce.check_samples("wf.json", wf, tmp_path) == ([], {"clip.mp4", "speech.mp3"})
    assert ce.check_media(tmp_path, {"clip.mp4", "speech.mp3"}) == []


def test_a_loader_without_a_sample(tmp_path):
    wf = _sampled(tmp_path)
    del wf["extra"]["minimax_h3_pro_samples"][1]
    assert ce.check_samples("wf.json", wf, tmp_path)[0] == [
        "wf.json: node 7 (LoadAudio) has no sample in extra.minimax_h3_pro_samples"]


def test_a_sample_the_loader_no_longer_opens(tmp_path):
    wf = _sampled(tmp_path)
    wf["nodes"][0]["widgets_values_named"]["file"] = "my_clip.mp4"
    assert ce.check_samples("wf.json", wf, tmp_path)[0] == [
        "wf.json: node 3's file is 'my_clip.mp4', but its sample entry expects 'clip.mp4'"]


def test_a_second_entry_for_one_loader(tmp_path):
    wf = _sampled(tmp_path)
    wf["extra"]["minimax_h3_pro_samples"].append({"nodeId": 3, "widget": "file", "file": "media/clip.mp4"})
    assert ce.check_samples("wf.json", wf, tmp_path)[0] == ["wf.json: node 3 has a second sample entry; give each loader one"]


def test_positional_value_that_disagrees_with_the_named_one(tmp_path):
    wf = _sampled(tmp_path)
    wf["nodes"][0]["widgets_values"] = ["clip.mp4", "image"]
    assert ce.check_samples("wf.json", wf, tmp_path)[0] == []
    wf["nodes"][0]["widgets_values"][0] = "other.mp4"
    assert ce.check_samples("wf.json", wf, tmp_path)[0] == [
        "wf.json: node 3's widgets_values[0] is 'other.mp4', but widgets_values_named.file is 'clip.mp4'"]


def test_samples_outside_examples_media(tmp_path):
    wf = _sampled(tmp_path)
    for bad in ("media/missing.mp4", "media/../clip.mp4", "media/sub/clip.mp4", "clip.mp4"):
        wf["extra"]["minimax_h3_pro_samples"][0]["file"] = bad
        assert "wf.json: node 3's sample %r is not a file in example_workflows/media/" % bad in \
            ce.check_samples("wf.json", wf, tmp_path)[0]


def test_a_sample_on_the_wrong_widget_or_node(tmp_path):
    wf = _sampled(tmp_path)
    wf["extra"]["minimax_h3_pro_samples"][0]["widget"] = "image"
    wf["extra"]["minimax_h3_pro_samples"].append({"nodeId": 99, "widget": "file", "file": "media/clip.mp4"})
    found = ce.check_samples("wf.json", wf, tmp_path)[0]
    assert "wf.json: node 3 (LoadVideo) has a sample entry for widget 'image'" in found
    assert "wf.json: node 3 (LoadVideo) has no sample in extra.minimax_h3_pro_samples" in found
    assert any(p.startswith("wf.json: sample entry {'nodeId': 99") for p in found)


def test_a_loader_inside_a_subgraph(tmp_path):
    wf = _sampled(tmp_path)
    wf["definitions"] = {"subgraphs": [{"name": "Inputs", "nodes": [{"id": 1, "type": "LoadImage"}]}]}
    assert ce.check_samples("wf.json", wf, tmp_path)[0] == [
        "wf.json: node 1 (LoadImage) is inside subgraph 'Inputs', where web/samples.js can't give it a sample"]


def test_unused_nested_and_oversized_media(tmp_path, monkeypatch):
    _sampled(tmp_path)
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "extra.jpg").write_bytes(b"x")
    (tmp_path / "big.mp4").write_bytes(b"x" * 11)
    monkeypatch.setattr(ce, "MAX_SAMPLE_BYTES", 10)
    monkeypatch.setattr(ce, "MAX_MEDIA_BYTES", 12)
    found = ce.check_media(tmp_path, {"clip.mp4", "speech.mp3", "big.mp4"})
    name = tmp_path.name
    assert found == [
        "example_workflows/%s/big.mp4 is 0.0 MB; keep each sample under 0 MB, since every install downloads it" % name,
        "example_workflows/%s/sub/extra.jpg is in a subfolder; samples go directly in example_workflows/media/" % name,
        "example_workflows/media/ holds 0.0 MB; keep it under 0 MB, since every install downloads it",
    ]
    assert "example_workflows/%s/speech.mp3 ships with the pack, but no example lists it in extra.minimax_h3_pro_samples" \
        % name in ce.check_media(tmp_path, {"clip.mp4", "big.mp4"})


def test_note_links_must_point_at_a_commit():
    note = {"id": 1, "type": "MarkdownNote",
            "widgets_values": ["[clip](https://github.com/a/b/blob/main/media/x.mp4) and "
                               "[raw](https://raw.githubusercontent.com/a/b/refs/heads/main/x.png)"],
            "widgets_values_named": {"text": "https://github.com/a/b/blob/0123abc/media/x.mp4"}}
    assert len(ce.check_note_links("wf.json", note)) == 2
    for link in ("https://github.com/o/r/tree/main", "https://github.com/o/r/raw/refs/heads/main/a.mp4",
                 "https://raw.githubusercontent.com/o/r/master/a.png"):
        assert ce.check_note_links("wf.json", {"id": 3, "widgets_values": ["see %s." % link]}), link
    assert ce.check_note_links("wf.json", {"id": 4, "widgets_values": ["https://github.com/o/mainline/blob/abc/x"]}) == []
    pinned = {"id": 2, "type": "MarkdownNote", "widgets_values": ["https://github.com/a/b/blob/0123abc/media/x.mp4 "
                                                                 "https://huggingface.co/a/b/resolve/main/m.safetensors"]}
    assert ce.check_note_links("wf.json", pinned) == []
