"""Tests for schema_problems in .github/comfyui-compat/check_backend.py, which the ComfyUI compatibility job uses to
compare each example node with the node's schema from /object_info."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("check_backend", ROOT / ".github" / "comfyui-compat" / "check_backend.py")
cb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cb)

# a cut-down KSampler as /object_info describes it
KSAMPLER = {
    "input": {
        "required": {
            "model": ["MODEL", {}],
            "seed": ["INT", {"default": 0, "control_after_generate": True}],
            "steps": ["INT", {"default": 20}],
            "sampler_name": [["euler", "dpmpp_2m"], {}],
            "positive": ["CONDITIONING", {}],
        },
        "optional": {"denoise": ["FLOAT", {"default": 1.0}]},
    },
    "input_order": {"required": ["model", "seed", "steps", "sampler_name", "positive"], "optional": ["denoise"]},
}


def _slot(name, kind, widget=False):
    slot = {"name": name, "type": kind, "link": None}
    if widget:
        slot["widget"] = {"name": name}
    return slot


def _ksampler():
    return {
        "id": 12,
        "type": "KSampler",
        "inputs": [_slot("model", "MODEL"), _slot("seed", "INT", True), _slot("steps", "INT", True),
                   _slot("sampler_name", "COMBO", True), _slot("positive", "CONDITIONING"),
                   _slot("denoise", "FLOAT", True)],
        "widgets_values": [1949, "fixed", 6, "euler", 1.0],
    }


def test_a_node_that_matches_its_schema():
    assert cb.schema_problems(_ksampler(), KSAMPLER) == []


def test_a_node_saved_before_the_schema_gained_an_input_at_the_end():
    node = _ksampler()
    del node["inputs"][-1]
    del node["widgets_values"][-1]
    assert cb.schema_problems(node, KSAMPLER) == []


def test_an_input_the_schema_does_not_have():
    node = _ksampler()
    node["inputs"].append(_slot("eta", "FLOAT"))
    assert cb.schema_problems(node, KSAMPLER) == ["input 'eta' is not in the schema"]


def test_inputs_out_of_order():
    node = _ksampler()
    node["inputs"][2], node["inputs"][3] = node["inputs"][3], node["inputs"][2]
    assert cb.schema_problems(node, KSAMPLER) == [
        "input 'steps' comes after 'sampler_name', but the schema has it first",
        "widgets ['seed', 'sampler_name', 'steps', 'denoise'] are not the schema's first widgets "
        "['seed', 'steps', 'sampler_name', 'denoise'], so the saved values would land on the wrong widgets",
    ]


def test_a_widget_the_schema_gained_in_the_middle_shifts_the_saved_values():
    schema = {"input": {**KSAMPLER["input"], "required": {**KSAMPLER["input"]["required"], "cfg": ["FLOAT", {}]}},
              "input_order": {"required": ["model", "seed", "cfg", "steps", "sampler_name", "positive"],
                              "optional": ["denoise"]}}
    assert cb.schema_problems(_ksampler(), schema) == [
        "widgets ['seed', 'steps', 'sampler_name', 'denoise'] are not the schema's first widgets "
        "['seed', 'cfg', 'steps', 'sampler_name'], so the saved values would land on the wrong widgets",
    ]


def test_widget_values_count_the_seed_menu():
    node = _ksampler()
    node["widgets_values"].remove("fixed")
    assert cb.schema_problems(node, KSAMPLER) == ["has 4 widget values, but its widgets take 5"]
    node["widgets_values"] = None
    assert cb.schema_problems(node, KSAMPLER) == ["has 0 widget values, but its widgets take 5"]


def test_socket_only_inputs_and_frontend_widgets_save_no_values():
    schema = {"input": {"required": {"audio": [["a.mp3"], {"audio_upload": True}]},
                        "optional": {"fps": ["FLOAT", {"forceInput": True}], "view": ["IMAGECOMPARE", {}]}},
              "input_order": {"required": ["audio"], "optional": ["fps", "view"]}}
    node = {"inputs": [_slot("audio", "COMBO", True), _slot("audioUI", "AUDIO_UI", True), _slot("fps", "FLOAT"),
                       _slot("view", "IMAGECOMPARE", True)],
            "widgets_values": ["a.mp3", ""]}
    assert cb.schema_problems(node, schema) == []


def test_slots_from_dynamic_inputs():
    schema = {"input": {"required": {"refs": ["COMFY_AUTOGROW_V3", {}],
                                     "format": ["COMFY_DYNAMICCOMBO_V3", {"options": []}]}},
              "input_order": {"required": ["refs", "format"]}}
    node = {"inputs": [_slot("refs", "IMAGE"), _slot("refs.picture_2", "IMAGE"), _slot("format", "COMBO", True),
                       _slot("format.codec", "COMBO", True)],
            "widgets_values": ["auto", "auto"]}
    assert cb.schema_problems(node, schema) == []
    node["inputs"].insert(0, node["inputs"].pop())
    assert cb.schema_problems(node, schema) == ["input 'refs' comes after 'format.codec', but the schema has it first"]
