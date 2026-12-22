"""Tests for .github/comfyui-compat/resolve_versions.py, which picks the ComfyUI and frontend versions the compatibility
job tests. The network lookups are replaced."""

import importlib.util
import pathlib

import pytest

from minimax_h3_pro import nodes

ROOT = pathlib.Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("resolve_versions", ROOT / ".github" / "comfyui-compat" / "resolve_versions.py")
rv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rv)

PINS = {"v0.50.0": "1.70.0", "v0.45.0": "1.58.5", "v0.47.0": "1.59.15", "master": "1.71.0"}


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(rv, "latest_tag", lambda: "v0.50.0")
    monkeypatch.setattr(rv, "oldest_supported", lambda: "v0.45.0")
    monkeypatch.setattr(rv, "newest_frontend", lambda: "1.72.0")
    monkeypatch.setattr(rv, "pinned_frontend", PINS.__getitem__)
    monkeypatch.setattr(rv, "commit_of", lambda ref: "abc123")


def _lanes(comfyui="latest", frontend="both"):
    return [(lane["lane"], lane["comfyui_label"], lane["frontend"]) for lane in rv.lanes(comfyui, frontend)]


def test_by_default_the_newest_and_the_oldest_supported_comfyui_are_tested():
    assert _lanes() == [("as-shipped", "v0.50.0", "1.70.0"), ("newest-frontend", "v0.50.0", "1.72.0"),
                        ("oldest-supported", "v0.45.0", "1.58.5")]


def test_no_lane_runs_twice(monkeypatch):
    monkeypatch.setattr(rv, "newest_frontend", lambda: "1.70.0")  # the newest ComfyUI already pins it
    assert _lanes() == [("as-shipped", "v0.50.0", "1.70.0"), ("oldest-supported", "v0.45.0", "1.58.5")]
    monkeypatch.setattr(rv, "oldest_supported", lambda: "v0.50.0")
    assert _lanes() == [("as-shipped", "v0.50.0", "1.70.0")]


@pytest.mark.parametrize("comfyui, frontend, expected", [
    ("v0.47.0", "both", [("as-shipped", "v0.47.0", "1.59.15"), ("newest-frontend", "v0.47.0", "1.72.0")]),
    ("oldest", "pinned", [("as-shipped", "v0.45.0", "1.58.5")]),
    ("latest", "pinned", [("as-shipped", "v0.50.0", "1.70.0")]),
    ("latest", "latest", [("newest-frontend", "v0.50.0", "1.72.0")]),
    ("latest", "1.61.17", [("chosen", "v0.50.0", "1.61.17")]),
    ("master", "pinned", [("as-shipped", "master@abc123", "1.71.0")]),
])
def test_asking_for_versions_tests_only_those(comfyui, frontend, expected):
    assert _lanes(comfyui, frontend) == expected


def test_the_oldest_supported_comfyui_comes_from_pyproject(monkeypatch, tmp_path):
    monkeypatch.undo()
    assert rv.oldest_supported() == "v%d.%d.%d" % nodes.MIN_COMFYUI
    monkeypatch.setattr(rv, "PYPROJECT", tmp_path / "pyproject.toml")
    rv.PYPROJECT.write_text('[tool.comfy]\nrequires-comfyui = "0.45.0"\n', encoding="utf-8")
    with pytest.raises(SystemExit, match="requires-comfyui"):
        rv.oldest_supported()
