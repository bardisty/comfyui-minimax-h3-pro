"""Exercise the sync CLI against a temporary FilmComp checkout."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / ".github/scripts/sync_filmcomp_example.py"
SOURCE = "example_workflows/12_santa_swap_and_film_composite"
TARGET = "example_workflows/09_advanced_character_replacement_with_minimax_h3"
SHARED_MEDIA = ("example_workflows/media/dancer_1949.mp4", "docs/images/santa_filmcomp.mp4")


def _sync(checkout, *args):
    return subprocess.run([sys.executable, str(SCRIPT), "--filmcomp", str(checkout), *args],
                          capture_output=True, text=True)


@pytest.fixture
def filmcomp(tmp_path):
    (tmp_path / "filmcomp").mkdir()
    (tmp_path / "filmcomp/__init__.py").touch()
    (tmp_path / "example_workflows").mkdir()
    return tmp_path


def test_check_is_read_only_and_sync_copies_all_three_files(filmcomp):
    workflow = filmcomp / (TARGET + ".json")
    workflow.write_bytes(b'{"local": true}')
    thumbnail = filmcomp / (TARGET + ".jpg")
    thumbnail.write_bytes(b"FilmComp's own")
    check = _sync(filmcomp, "--check")
    assert check.returncode == 1, check.stderr
    assert workflow.read_bytes() == b'{"local": true}'
    assert not (filmcomp / "example_workflows/media").exists()
    assert not (filmcomp / "docs").exists()

    result = _sync(filmcomp)
    assert result.returncode == 0, result.stderr
    assert str(workflow) in check.stdout
    assert workflow.read_bytes() == (ROOT / (SOURCE + ".json")).read_bytes()
    assert str(thumbnail) not in check.stdout + result.stdout
    assert thumbnail.read_bytes() == b"FilmComp's own"
    for path in SHARED_MEDIA:
        assert str(filmcomp / path) in check.stdout
        assert (filmcomp / path).read_bytes() == (ROOT / path).read_bytes()
    assert not (filmcomp / "examples").exists()
    assert _sync(filmcomp, "--check").returncode == 0


@pytest.mark.parametrize("missing", ["filmcomp/__init__.py", "example_workflows"])
def test_rejects_invalid_checkout_even_with_legacy_examples_folder(filmcomp, missing):
    (filmcomp / "examples").mkdir()
    (filmcomp / missing).rename(filmcomp / "missing")
    result = _sync(filmcomp, "--check")
    assert result.returncode == 2
    assert "Could not find a FilmComp checkout" in result.stderr
