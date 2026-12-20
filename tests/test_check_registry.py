"""Publishing is safe to retry even while the Registry reviews a version."""

import importlib.util
from pathlib import Path
from unittest.mock import MagicMock, Mock
from urllib.error import HTTPError, URLError

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("check_registry", ROOT / ".github" / "scripts" / "check_registry.py")
registry = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(registry)


def test_metadata_only_push_skips_registry(monkeypatch):
    previous = Mock(return_value=b'[project]\nversion = "1.0.0"')
    lookup = Mock()
    monkeypatch.setattr(registry.subprocess, "check_output", previous)
    monkeypatch.setattr(registry, "urlopen", lookup)
    assert not registry.should_publish("pack", "1.0.0", "abc123")
    previous.assert_called_once_with(["git", "show", "abc123:pyproject.toml"])
    lookup.assert_not_called()


def test_manual_retry_skips_an_existing_version_even_if_pending(monkeypatch):
    lookup = MagicMock()
    lookup.return_value.__enter__.return_value.read.return_value = b'{"status":"Pending"}'
    monkeypatch.setattr(registry, "urlopen", lookup)
    assert not registry.should_publish("pack", "1.0.0", "")
    request = lookup.call_args.args[0]
    assert request.full_url == "https://api.comfy.org/nodes/pack/versions/1.0.0"
    assert request.get_method() == "GET"


@pytest.mark.parametrize("before", ["abc123", "", "0" * 40])
def test_missing_version_can_proceed_to_tests(monkeypatch, before):
    monkeypatch.setattr(registry.subprocess, "check_output", Mock(return_value=b'[project]\nversion = "0.9.0"'))
    monkeypatch.setattr(registry, "urlopen", Mock(side_effect=HTTPError("", 404, "Missing", {}, None)))
    assert registry.should_publish("pack", "1.0.0", before)


@pytest.mark.parametrize("error", [HTTPError("", 503, "Unavailable", {}, None), URLError("offline")])
def test_lookup_errors_stop_publication(monkeypatch, error):
    monkeypatch.setattr(registry, "urlopen", Mock(side_effect=error))
    with pytest.raises(type(error)):
        registry.should_publish("pack", "1.0.0", "")
