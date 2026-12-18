"""web/claude_settings.js shows only the selected provider's settings on the nodes it lists: claude_* when provider is
claude, the inputs in its LOCAL otherwise. Every node with a provider input has to be in that list, every input whose
tooltip says "Local LLM only" in LOCAL, and the value it compares with has to be the pack's Claude provider."""

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
JS = (ROOT / "web" / "claude_settings.js").read_text(encoding="utf-8")


def _provider_nodes():
    """node_id -> the source of its class, for every node with a provider input"""
    found = {}
    for path in (ROOT / "minimax_h3_pro").glob("*.py"):
        for chunk in re.split(r"\nclass ", path.read_text(encoding="utf-8")):
            node_id = re.search(r'node_id="(\w+)"', chunk)
            if node_id and 'Input("provider"' in chunk:
                found[node_id.group(1)] = chunk
    return found


def _js_set(name):
    return set(re.findall(r'"(\w+)"', re.search(r"const %s = new Set\(\[(.*?)\]\)" % name, JS).group(1)))


def test_every_provider_node_is_listed():
    assert _js_set("NODES") == set(_provider_nodes())


def test_local_only_inputs_are_listed():
    local = set()
    for source in _provider_nodes().values():
        local |= set(re.findall(r'Input\("(\w+)",[^()]*?tooltip="Local LLM only', source))
    assert local and _js_set("LOCAL") == local


def test_claude_value_matches_providers():
    from minimax_h3_pro import image_prompt, nodes

    claude = re.search(r'const CLAUDE = "([^"]+)"', JS).group(1)
    assert claude == nodes.PROVIDERS[0] == image_prompt.PROVIDERS[0]
