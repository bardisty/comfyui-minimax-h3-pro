"""web/claude_settings.js hides the claude_* widgets on the nodes it lists unless provider is claude, so every node with
a provider input has to be in that list, and the value it compares with has to be the pack's Claude provider."""

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
JS = (ROOT / "web" / "claude_settings.js").read_text(encoding="utf-8")


def _provider_nodes():
    found = set()
    for path in (ROOT / "minimax_h3_pro").glob("*.py"):
        for chunk in re.split(r"\nclass ", path.read_text(encoding="utf-8")):
            node_id = re.search(r'node_id="(\w+)"', chunk)
            if node_id and 'Input("provider"' in chunk:
                found.add(node_id.group(1))
    return found


def test_every_provider_node_is_listed():
    listed = set(re.findall(r'"(MiniMaxH3Pro\w+)"', re.search(r"const NODES = new Set\(\[(.*?)\]\)", JS).group(1)))
    assert listed == _provider_nodes()


def test_claude_value_matches_providers():
    from minimax_h3_pro import image_prompt, nodes

    claude = re.search(r'const CLAUDE = "([^"]+)"', JS).group(1)
    assert claude == nodes.PROVIDERS[0] == image_prompt.PROVIDERS[0]
