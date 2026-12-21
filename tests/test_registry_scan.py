"""The Comfy Registry runs a static scan on every release and flags these patterns in shipped Python and JavaScript (see
CONTRIBUTING.md, "Comfy Registry scan and external files"). A flagged version can be blocked by ComfyUI-Manager, so keep
them out. The example workflows' notes link samples on raw.githubusercontent.com, and 0.10.1 passed with them, so JSON
is left out; 0.10.0 was flagged for that URL in web/samples.js."""

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
FLAGGED = {
    "urllib.request.urlopen (network operation)": re.compile(r"\burlopen\b"),
    "raw.githubusercontent.com (blacklisted URL)": re.compile(r"raw\.githubusercontent\.com"),
    "os.environ (credential access)": re.compile(r"\bos\.environ\b"),
    "subprocess": re.compile(r"\bsubprocess\b"),
    "aiohttp sessions": re.compile(r"\baiohttp\b"),
}


def _shipped():
    yield ROOT / "__init__.py"
    yield from (ROOT / "minimax_h3_pro").rglob("*.py")
    yield from (ROOT / "web").rglob("*.js")


def test_shipped_code_avoids_patterns_the_registry_scan_flags():
    found = []
    for path in _shipped():
        if "__pycache__" in path.parts:
            continue
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for name, pattern in FLAGGED.items():
                if pattern.search(line):
                    found.append("%s:%d uses %s" % (path.relative_to(ROOT), n, name))
    assert not found, "\n".join(found)
