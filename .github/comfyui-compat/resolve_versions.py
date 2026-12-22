"""Work out which ComfyUI and frontend versions to test, and print them as a GitHub Actions matrix.

  --comfyui latest   the newest ComfyUI release tag (vX.Y.Z)
  --comfyui oldest   the oldest ComfyUI the pack supports (requires-comfyui in pyproject.toml)
  --comfyui master   ComfyUI's master branch
  --comfyui v0.48.0  that tag
  --frontend both    two lanes: the frontend that ComfyUI version pins, and the newest frontend on PyPI
  --frontend pinned  only the pinned one
  --frontend latest  only the newest on PyPI
  --frontend 1.61.17 that version

With both left at their defaults (latest, both), a third lane tests the oldest supported ComfyUI with the frontend it
pins.

Needs no token: tags come from git, the pin from ComfyUI's requirements.txt, the newest frontend from PyPI.
"""
import argparse
import json
import os
import re
import subprocess
import urllib.request
from pathlib import Path

PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"
COMFY = "https://github.com/comfyanonymous/ComfyUI"
SEMVER = re.compile(r"^v(\d+)\.(\d+)\.(\d+)$")


def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "comfyui-compat-check"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode()


def latest_tag():
    out = subprocess.run(["git", "ls-remote", "--tags", "--refs", COMFY], check=True, capture_output=True, text=True).stdout
    tags = [line.split("refs/tags/")[1] for line in out.splitlines() if "refs/tags/" in line]
    tags = [t for t in tags if SEMVER.match(t)]
    return max(tags, key=lambda t: tuple(int(x) for x in SEMVER.match(t).groups()))


def oldest_supported():
    m = re.search(r'^requires-comfyui\s*=\s*">=(\d+\.\d+\.\d+)"', PYPROJECT.read_text("utf8"), re.M)
    if not m:
        raise SystemExit("could not find requires-comfyui = \">=X.Y.Z\" in pyproject.toml")
    return "v" + m.group(1)


def commit_of(ref):
    out = subprocess.run(["git", "ls-remote", COMFY, ref], check=True, capture_output=True, text=True).stdout
    return out.split()[0][:10] if out.strip() else ""


def pinned_frontend(ref):
    reqs = fetch(f"https://raw.githubusercontent.com/comfyanonymous/ComfyUI/{ref}/requirements.txt")
    m = re.search(r"^comfyui-frontend-package==([\w.]+)", reqs, re.M)
    if not m:
        raise SystemExit(f"could not find the frontend pin in ComfyUI {ref}'s requirements.txt")
    return m.group(1)


def newest_frontend():
    return json.loads(fetch("https://pypi.org/pypi/comfyui-frontend-package/json"))["info"]["version"]


def lanes(comfyui, frontend):
    ref = {"latest": latest_tag, "oldest": oldest_supported}.get(comfyui, lambda: comfyui)()
    label = f"master@{commit_of(ref)}" if ref == "master" else ref
    pinned = pinned_frontend(ref)

    def lane(name, version):
        return {"lane": name, "comfyui": ref, "comfyui_label": label, "frontend": version}

    if frontend not in ("both", "pinned", "latest"):
        return [lane("chosen", frontend)]
    found = []
    if frontend != "latest":
        found.append(lane("as-shipped", pinned))
    if frontend != "pinned":
        newest = newest_frontend()
        if frontend == "latest" or newest != pinned:
            found.append(lane("newest-frontend", newest))
    if (comfyui, frontend) == ("latest", "both") and oldest_supported() != ref:
        found += [{**oldest, "lane": "oldest-supported"} for oldest in lanes("oldest", "pinned")]
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfyui", default="latest")
    ap.add_argument("--frontend", default="both")
    a = ap.parse_args()
    found = lanes(a.comfyui or "latest", a.frontend or "both")
    summary = ", ".join(f"{l['lane']}: ComfyUI {l['comfyui_label']} with frontend {l['frontend']}" for l in found)
    print(summary)
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a") as f:
            f.write(f"matrix={json.dumps({'include': found})}\n")
            f.write(f"summary={summary}\n")


if __name__ == "__main__":
    main()
