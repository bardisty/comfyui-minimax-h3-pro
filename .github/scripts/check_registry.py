"""Decide whether a push or manual run has a new version to publish."""

import os
import subprocess
import sys
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib


def should_publish(name: str, version: str, before: str) -> bool:
    # Manual runs have no previous commit and can retry an unpublished version.
    if before and set(before) != {"0"}:
        previous = subprocess.check_output(["git", "show", f"{before}:pyproject.toml"])
        if tomllib.loads(previous.decode("utf-8"))["project"]["version"] == version:
            print(f"Version {version} is unchanged. Skipping publish.")
            return False

    # A version awaiting review can exist before it appears as the latest release.
    url = f"https://api.comfy.org/nodes/{quote(name, safe='')}/versions/{quote(version, safe='')}"
    request = Request(url, headers={"User-Agent": "minimax-h3-pro-release"})
    try:
        with urlopen(request, timeout=30):
            print(f"{name} {version} already exists on the Comfy Registry. Skipping publish.")
            return False
    except HTTPError as error:
        if error.code != 404:
            raise
        print(f"{name} {version} is missing from the Comfy Registry. Proceeding to tests.")
        return True


if __name__ == "__main__":
    project = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))["project"]
    publish = should_publish(project["name"], project["version"], os.environ.get("BEFORE", ""))
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
        print(f"publish={str(publish).lower()}", file=output)
