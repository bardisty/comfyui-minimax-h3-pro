"""Publish the shared Santa example from MiniMax H3 Pro to a local FilmComp checkout.

The thumbnail stays out: FilmComp has its own, in its own style and with its own example number.
"""

import argparse
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
SOURCE = "example_workflows/12_santa_swap_and_film_composite"
TARGET = "example_workflows/09_advanced_character_replacement_with_minimax_h3"
FILES = {
    SOURCE + ".json": TARGET + ".json",
    "example_workflows/media/dancer_1949.mp4": "example_workflows/media/dancer_1949.mp4",
    "docs/images/santa_filmcomp.mp4": "docs/images/santa_filmcomp.mp4",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--filmcomp", type=Path, default=ROOT.parent / "comfyui-filmcomp",
                        help="FilmComp root (defaults to the sibling checkout)")
    parser.add_argument("--check", action="store_true", help="Report drift without writing files")
    args = parser.parse_args()
    repo = args.filmcomp.resolve()
    if not (repo / "filmcomp/__init__.py").is_file() or not (repo / "example_workflows").is_dir():
        parser.error(f"Could not find a FilmComp checkout at {repo}")
    changed = []
    for source, target in FILES.items():
        src, dst = ROOT / source, repo / target
        if not src.is_file():
            parser.error(f"Missing source file {src}")
        if dst.is_symlink() or not dst.resolve().is_relative_to(repo):
            parser.error(f"Unexpected destination {dst}")
        if not dst.is_file() or src.read_bytes() != dst.read_bytes():
            changed.append((src, dst))
    for src, dst in changed:
        if args.check:
            print(f"Missing or different: {dst}")
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            print(f"Updated {dst}")
    if not changed:
        print("All three shared example files match.")
    return int(args.check and bool(changed))


if __name__ == "__main__":
    sys.exit(main())
