"""Build the GitHub release notes for a version.

The notes start with the "## Release notes" section of the release PR (the PR that bumped the version), followed by
GitHub's generated list of merged pull requests, minus the release PR's own entry. Without that section, the notes are
just GitHub's list. release.yml fetches both inputs; this script only joins text, so it can be run locally to preview:

    gh pr view 60 --json body --jq .body > body.md
    gh api repos/bardisty/comfyui-minimax-h3-pro/releases/generate-notes -f tag_name=v0.8.2 --jq .body > generated.md
    python .github/scripts/release_notes.py --pr-body body.md --generated generated.md --release-pr 60
"""

import argparse
import re
import sys
from pathlib import Path

HEADING = re.compile(r"^##\s+release notes\s*$", re.IGNORECASE)
NEXT_SECTION = re.compile(r"^#{1,2}\s")
FENCE = re.compile(r"^\s*(```|~~~)")
ATTRIBUTION = re.compile(r"^\s*\U0001F916 Generated with \[Claude Code\]")


def release_notes_section(body: str) -> str:
    """Return the text under the "## Release notes" heading, up to the next "#" or "##" heading."""
    lines = body.replace("\r\n", "\n").split("\n")
    start = next((i + 1 for i, line in enumerate(lines) if HEADING.match(line)), None)
    if start is None:
        return ""
    section, in_fence = [], False
    for line in lines[start:]:
        if FENCE.match(line):
            in_fence = not in_fence
        elif not in_fence and NEXT_SECTION.match(line):
            break
        if not ATTRIBUTION.match(line):
            section.append(line)
    return "\n".join(section).strip()


def drop_pr(generated: str, pr: int | None) -> str:
    """Remove the release PR's own line from GitHub's generated list."""
    if pr is None:
        return generated.strip()
    entry = re.compile(rf"/pull/{pr}\s*$")
    return "\n".join(line for line in generated.splitlines() if not entry.search(line)).strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pr-body", type=Path, required=True, help="the release PR's body (may be empty)")
    parser.add_argument("--generated", type=Path, required=True, help="GitHub's generated release notes")
    parser.add_argument("--release-pr", type=int, help="the release PR's number, left out of the generated list")
    parser.add_argument("--out", type=Path, help="write the notes here instead of stdout")
    args = parser.parse_args()

    notes = release_notes_section(args.pr_body.read_text(encoding="utf-8"))
    generated = drop_pr(args.generated.read_text(encoding="utf-8"), args.release_pr)
    text = f"{notes}\n\n{generated}\n" if notes else f"{generated}\n"

    # with --out, stdout is free for workflow commands, so the run summary shows a release without a summary
    log = sys.stdout if args.out else sys.stderr
    if notes:
        print(f"Release notes taken from PR #{args.release_pr}", file=log)
    else:
        source = f"PR #{args.release_pr}" if args.release_pr else "this commit (no merged PR found)"
        print(f'::warning::{source} has no "## Release notes" section; the release lists merged PRs only', file=log)

    if args.out:
        args.out.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
