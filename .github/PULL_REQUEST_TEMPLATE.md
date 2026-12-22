<!-- Title: short summary, e.g. "fix: handle non-24fps input in Frames to AV Latent".
     The GitHub release lists merged PR titles under its notes.
     A PR that bumps the version also adds that version's section to CHANGELOG.md, which becomes the release notes.
     The section's summary paragraph becomes the version's changelog on the Comfy Registry.
     See "Releases" in CONTRIBUTING.md. -->

## What and why



## Checklist

- [ ] `python -m compileall -q __init__.py minimax_h3_pro tests` and `ruff check --select F,E9 __init__.py minimax_h3_pro tests .github` pass
- [ ] `python -m pytest tests` passes
- [ ] `python .github/scripts/check_examples.py` passes (if examples changed)
- [ ] Each `web/*.js` passes `node --check` as `.mjs` and works in classic canvas and Nodes 2.0 (if `web/` changed)
- [ ] `check_fast_sampling.py` passes on a GPU, with and without offloading (if `accelerate.py` changed; see "Speed patches" in CONTRIBUTING.md)
- [ ] `pyproject.toml` `version` is unchanged (unless this PR is cutting a release)
