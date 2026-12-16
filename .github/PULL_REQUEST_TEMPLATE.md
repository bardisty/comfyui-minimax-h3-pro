<!-- Title: short summary, e.g. "fix: handle non-24fps input in Frames to AV Latent".
     The GitHub release lists merged PR titles.
     A PR that bumps the version also needs a "## Release notes" section, written for users. It opens the release. -->

## What and why



## Checklist

- [ ] `python -m compileall -q __init__.py minimax_h3_pro tests` and `ruff check --select F,E9 __init__.py minimax_h3_pro tests .github` pass
- [ ] `python -m pytest tests` passes
- [ ] `python .github/scripts/check_examples.py` passes (if examples changed)
- [ ] `web/run_info.js` passes `node --check` as `.mjs` and works in classic canvas and Nodes 2.0 (if `web/` changed)
- [ ] `pyproject.toml` `version` is unchanged (unless this PR is cutting a release)
