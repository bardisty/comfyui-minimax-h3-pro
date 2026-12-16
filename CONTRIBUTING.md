# Contributing to MiniMax H3 Pro

Small fixes and ComfyUI compatibility updates can go straight to a pull request. For a new node or a change to an existing node's inputs, open an issue first so we can agree on the shape before you write the code. This pack wraps ComfyUI's native MiniMax H3 nodes (`comfy_extras.nodes_minimax_h3`) rather than replacing them.

For security issues, use [GitHub's private advisory form](https://github.com/bardisty/comfyui-minimax-h3-pro/security/advisories/new) instead of opening a public issue (see [`SECURITY.md`](SECURITY.md)).

## Reporting bugs

Use the [bug report form](https://github.com/bardisty/comfyui-minimax-h3-pro/issues/new?template=bug_report.yml). Include the run report shown on the node (or the full ComfyUI console traceback), your GPU and VRAM, and the exact versions of ComfyUI, the frontend, and this pack.

If a render looks wrong or crashes during sampling, try switching `speed` on **Fast Sampling** to `off (stock)` (or bypassing the node) and say whether the bug still happens. That separates issues in `accelerate.py` from upstream ComfyUI or H3 behavior.

## Local setup

Clone your fork into `ComfyUI/custom_nodes/comfyui-minimax-h3-pro` (or symlink your checkout there), then install the dependency into ComfyUI's Python environment:

```bash
pip install -r requirements.txt
```

The pack needs Python 3.10 or newer. Beyond ComfyUI itself, `requirements.txt` only adds `anthropic>=0.120.0`.

You don't need a ComfyUI install to run the unit tests. `tests/conftest.py` stubs the ComfyUI modules that the node files import, so CPU `torch`, `numpy`, `pytest`, and `ruff` are enough:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy pytest ruff
```

Don't commit API keys or local scratch files. `anthropic_api_key.txt`, `*.local.*`, and `tools/` are in `.gitignore`, and the Claude nodes read keys from `ComfyUI/user/anthropic_api_key.txt` or `ANTHROPIC_API_KEY`.

## Repository layout

| Path | What's in it |
| --- | --- |
| `minimax_h3_pro/` | Node definitions (`nodes.py`, `accelerate.py`, `encode.py`, `refgen.py`, `remake.py`, `race.py`) and prompt writers (`context_ir.py`, `ref_ir.py`, `remake_prompt.py`, `image_prompt.py`, `llm_claude.py`, `guides.py`). |
| `web/run_info.js` | Frontend ES module that shows each node's `ui.PreviewText` run summary on the node itself. |
| `examples/` | Template workflows (`.json`), their thumbnails (`.jpg`), and public-domain sample media under `examples/media/`. |
| `tests/` | Unit tests for pure helpers and CPU-runnable logic, with ComfyUI stubs in `tests/conftest.py`. |
| `.github/` | CI workflows, the example validator (`scripts/check_examples.py`), and the daily ComfyUI/frontend compatibility suite (`comfyui-compat/`). |

## Running checks

CI runs these Python checks on every pull request (see [`.github/workflows/ci.yml`](.github/workflows/ci.yml)):

```bash
python -m compileall -q __init__.py minimax_h3_pro tests
ruff check --select F,E9 __init__.py minimax_h3_pro tests .github
python .github/scripts/check_examples.py
python -m pytest tests
```

Always pass `tests` to `pytest` instead of running bare `pytest` from the repo root. The root `__init__.py` uses relative imports for ComfyUI, and `tests/pytest.ini` sets `tests/` as the rootdir so pytest doesn't try to import the repo root as a package.

CI also syntax-checks `web/*.js` with Node. Because `web/run_info.js` is an ES module with no `package.json` next to it, copy it to a `.mjs` file before running `node --check`:

```bash
# bash
cp web/run_info.js /tmp/run_info.mjs && node --check /tmp/run_info.mjs
```

```powershell
# PowerShell
Copy-Item web\run_info.js $env:TEMP\run_info.mjs; node --check $env:TEMP\run_info.mjs
```

If you change `web/run_info.js`, test it in ComfyUI under both the classic canvas and Nodes 2.0. The daily compatibility job ([`.github/workflows/comfyui-compat.yml`](.github/workflows/comfyui-compat.yml)) runs Playwright against both layouts and checks `web/*.js` with [`.github/comfyui-compat/check_js_api.py`](.github/comfyui-compat/check_js_api.py) to catch removed `window.comfyAPI` helpers. Guard any frontend helper that might disappear across frontend versions (the way `updateTextPreviewWidgets` did in frontend 1.61).

## Conventions

### Nodes

Nodes use ComfyUI's V3 API (`io.ComfyNode` from `comfy_api.latest`), belong to the `MiniMax H3 Pro` category, and register in `MiniMaxH3ProExtension.get_node_list()` in `minimax_h3_pro/nodes.py`. Give every node a `node_id` starting with `MiniMaxH3Pro` and a `display_name` ending in `(H3 Pro)`. Both `web/run_info.js` and `check_examples.py` match nodes on the `MiniMaxH3Pro` prefix.

ComfyUI stores widget values by position in saved workflows, so append new widgets at the end of `inputs` with defaults (and `advanced=True` when they rarely need changing) instead of inserting them in the middle. If a breaking schema change is unavoidable, call it out in the pull request.

### Comfy Registry scan and external files

This pack publishes to the Comfy Registry, which runs an automated static security scan on every release. Earlier versions triggered the scan on `os.environ` lookups in `llm_claude.py` and guide downloads in `guides.py`, so be careful with anything that looks like credential access or network I/O:

- Let the `anthropic` SDK read `ANTHROPIC_API_KEY` on its own instead of reading `os.environ` in runtime code.
- Avoid `subprocess`, `eval`, `exec`, and new network calls. They tend to trigger Registry rejections.
- Don't commit MiniMax's prompt guides or weights into this repo. `guides.py` fetches MiniMax's reference files on first use, pinned to a commit or SHA-256 hash.

### Speed patches

Changes in `minimax_h3_pro/accelerate.py` must leave `speed="off (stock)"` untouched so users always have a stock baseline when troubleshooting. If an upstream node already set a custom attention backend, leave it alone. For performance pull requests, include before-and-after timings with your GPU model, workflow, and steady time per step after step 1 (step 1 includes moving the model onto the GPU).

### Example workflows

Every workflow in `examples/` needs a matching `.jpg` thumbnail with the same base name, and every node from a custom pack needs `properties.cnr_id` set so ComfyUI's missing-node dialog offers the right pack. Run `python .github/scripts/check_examples.py` after saving a workflow from ComfyUI.

MiniMax Example 12 is the source for FilmComp Example 09. With the two repositories checked out side by side, run `python .github/scripts/sync_filmcomp_example.py` here after editing the workflow, thumbnail, dancer clip or review video. The command overwrites those four FilmComp files. Add `--check` to detect differences without writing or `--filmcomp PATH` to select another checkout. Review and commit the changes in each repository separately. Each README has its own guide.

Don't leave personal paths or local file names outside `examples/media/` in a workflow. Any new sample media in `examples/media/` must be public domain or under a license that allows redistribution, with its source credited in `README.md`.

## Pull requests

Keep pull requests focused on one change, and add unit tests in `tests/` for helper logic you add or fix.

Don't bump `version` in `pyproject.toml` in a regular PR. Pushing a changed version to `main` tags a GitHub release ([`.github/workflows/release.yml`](.github/workflows/release.yml)) and publishes to the Comfy Registry ([`.github/workflows/publish_action.yml`](.github/workflows/publish_action.yml)).

The release notes start with the `## Release notes` section of the PR that bumps the version. Write it for people updating the pack: what changed for them, and anything they need to do, such as new models to download or examples to reload. Use `###` for any headings inside it, because the next `##` heading ends the section. Under that section, GitHub lists the titles of the PRs merged since the last release, so write titles that make sense in a changelog. Commit messages in this repo use short prefixes like `fix:`, `feat:`, `docs:`, and `test:`.

## License

MiniMax H3 Pro is licensed under `GPL-3.0-or-later`, matching ComfyUI. Contributions go under the same license (see [`LICENSE`](LICENSE)).
