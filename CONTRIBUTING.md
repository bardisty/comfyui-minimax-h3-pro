# Contributing to MiniMax H3 Pro

Small fixes and ComfyUI compatibility updates can go straight to a pull request. For a new node or a change to an existing node's inputs, open an issue first to settle the shape before you write the code. This pack wraps ComfyUI's native MiniMax H3 nodes (`comfy_extras.nodes_minimax_h3`) rather than replacing them.

For security issues, use [GitHub's private advisory form](https://github.com/bardisty/comfyui-minimax-h3-pro/security/advisories/new) instead of opening a public issue (see [`SECURITY.md`](SECURITY.md)).

## Reporting bugs

Use the [bug report form](https://github.com/bardisty/comfyui-minimax-h3-pro/issues/new?template=bug_report.yml). Include the run report shown on the node (or the full ComfyUI console traceback), your GPU and VRAM, and the exact versions of ComfyUI, the frontend, and this pack.

If a render looks wrong or crashes during sampling, try switching `speed` on **Fast Sampling** to `off (stock)` (or bypassing the node) and say whether the bug still happens. That separates issues in `accelerate.py` from upstream ComfyUI or H3 behavior.

## Local setup

Clone your fork into `ComfyUI/custom_nodes/comfyui-minimax-h3-pro` (or symlink your checkout there), then install the dependency into ComfyUI's Python environment:

```bash
pip install -r requirements.txt
```

The pack needs Python 3.10 or newer and ComfyUI 0.45.0 or newer (`requires-comfyui` in `pyproject.toml`). If you use a ComfyUI internal that a newer release added, raise both the floor there and `MIN_COMFYUI` in `minimax_h3_pro/nodes.py`. The compatibility tests run on that oldest version, too. Beyond ComfyUI itself, `requirements.txt` only adds `anthropic>=0.120.0`.

You don't need a ComfyUI install to run the unit tests. `tests/conftest.py` stubs the ComfyUI modules the nodes import. `tests/test_llm_claude.py` runs the real `anthropic` SDK against a local server, so it needs no key and spends no credit; without the SDK, pytest skips it. `av` reads a real clip for the **Video to 24 fps** tests, and pytest skips those without it. On Python 3.10, the release-note tests use `tomli` to read the project version.

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt numpy pillow av pytest ruff "tomli; python_version < '3.11'"
```

Don't commit API keys or local scratch files. `anthropic_api_key.txt`, `*.local.*`, and `tools/` are in `.gitignore`, and the Claude nodes read keys from `ComfyUI/user/anthropic_api_key.txt` or `ANTHROPIC_API_KEY`.

## Repository layout

| Path | What's in it |
| --- | --- |
| `minimax_h3_pro/` | Node definitions (`nodes.py`, `accelerate.py`, `encode.py`, `refgen.py`, `remake.py`, `race.py`, `video.py`) and prompt writers (`context_ir.py`, `ref_ir.py`, `remake_prompt.py`, `image_prompt.py`, `llm_claude.py`, `guides.py`), `example_prompt.py`, which hands an example its included prompt (`example_*.txt`) while its inputs still match, and `progress.py`, which sends the live stage text a long node shows while it runs. |
| `web/` | Frontend ES modules. `claude_settings.js` shows only the selected provider's settings on the prompt writers: `claude_*` when `provider` is `claude`, `temperature` and `max_tokens` when it is local. Choosing the local writer also turns on its bypassed loader. `run_info.js` shows each node's `ui.PreviewText` run summary on the node itself, the stage a long node is on while it runs, and the reason when a node fails. `models.js` selects a workflow's models in the subfolders they're kept in. `canvas_settings.js` hides the older `hires_scale` on **Canvas & Timing** while none of its `hires_` outputs is connected. `samples.js` copies an example's sample media into `ComfyUI/input/` as the example opens. |
| `example_workflows/` | Template workflows (`.json`), their thumbnails (`.jpg`), and public-domain sample media under `example_workflows/media/`. |
| `tests/` | Unit tests for pure helpers and CPU-runnable logic, with ComfyUI stubs in `tests/conftest.py`. |
| `.github/` | CI workflows, the example validator (`scripts/check_examples.py`), and the ComfyUI/frontend compatibility suite (`comfyui-compat/`), which runs daily and on pull requests that change the pack. |

## Running checks

On every pull request, [CI](.github/workflows/ci.yml) runs the [unit tests](.github/workflows/tests.yml) on Python 3.10 (with the oldest `anthropic` SDK that `requirements.txt` allows) and 3.13 (with the newest), and on Windows with Python 3.13, alongside the lint steps on Python 3.12. When the pull request changes the pack, its examples or dependencies, or the compatibility checks themselves, CI also runs the ComfyUI compatibility tests. The required `checks` job passes only when all of them do.

```bash
ruff check --select F,E9 __init__.py minimax_h3_pro tests .github
python .github/scripts/check_examples.py
python -m pytest tests
```

Always pass `tests` to `pytest` instead of running bare `pytest` from the repo root. The root `__init__.py` uses relative imports for ComfyUI, and `tests/pytest.ini` sets `tests/` as the rootdir so pytest doesn't try to import the repo root as a package.

CI also syntax-checks `web/*.js` with Node. The scripts are ES modules with no `package.json` next to them, so copy each one to a `.mjs` file before running `node --check`:

```bash
# bash
for f in web/*.js; do cp "$f" "/tmp/$(basename "$f" .js).mjs" && node --check "/tmp/$(basename "$f" .js).mjs"; done
```

```powershell
# PowerShell
Get-ChildItem web\*.js | ForEach-Object { $m = "$env:TEMP\$($_.BaseName).mjs"; Copy-Item $_.FullName $m; node --check $m }
```

If you change a script in `web/`, test it in ComfyUI under both the classic canvas and Nodes 2.0. The compatibility job ([`.github/workflows/comfyui-compat-tests.yml`](.github/workflows/comfyui-compat-tests.yml)) runs Playwright against both layouts and checks `web/*.js` with [`.github/comfyui-compat/check_js_api.py`](.github/comfyui-compat/check_js_api.py) to catch removed `window.comfyAPI` helpers. Guard any frontend helper that might disappear across frontend versions (the way `updateTextPreviewWidgets` did in frontend 1.61).

The compatibility tests run on the newest ComfyUI, with the frontend it pins and with the newest frontend, and on the oldest ComfyUI the pack supports. They install the package the Comfy Registry would get, so a file that `.comfyignore` wrongly leaves out fails here. Versions that already passed with the same code are skipped. Pull requests always use a GitHub-hosted runner, and a new commit cancels the older run on that pull request.

[`comfyui-compat.yml`](.github/workflows/comfyui-compat.yml) runs the same tests once a day and keeps an issue open while they fail. If a new ComfyUI or frontend release breaks the pack, pull requests that change the pack can't merge until it's fixed. Pull requests that only change docs or tests still can. To test other versions, start that workflow from the Actions tab.

Pin external GitHub Actions to full commit SHAs with the release tag in a comment. Dependabot checks for updates weekly.

## Conventions

### Nodes

Nodes use ComfyUI's V3 API (`io.ComfyNode` from `comfy_api.latest`), belong to the `MiniMax H3 Pro` category, and register in `MiniMaxH3ProExtension.get_node_list()` in `minimax_h3_pro/nodes.py`. Give every node a `node_id` starting with `MiniMaxH3Pro` and a `display_name` ending in `(H3 Pro)`. The report extension checks both the category and the ID prefix because KJNodes' `MiniMaxH3PromptWeight` shares that prefix.

ComfyUI stores widget values by position in saved workflows, so append new widgets at the end of `inputs` with defaults (and `advanced=True` when they rarely need changing) instead of inserting them in the middle. If a breaking schema change is unavoidable, call it out in the pull request.

### Comfy Registry scan and external files

This pack publishes to the Comfy Registry, which runs an automated static security scan on every release. Earlier versions triggered the scan on `os.environ` lookups in `llm_claude.py` and guide downloads in `guides.py`, so be careful with anything that looks like credential access or network I/O:

- Let the `anthropic` SDK read `ANTHROPIC_API_KEY` on its own instead of reading `os.environ` in runtime code.
- Avoid `subprocess`, `eval`, `exec`, and new network calls. They tend to trigger Registry rejections. The scan has flagged `urllib.request.urlopen`, `aiohttp` sessions, `subprocess.Popen`, `os.environ` lookups and any `raw.githubusercontent.com` URL; it accepted `torch.hub.download_url_to_file` with a `github.com` URL. `tests/test_registry_scan.py` fails on the flagged patterns in shipped code.
- Don't commit MiniMax's prompt guides or weights into this repo. `guides.py` fetches MiniMax's reference files on first use, pinned to a commit or SHA-256 hash.

### Speed patches

Changes in `minimax_h3_pro/accelerate.py` must leave `speed="off (stock)"` untouched so users always have a stock baseline when troubleshooting. If an upstream node already set a custom attention backend, leave it alone. [`check_fast_sampling.py`](.github/comfyui-compat/check_fast_sampling.py) samples a tiny random H3 model through a real ComfyUI and fails when Fast Sampling's predictions differ from stock's, or when one of its fast paths silently falls back. The compatibility job runs it on the CPU. If you change `accelerate.py`, and before a release, also run it on a GPU, where INT8 attention, Sol-Attn and the fused kernels run. The second command offloads every weight through a single stream, the setup most likely to corrupt weights kept loaded across chunks:

```bash
# with the Python your ComfyUI uses
python .github/comfyui-compat/check_fast_sampling.py --comfyui PATH/TO/ComfyUI --pack-dir . --device cuda
python .github/comfyui-compat/check_fast_sampling.py --comfyui PATH/TO/ComfyUI --pack-dir . --device cuda --novram --async-offload 1
```

For performance pull requests, include before-and-after timings with your GPU model, workflow, and steady time per step after step 1 (step 1 includes moving the model onto the GPU).

### Example workflows

Every workflow in `example_workflows/` needs a matching `.jpg` thumbnail with the same base name, and every node from a custom pack needs `properties.cnr_id` set so ComfyUI's missing-node dialog offers the right pack. Run `python .github/scripts/check_examples.py` after saving a workflow from ComfyUI or editing its JSON by hand. It also checks the wiring (each link must join an output and an input that both list it, and the link's type must fit both slots) and the sample lists described below. The ComfyUI compatibility job (daily, and on pull requests that change the pack) checks each example node against the node's real schema, too: its inputs must have the schema's names and order, and its saved widget values must line up with the node's widgets. It also opens every example on both canvases and fails when a note's text overflows its box. Nodes 2.0 spaces markdown more loosely than the classic canvas, so size notes for Nodes 2.0.

#### Sync FilmComp Example 09

[MiniMax Example 12](example_workflows/12_santa_swap_and_film_composite.json) is the source for FilmComp Example 09. The sync script copies the workflow to FilmComp's `example_workflows/` folder as `09_advanced_character_replacement_with_minimax_h3.json`. It leaves the thumbnail alone, because FilmComp has its own. Both packs use the same paths for the dancer clip (`example_workflows/media/dancer_1949.mp4`) and review video (`docs/images/santa_filmcomp.mp4`).

Run `python .github/scripts/sync_filmcomp_example.py --check` from this repository to list missing or different files without writing. The script looks for a sibling `comfyui-filmcomp` checkout by default. Use `--filmcomp PATH` to select another checkout.

Review any FilmComp edits you want to keep before running the command without `--check`. It **overwrites differing files** and copies missing ones.

Commit changes in each repository separately. Before shipping the copy in FilmComp, check that the released MiniMax pack supports the workflow's inputs and that FilmComp's contributor guide links to the source under `example_workflows/`.

#### Sample media

Sample media goes directly in `example_workflows/media/` and ships in the registry package. List the file each **Load Image**, **Load Video** or **Load Audio** node opens with in the example's `extra.minimax_h3_pro_samples`, and `web/samples.js` copies it into `ComfyUI/input/` when the example opens:

```json
"minimax_h3_pro_samples": [
 {"nodeId": 3, "widget": "image", "file": "media/cabinet_card_woman_1890.jpg"},
 {"nodeId": 33, "widget": "audio", "file": "media/hope_is_the_thing_librivox.mp3"}
]
```

The widget is `image`, `file` or `audio`, and it must still hold the file's name. A sample is copied only while its widget names it, and never over a file that's already in `ComfyUI/input/`. `check_examples.py` checks the lists against `example_workflows/media/` and fails on a file no example uses. It also keeps each file under 5 MB and the folder under 20 MB, since every install and update downloads it. Example 12 lists its dancer clip too, so FilmComp's copy of the workflow gets the clip from this pack.

For manual downloads in workflow notes, link to the exact sample at a commit that contains it. A link to `main` can break when a folder moves or return different media after an update. Keep the text in `widgets_values` and `widgets_values_named` identical.

Don't leave personal paths or local file names outside `example_workflows/media/` in a workflow. Any new sample media in `example_workflows/media/` must be public domain or under a license that allows redistribution, with its source credited in `README.md`.

## Pull requests

Keep pull requests focused on one change, and add unit tests in `tests/` for helper logic you add or fix.

Don't bump `version` in `pyproject.toml` in a regular PR. Pushing a changed version to `main` publishes to the Comfy Registry and creates a GitHub release ([`.github/workflows/release.yml`](.github/workflows/release.yml)).

The GitHub release folds a list of the titles of the PRs merged since the last release under its notes, so write titles that make sense in a changelog. Commit messages in this repo use short prefixes like `fix:`, `feat:`, `docs:`, and `test:`.

## Releases

The [Release workflow](.github/workflows/release.yml) skips versions already on the Registry, including versions awaiting review. For a new version it runs all of CI on that commit, including the ComfyUI tests, then publishes to the Registry, then creates the GitHub release. Each step waits for the one before it. If CI fails, nothing is released. Merge a fix, then run the Release workflow by hand from the Actions tab. When the failure comes from ComfyUI and not from this pack, choose "release without the ComfyUI tests" there. "Dry run" does everything except publish.

Published releases are immutable: their tag and files can't change, and a deleted version number can't be used again. The title and notes stay editable. To add a cover image, edit the release on GitHub and drag the image onto the first line of the notes, instead of attaching it as a release file. Later updates from `CHANGELOG.md` keep it.

A release is its own pull request, titled `chore: release vX.Y.Z`. It bumps `version` in `pyproject.toml` and adds a section for that version at the top of [CHANGELOG.md](CHANGELOG.md). A test fails while the version in `pyproject.toml` has no section, so the two always land together; `python .github/scripts/release_notes.py check` runs the same check on its own. The GitHub release's notes are the section with GitHub's list of merged pull requests folded under it. The Comfy Registry gets only the section's summary paragraph, followed by a link to the GitHub release. To correct the notes later, edit the section in a pull request. Once it merges, the release page follows, for the current version only. The registry doesn't follow: after a version is published, its registry changelog can only be changed through the registry API.

Write the section for people updating the pack: what they'll notice and what they have to do. Work from the bodies of the pull requests merged since the last release, `git diff --stat vPREVIOUS..HEAD`, and the example workflows that changed. Check the code when a pull request body and the code disagree. Don't copy pull request titles; GitHub's list already has them.

```markdown
## X.Y.Z: A few words on the main change

A short summary in plain text: the main change first, then anything people have to do when they update.

### Before you update

- What someone updating has to do: reload an example, download a model, rewire a node, re-run a cached Claude prompt, or expect a changed default.
- When there's nothing to do, say so: "Nothing to do. Saved workflows load and run as before."

### New

- **Node Name** does something new. Name the input in code font, and say how to use it.

### Fixed

- **Node Name** no longer does the wrong thing.
```

- The summary paragraph is required. It's the version's changelog on the Comfy Registry, which shows it as plain text in one paragraph and cuts it to about two lines in its version list. So put the main change in the first sentence, use at most 500 characters, and leave out Markdown: write node and input names without bold, code font or links. The check fails on a missing summary, Markdown, a second paragraph, or more than 500 characters.
- `### Before you update` is required, and the check fails without it. Leave out New or Fixed when there's nothing to put in it.
- Start each bullet with the node's name in bold, without "(H3 Pro)". Say what users see, not how the code changed.
- One bullet per node or feature, however many pull requests touched it.
- Leave out fixes for bugs no release had, and changes users don't see, such as tests, CI and refactors.
- Name examples by number. List an example under "Before you update" only when reloading it changes what it does.
- Aim for about ten bullets.
- The words after the version go into the release title (`vX.Y.Z: ...`), which shows in the release list and in GitHub's notification email.
- Inside a section, use `###` and `####` headings. The next `##` heading ends the section.

## License

MiniMax H3 Pro is licensed under `GPL-3.0-or-later`, matching ComfyUI. Contributions go under the same license (see [`LICENSE`](LICENSE)).
