# Security

## Reporting

Report vulnerabilities privately through [GitHub's private vulnerability reporting](https://github.com/bardisty/comfyui-minimax-h3-pro/security/advisories/new) instead of opening a public issue.

Only the latest release is supported. Fixes ship as a new version rather than a patch to an older release.

## Threat model

MiniMax H3 Pro runs inside your ComfyUI server and browser frontend. The main trust boundaries are:

- **API credentials.** When `provider` is set to `claude`, **Context-IR Prompt**, **H3-Image Prompt** and **Remake Prompt** read an Anthropic API key from `ComfyUI/user/anthropic_api_key.txt`, `ANTHROPIC_API_KEY` / `ANTHROPIC_AUTH_TOKEN`, or `ant auth login`, and send your text to the Anthropic API with resized pictures: keyframes and reference images, and for **Remake Prompt** the repainted frame and a contact sheet of your source footage for each window. With `provider` set to a local LLM, nothing leaves your machine. Keys are never stored in workflow JSON, cached prompt files (`ComfyUI/user/minimax_h3_pro/prompts/`), or node reports. Anything that leaks a key into logs, cached prompts, reports, or workflows is a bug.
- **Guide downloads.** `minimax_h3_pro/guides.py` downloads MiniMax's official reference files on first use and caches them under `ComfyUI/user/minimax_h3_pro/guides/`. Video prompt guides are fetched from `MiniMax-AI/MiniMax-H3` on GitHub at a pinned commit (`1ce88e916de7c15b63cbaf347642503f9bc21d3d`). H3-Image expander prompts are fetched from `MiniMaxAI/MiniMax-H3-Image-PE` on Hugging Face at a pinned commit (`35603d4b63949afa12cb098227fffefedf081afa`) and checked against SHA-256 hashes before use.
- **Browser extension.** `web/run_info.js` displays each node's `ui.PreviewText` run summary inside ComfyUI. Any DOM or script injection through workflow inputs, filenames, or LLM output is a bug.
- **Sample media.** When you open a workflow that lists files in `extra.minimax_h3_pro_samples`, `web/samples.js` fetches each one from this pack's own `example_workflows/media/` folder (as ComfyUI serves it under `/api/workflow_templates/`) and uploads it to `ComfyUI/input/` through ComfyUI's `/upload/image` endpoint. It accepts only `media/<file name>` paths, never overwrites a file already in `input/`, and skips any loader that names a different file. A workflow that gets it to read outside the pack's template folder or overwrite an input file is a bug.
