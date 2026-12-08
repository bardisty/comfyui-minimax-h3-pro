import base64
import io
import json
import os
import sys

import numpy as np

MODELS = ["claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-2", "claude-haiku-5-5"]
EFFORTS = ["low", "medium", "high", "xhigh", "max"]
PRICES = {"claude-opus-5-5": (4, 20), "claude-sonnet-5-5": (2, 10), "claude-fable-5-2": (8, 40), "claude-haiku-5-5": (0.1, 0.5)}
# models that take server-side refusal fallbacks in "default" mode
FALLBACK_MODELS = {"claude-opus-5-5", "claude-fable-5-2", "claude-sonnet-5-5"}
# Claude reads images up to 2576 px on the long edge and 4784 visual tokens (28 x 28 px patches)
LONG_SIDE = 2576
MAX_PATCHES = 4784

IR_SCHEMA = {
    "type": "object",
    "properties": {
        "integrated_multimodal_description": {"type": "string"},
        "overall_soundscape": {"type": "string"},
        "non_diegetic_music": {"type": "string"},
    },
    "required": ["integrated_multimodal_description", "overall_soundscape", "non_diegetic_music"],
    "additionalProperties": False,
}


class ClaudeError(RuntimeError):
    pass


def _windows_key():
    # a program only sees the environment variables that existed when it started, so a key saved later is read
    # from the registry
    if os.name != "nt":
        return None
    import winreg
    for root, path in ((winreg.HKEY_CURRENT_USER, "Environment"),
                       (winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment")):
        try:
            with winreg.OpenKey(root, path) as k:
                value, _ = winreg.QueryValueEx(k, "ANTHROPIC_API_KEY")
            if value and str(value).strip():
                return str(value).strip()
        except OSError:
            continue
    return None


def key_file():
    try:
        import folder_paths
        return os.path.join(folder_paths.get_user_directory(), "anthropic_api_key.txt")
    except Exception:
        return None


def _file_key():
    path = key_file()
    if not path or not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        key = f.read().strip()
    return key or None


def _client():
    import anthropic
    key = _file_key()
    if key:
        return anthropic.Anthropic(api_key=key)
    if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
        key = _windows_key()
        if key:
            return anthropic.Anthropic(api_key=key)
    return anthropic.Anthropic()


def _fit(width, height):
    k = min(1.0, LONG_SIDE / max(width, height))
    w, h = max(28, round(width * k)), max(28, round(height * k))
    while -(-w // 28) * -(-h // 28) > MAX_PATCHES:
        w, h = max(28, int(w * 0.99)), max(28, int(h * 0.99))
    return w, h


def image_block(image):
    from PIL import Image

    arr = (image[0, ..., :3].clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)
    im = Image.fromarray(arr)
    size = _fit(im.width, im.height)
    if size != im.size:
        im = im.resize(size, Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=92)
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                        "data": base64.standard_b64encode(buf.getvalue()).decode("ascii")}}


def write_ir(system, user, images, model, effort, max_tokens=32000, schema=None):
    """-> (fields dict, usage summary string)."""
    try:
        import anthropic
    except ImportError as e:
        raise ClaudeError("The anthropic package isn't installed in ComfyUI's Python. Reinstall MiniMax H3 Pro from "
                          "ComfyUI-Manager, or run: \"%s\" -m pip install -r \"%s\"" %
                          (sys.executable, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                        "requirements.txt"))) from e

    content = []
    for label, img in images:
        content += [{"type": "text", "text": label}, image_block(img)]
    content.append({"type": "text", "text": user})
    request = dict(
        model=model, max_tokens=max_tokens,
        output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema or IR_SCHEMA}},
        system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": content}],
    )
    if model in FALLBACK_MODELS:
        request.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")
    else:
        request.update(betas=[])
    try:
        client = _client()
    except TypeError as e:  # the client can't be built without any credentials
        raise ClaudeError("No Claude credentials found: set the ANTHROPIC_API_KEY environment variable, put the key in "
                          "%s, or sign in with `ant auth login`." % (key_file() or "anthropic_api_key.txt in the ComfyUI "
                                                                     "user folder")) from e
    try:
        with client.beta.messages.stream(**request) as stream:
            msg = stream.get_final_message()
    except anthropic.AuthenticationError as e:
        raise ClaudeError("Claude rejected the credentials: check ANTHROPIC_API_KEY or %s (or sign in with `ant auth login`)." % (key_file() or "anthropic_api_key.txt")) from e
    except anthropic.PermissionDeniedError as e:
        raise ClaudeError("Claude: this key can't use %s: %s" % (model, e.message)) from e
    except anthropic.NotFoundError as e:
        raise ClaudeError("Claude: unknown model %r: %s" % (model, e.message)) from e
    except anthropic.RateLimitError as e:
        raise ClaudeError("Claude rate limit reached; try again shortly: %s" % e.message) from e
    except anthropic.BadRequestError as e:
        raise ClaudeError("Claude rejected the request: %s" % e.message) from e
    except anthropic.APIStatusError as e:
        raise ClaudeError("Claude API error %s: %s" % (e.status_code, e.message)) from e
    except anthropic.APIConnectionError as e:
        raise ClaudeError("Couldn't reach the Claude API; check the internet connection.") from e

    if msg.stop_reason == "refusal":
        why = getattr(getattr(msg, "stop_details", None), "explanation", None)
        raise ClaudeError("Claude declined this request%s. Switch the provider to local for this one." %
                          (": " + why if why else ""))
    if msg.stop_reason == "max_tokens":
        raise ClaudeError("Claude ran out of room (%d tokens); lower the effort and try again." % max_tokens)
    text = "".join(b.text for b in msg.content if b.type == "text").strip()
    try:
        fields = json.loads(text)
    except json.JSONDecodeError as e:
        raise ClaudeError("Claude's reply wasn't valid JSON") from e

    u = getattr(msg, "usage", None)
    tin = (getattr(u, "input_tokens", 0) or 0) + (getattr(u, "cache_read_input_tokens", 0) or 0) + \
          (getattr(u, "cache_creation_input_tokens", 0) or 0)
    tout = getattr(u, "output_tokens", 0) or 0
    used = getattr(msg, "model", model)
    price = PRICES.get(model)
    cost = ", about $%.3f" % ((tin * price[0] + tout * price[1]) / 1e6) if price else ""
    usage = "Claude %s (%s effort): %d tokens in / %d out%s" % (used, effort, tin, tout, cost)
    return fields, usage
