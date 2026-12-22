import base64
import io
import json
import os
import sys

import torch

# the first is the default on new nodes
MODELS = ["claude-sonnet-5-6", "claude-opus-5-6", "claude-sonnet-5-5", "claude-opus-5-5", "claude-fable-5-2",
          "claude-haiku-5-5"]
EFFORTS = ["low", "medium", "high", "xhigh", "max"]
# $ per million tokens: input, output, cache read (cache writes cost 1.25x input)
PRICES = {"claude-opus-5-5": (4, 20, 0.2), "claude-opus-5-6": (4, 20, 0.2), "claude-sonnet-5-5": (2, 10, 0.1),
          "claude-sonnet-5-6": (2, 10, 0.1), "claude-fable-5-2": (8, 40, 0.2), "claude-haiku-5-5": (0.1, 0.5, 0.01)}
# models that take server-side refusal fallbacks in "default" mode
FALLBACK_MODELS = {"claude-opus-5-5", "claude-opus-5-6", "claude-sonnet-5-5", "claude-sonnet-5-6", "claude-fable-5-2"}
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


def _no_credentials():
    return ClaudeError("No Claude credentials found: put the key in %s, set the ANTHROPIC_API_KEY environment variable "
                       "before starting ComfyUI, or sign in with the Anthropic CLI (`ant auth login`). To write the prompt "
                       "without Claude, set provider to local LLM and connect a vision LLM to the llm input." %
                       (key_file() or "anthropic_api_key.txt in the ComfyUI user folder"))


def _is_missing_credentials(e):
    """The SDK raises a TypeError (or CredentialsError) when it finds no credentials, at the first request rather than
    when the client is built."""
    credentials_error = getattr(sys.modules.get("anthropic"), "CredentialsError", None)
    if credentials_error is not None and isinstance(e, credentials_error):
        return True
    return isinstance(e, TypeError) and "authentication" in str(e).lower()


def key_file():
    try:
        import folder_paths
        return os.path.join(folder_paths.get_user_directory(), "anthropic_api_key.txt")
    except Exception:
        return None


def _price(model):
    """PRICES for `model`, also for a dated snapshot of a listed model (claude-sonnet-5-5-20260715)."""
    if not isinstance(model, str):
        return None
    return PRICES.get(model) or next((p for k, p in PRICES.items() if model.startswith(k + "-")), None)


def _file_key():
    path = key_file()
    if not path or not os.path.isfile(path):
        return None
    with open(path, "rb") as f:
        raw = f.read()
    # Windows editors may save a BOM, and PowerShell 5's `echo key > file` writes UTF-16
    try:
        key = raw.decode("utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig").strip()
    except UnicodeDecodeError:
        raise ClaudeError("%s isn't UTF-8 or UTF-16 text; save it again with only the key in it" % path) from None
    if any(c.isspace() or not c.isprintable() for c in key):
        raise ClaudeError("%s holds more than the key (spaces, extra lines or a note); save it again with only the key "
                          "in it" % path)
    return key or None


_CLIENT_CACHE = (None, None)


def _client():
    global _CLIENT_CACHE
    import anthropic
    key = _file_key()
    if _CLIENT_CACHE[0] == key and _CLIENT_CACHE[1] is not None:
        return _CLIENT_CACHE[1]
    client = anthropic.Anthropic(api_key=key) if key else anthropic.Anthropic()
    _CLIENT_CACHE = (key, client)
    return client


def _fit(width, height):
    k = min(1.0, LONG_SIDE / max(width, height))
    w, h = max(28, round(width * k)), max(28, round(height * k))
    while -(-w // 28) * -(-h // 28) > MAX_PATCHES:
        w, h = max(28, int(w * 0.99)), max(28, int(h * 0.99))
    return w, h


def image_block(image):
    from PIL import Image

    arr = image[0, ..., :3].clamp(0, 1).mul(255.0).round().to(torch.uint8).cpu().numpy()
    im = Image.fromarray(arr)
    size = _fit(im.width, im.height)
    if size != im.size:
        im = im.resize(size, Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=92)
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                        "data": base64.standard_b64encode(buf.getvalue()).decode("ascii")}}


def _reason(e):
    """The API's own words for an SDK status error. `e.message` wraps them, differently per SDK version
    ("Error code: 400 - {...}" in 0.x)."""
    error = e.body.get("error") if isinstance(e.body, dict) else None
    message = error.get("message") if isinstance(error, dict) else None
    return message or e.message.removeprefix("Error code: ")


def _api_error(anthropic, e, model):
    """A ClaudeError that says what to do about an SDK error; other exceptions pass through unchanged."""
    if isinstance(e, anthropic.AuthenticationError):
        return ClaudeError("Claude rejected the credentials: check the key in %s or ANTHROPIC_API_KEY (or sign in "
                           "again with `ant auth login`)." % (key_file() or "anthropic_api_key.txt"))
    if isinstance(e, anthropic.PermissionDeniedError):
        return ClaudeError("Claude: this key can't use %s: %s" % (model, _reason(e)))
    if isinstance(e, anthropic.NotFoundError):
        return ClaudeError("Claude: unknown model %r: %s" % (model, _reason(e)))
    if isinstance(e, anthropic.RateLimitError):
        return ClaudeError("Claude rate limit reached; try again shortly: %s" % _reason(e))
    if isinstance(e, anthropic.BadRequestError):
        return ClaudeError("Claude rejected the request: %s" % _reason(e))
    if isinstance(e, anthropic.APIStatusError):
        text = _reason(e)
        text = text if text.startswith(str(e.status_code)) else "%s: %s" % (e.status_code, text)
        return ClaudeError("Claude API error %s" % text)
    if isinstance(e, anthropic.APIConnectionError):
        return ClaudeError("Couldn't reach the Claude API; check the internet connection.")
    return e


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
    try:
        client = _client()
        with client.beta.messages.stream(**request) as stream:
            msg = stream.get_final_message()
    except Exception as e:
        if _is_missing_credentials(e):
            raise _no_credentials() from e
        error = _api_error(anthropic, e, model)
        if error is e:
            raise
        raise error from e


    if msg.stop_reason == "refusal":
        why = getattr(getattr(msg, "stop_details", None), "explanation", None)
        raise ClaudeError("Claude declined this request%s. Switch the provider to local for this one." %
                          (": " + why if why else ""))
    if msg.stop_reason == "max_tokens":
        raise ClaudeError("Claude ran out of room (%d tokens); lower the effort and try again." % max_tokens)
    if msg.stop_reason == "schema_enforcement_failed":  # only models after 5.5; the reply is billed but unusable
        raise ClaudeError("Claude's reply didn't fit the prompt format. Queue it again, or pick a 5.5 model in "
                          "claude_model if it keeps happening.")
    # after a fallback partway through, the first model's unfinished JSON is an earlier text block
    texts = [b.text for b in msg.content if b.type == "text"]
    try:
        fields = json.loads(texts[-1] if texts else "")
    except json.JSONDecodeError as e:
        raise ClaudeError("Claude's reply wasn't valid JSON") from e

    u = getattr(msg, "usage", None)
    fresh = getattr(u, "input_tokens", 0) or 0
    read = getattr(u, "cache_read_input_tokens", 0) or 0
    written = getattr(u, "cache_creation_input_tokens", 0) or 0
    tin = fresh + read + written
    tout = getattr(u, "output_tokens", 0) or 0
    used = getattr(msg, "model", None) or model
    price = _price(used)  # priced as the model that answered; none for an unlisted fallback, rather than a guess
    cost = ", about $%.3f" % (((fresh + 1.25 * written) * price[0] + read * price[2] + tout * price[1]) / 1e6) \
        if price else ""
    usage = "Claude %s (%s effort): %d tokens in / %d out%s" % (used, effort, tin, tout, cost)
    return fields, usage
