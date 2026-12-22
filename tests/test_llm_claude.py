"""write_ir through the real anthropic SDK, against a local server that answers like the Messages API. No key, no network
and no credit. The server speaks HTTP because the SDK changed its HTTP library in 1.0 (httpx to httpx2), so a mocked
transport would only fit one side of that change; CI runs these on the oldest SDK requirements.txt allows and the newest.
"""

import base64
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import torch
from PIL import Image

from minimax_h3_pro import llm_claude

pytest.importorskip("anthropic", reason="needs the SDK: python -m pip install -r requirements.txt")

FIELDS = {"integrated_multimodal_description": "a café at dusk", "overall_soundscape": "rain", "non_diegetic_music": "none"}
USAGE = {"input_tokens": 1000, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}


def _reply(text, model="claude-opus-5-5", stop_reason="end_turn", stop_details=None, usage=None, output_tokens=500,
           before=()):
    """The events of one streamed reply: `before` (content blocks), then the text split over several deltas."""
    blocks = [(b, []) for b in before]
    blocks.append(({"type": "text", "text": ""},
                   [{"type": "text_delta", "text": text[i:i + 20]} for i in range(0, len(text), 20)]))
    events = [{"type": "message_start", "message": {
        "id": "msg_1", "type": "message", "role": "assistant", "model": model, "content": [], "stop_reason": None,
        "stop_sequence": None, "usage": {**USAGE, **(usage or {}), "output_tokens": 1}}}]
    for i, (block, deltas) in enumerate(blocks):
        events.append({"type": "content_block_start", "index": i, "content_block": block})
        events += [{"type": "content_block_delta", "index": i, "delta": d} for d in deltas]
        events.append({"type": "content_block_stop", "index": i})
    events.append({"type": "message_delta", "usage": {"output_tokens": output_tokens},
                   "delta": {"stop_reason": stop_reason, "stop_sequence": None, "stop_details": stop_details}})
    events.append({"type": "message_stop"})
    return 200, "text/event-stream", "".join("event: %s\ndata: %s\n\n" % (e["type"], json.dumps(e)) for e in events)


def _failure(status, kind, message):
    return status, "application/json", json.dumps({"type": "error", "error": {"type": kind, "message": message}})


@pytest.fixture
def api(tmp_path, monkeypatch):
    """A stand-in Messages API. Set `api.answer`; `api.requests` holds (path, headers, body) of every call."""
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            server.requests.append((self.path, {k.lower(): v for k, v in self.headers.items()}, body))
            if server.answer is None:
                return  # hang up
            status, kind, text = server.answer
            data = text.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("x-should-retry", "false")  # the SDK waits and retries 429 and 5xx otherwise
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.requests, server.answer = [], _reply(json.dumps(FIELDS))
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()

    # nothing of the person running the tests: no key from the environment, no `ant auth login` profile, no proxy
    for name in ("API_KEY", "AUTH_TOKEN", "PROFILE", "CONFIG_DIR", "IDENTITY_TOKEN", "IDENTITY_TOKEN_FILE",
                 "FEDERATION_RULE_ID", "ORGANIZATION_ID", "CUSTOM_HEADERS"):
        monkeypatch.delenv("ANTHROPIC_" + name, raising=False)
    for name in ("HOME", "USERPROFILE", "APPDATA"):
        monkeypatch.setenv(name, str(tmp_path / "home"))
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:%d" % server.server_port)

    server.key = tmp_path / "anthropic_api_key.txt"
    server.key.write_text("sk-ant-test\n", encoding="utf-8")
    monkeypatch.setattr(llm_claude, "key_file", lambda: str(server.key))
    monkeypatch.setattr(llm_claude, "_CLIENT_CACHE", (None, None))
    yield server
    server.shutdown()
    server.server_close()


def _write(model="claude-opus-5-5", images=(), **kwargs):
    return llm_claude.write_ir("the guide", "a cafe", images, model, "high", **kwargs)


def _sent_key(headers):
    """The 0.x SDKs send the key as x-api-key, the 2.x ones as a bearer token."""
    return headers.get("x-api-key") or headers["authorization"].removeprefix("Bearer ")


def _error(**kwargs):
    with pytest.raises(llm_claude.ClaudeError) as e:
        _write(**kwargs)
    return str(e.value)


def test_request_holds_the_cached_guide_the_labelled_pictures_and_the_schema(api):
    fields, _ = _write(images=[("First frame:", torch.zeros(1, 40, 60, 3))])
    assert fields == FIELDS

    (path, headers, body), = api.requests
    assert path.split("?")[0] == "/v1/messages"
    assert _sent_key(headers) == "sk-ant-test"
    assert body["model"] == "claude-opus-5-5" and body["stream"] is True and body["max_tokens"] == 32000
    assert body["system"] == [{"type": "text", "text": "the guide", "cache_control": {"type": "ephemeral"}}]
    assert body["output_config"] == {"effort": "high",
                                     "format": {"type": "json_schema", "schema": llm_claude.IR_SCHEMA}}
    label, image, user = body["messages"][0]["content"]
    assert label == {"type": "text", "text": "First frame:"} and user == {"type": "text", "text": "a cafe"}
    assert image["source"]["media_type"] == "image/jpeg"
    assert Image.open(io.BytesIO(base64.b64decode(image["source"]["data"]))).size == (60, 40)


def test_a_node_can_send_its_own_schema(api):
    schema = {"type": "object", "properties": {"prompt": {"type": "string"}}, "required": ["prompt"],
              "additionalProperties": False}
    api.answer = _reply('{"prompt": "x"}')
    assert _write(schema=schema, max_tokens=9000)[0] == {"prompt": "x"}
    body = api.requests[0][2]
    assert body["output_config"]["format"]["schema"] == schema and body["max_tokens"] == 9000


def test_new_nodes_start_on_sonnet_5_6():
    assert llm_claude.MODELS[0] == "claude-sonnet-5-6"  # the nodes take the first as their default


@pytest.mark.parametrize("model", llm_claude.MODELS)
def test_only_models_with_a_fallback_ask_for_one(api, model):
    _write(model=model)
    _, headers, body = api.requests[0]
    if model in llm_claude.FALLBACK_MODELS:
        assert body["fallbacks"] == "default"
        assert "server-side-fallback-2026-07-01" in headers["anthropic-beta"]
    else:
        assert "fallbacks" not in body
        assert headers.get("anthropic-beta") != ""  # an empty header is rejected


def test_the_cost_counts_cache_writes_and_reads_at_their_own_prices(api):
    api.answer = _reply(json.dumps(FIELDS), output_tokens=1000,
                        usage={"input_tokens": 1000, "cache_creation_input_tokens": 4000, "cache_read_input_tokens": 50000})
    _, usage = _write()
    # Opus 5.5: (1000 + 1.25 * 4000) * $4 + 50000 * $0.20 + 1000 * $20, per million
    assert usage == "Claude claude-opus-5-5 (high effort): 55000 tokens in / 1000 out, about $0.054"


def test_a_fallback_reply_is_read_and_reported_as_the_model_that_answered(api):
    fallback = {"type": "fallback", "from": {"model": "claude-opus-5-5"}, "to": {"model": "claude-opus-4-8"}}
    api.answer = _reply(json.dumps(FIELDS), model="claude-opus-4-8", before=[fallback])
    fields, usage = _write()
    assert fields == FIELDS
    assert usage == "Claude claude-opus-4-8 (high effort): 1000 tokens in / 500 out"  # not in PRICES, so no cost


def test_a_fallback_partway_through_leaves_the_first_models_unfinished_json_out(api):
    fallback = {"type": "fallback", "from": {"model": "claude-opus-5-5"}, "to": {"model": "claude-opus-4-8"}}
    api.answer = _reply(json.dumps(FIELDS), before=[{"type": "text", "text": '{"integrated_multi'}, fallback])
    assert _write()[0] == FIELDS


@pytest.mark.parametrize("model", ["claude-opus-5-6", "claude-sonnet-5-6"])
def test_the_5_6_models_cost_the_same_as_5_5(api, model):
    api.answer = _reply(json.dumps(FIELDS), model=model)
    fields, usage = _write(model=model)
    assert fields == FIELDS and api.requests[0][2]["model"] == model
    cost = {"claude-opus-5-6": "$0.014", "claude-sonnet-5-6": "$0.007"}[model]  # 1000 tokens in, 500 out
    assert usage == "Claude %s (high effort): 1000 tokens in / 500 out, about %s" % (model, cost)


@pytest.mark.parametrize("text", ["", '{"integrated_multi', json.dumps(FIELDS)])
def test_a_reply_that_never_fit_the_schema_is_not_used(api, text):
    api.answer = _reply(text, model="claude-opus-5-6", stop_reason="schema_enforcement_failed")
    assert _error(model="claude-opus-5-6").startswith("Claude's reply didn't fit the prompt format. Queue it again")
    assert len(api.requests) == 1  # a failed reply is billed, so there is no silent second one


def test_thinking_before_the_json_is_ignored(api):
    api.answer = _reply(json.dumps(FIELDS), before=[{"type": "thinking", "thinking": "", "signature": "abc"}])
    assert _write()[0] == FIELDS


def test_a_refusal_gives_claudes_reason(api):
    api.answer = _reply("", stop_reason="refusal",
                        stop_details={"type": "refusal", "category": "cyber", "explanation": "not this one"})
    assert _error() == "Claude declined this request: not this one. Switch the provider to local for this one."
    api.answer = _reply("", stop_reason="refusal")
    assert _error() == "Claude declined this request. Switch the provider to local for this one."


def test_a_cut_off_or_malformed_reply_says_so(api):
    api.answer = _reply('{"integrated_multimodal', stop_reason="max_tokens")
    assert "ran out of room (32000 tokens)" in _error()
    api.answer = _reply("Here is your prompt")
    assert _error() == "Claude's reply wasn't valid JSON"


@pytest.mark.parametrize("status, kind, expected", [
    (400, "invalid_request_error", "Claude rejected the request: the reason"),
    (403, "permission_error", "Claude: this key can't use claude-opus-5-5: the reason"),
    (404, "not_found_error", "Claude: unknown model 'claude-opus-5-5': the reason"),
    (429, "rate_limit_error", "Claude rate limit reached; try again shortly: the reason"),
    (500, "api_error", "Claude API error 500: the reason"),
    (529, "overloaded_error", "Claude API error 529: the reason"),
])
def test_api_errors_give_the_apis_own_reason(api, status, kind, expected):
    api.answer = _failure(status, kind, "the reason")
    assert _error() == expected
    assert len(api.requests) == 1


def test_a_rejected_key_names_the_key_file(api):
    api.answer = _failure(401, "authentication_error", "invalid x-api-key")
    assert _error().startswith("Claude rejected the credentials: check the key in %s or ANTHROPIC_API_KEY" % api.key)


@pytest.mark.parametrize("text", ["", "<html>Bad gateway</html>", '{"detail": "no upstream"}'])
def test_an_error_that_is_not_from_the_api_shows_its_status_once(api, text):
    api.answer = 502, "text/html", text
    message = _error()
    assert message.startswith("Claude API error 502") and message.count("502") == 1, message


def test_a_dropped_connection_says_to_check_it(api, monkeypatch):
    client = llm_claude._client().with_options(max_retries=0)  # skip the SDK's waits between retries
    monkeypatch.setattr(llm_claude, "_client", lambda: client)
    api.answer = None
    assert _error() == "Couldn't reach the Claude API; check the internet connection."


def test_missing_credentials_name_the_key_file(api):
    api.key.unlink()
    message = _error()
    assert message.startswith("No Claude credentials found: put the key in %s" % api.key), message
    assert not api.requests


def test_the_environment_key_works_without_a_key_file(api, monkeypatch):
    api.key.unlink()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-env")
    assert _write()[0] == FIELDS
    assert _sent_key(api.requests[0][1]) == "sk-ant-env"
