"""Check a running ComfyUI server for one node pack, without a browser.

  1. the pack imported cleanly (server log)
  2. every node the pack defines is registered (/object_info)
  3. the template browser lists each example once, and its nodes match their schemas, apart from frontend-only
     notes and nodes from other packs that compat.json lists
  4. the pack's web scripts are served
  5. the smoke prompts in compat.json run and return their text reports

usage: python check_backend.py --url http://127.0.0.1:8188 --pack-dir PATH --config compat.json [--log server.log]
"""
import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
import uuid
from collections import Counter
from pathlib import Path

FRONTEND_ONLY = {"Note", "MarkdownNote", "Reroute", "PrimitiveNode"}
UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
VALUE_TYPES = {"INT", "FLOAT", "STRING", "BOOLEAN", "COMBO", "COMFY_DYNAMICCOMBO_V3"}
FRONTEND_WIDGETS = {"audioUI"}  # widgets the frontend adds beyond the schema (LoadAudio's player)


def get(url, timeout=60):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.status, r.read()


def post(url, payload):
    req = urllib.request.Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        return {"http_error": e.code, "body": e.read().decode("utf8", "ignore")}


def all_nodes(workflow):
    """nodes in a UI-format workflow, subgraphs included"""
    nodes = list(workflow.get("nodes", []))
    for sg in (workflow.get("definitions") or {}).get("subgraphs", []):
        nodes += sg.get("nodes", [])
    return nodes


def node_types(workflow):
    """node types in a UI-format workflow, subgraphs included"""
    return {n.get("type") for n in all_nodes(workflow) if n.get("type") and not UUID_RE.match(n["type"])}


def schema_problems(node, schema):
    """Compare an example node's input slots with the node's schema from /object_info.

    Every slot must name a schema input, in the schema's order. A dotted name like character_refs.picture_2 is a slot
    that a dynamic input added. The frontend hands out widgets_values to the widgets by position, so the node's widget
    slots must be the schema's first widgets, and there must be one value per widget slot, plus one for each
    control_after_generate menu and upload button. A schema input added after the example was saved is
    fine when it comes after the example's inputs, because the frontend gives it its default."""
    spec = {**schema["input"].get("required", {}), **schema["input"].get("optional", {})}
    order = schema.get("input_order") or {k: list(v) for k, v in schema["input"].items()}
    known = [k for k in order.get("required", []) + order.get("optional", []) if k in spec]
    known += [k for k in spec if k not in known]

    def opts(name):
        return spec[name][1] if len(spec[name]) > 1 and isinstance(spec[name][1], dict) else {}

    def is_value(name):
        kind = spec[name][0]
        return (isinstance(kind, list) or kind in VALUE_TYPES) and not opts(name).get("forceInput")

    found, widgets, expected, last = [], [], 0, None
    for slot in node.get("inputs") or []:
        name = slot.get("name", "")
        base = name.split(".")[0]
        if name in FRONTEND_WIDGETS:
            continue
        if base not in spec:
            found.append(f"input {name!r} is not in the schema")
            continue
        if last and known.index(base) < known.index(last.split(".")[0]):
            found.append(f"input {name!r} comes after {last!r}, but the schema has it first")
        last = name
        if not slot.get("widget"):
            continue
        if name != base:
            expected += 1
        elif is_value(name):
            widgets.append(name)
            o = opts(name)
            upload = any(o.get(k) for k in ("image_upload", "video_upload", "audio_upload"))
            expected += 1 + bool(o.get("control_after_generate")) + upload
    first = [k for k in known if is_value(k)][:len(widgets)]
    if widgets != first:
        found.append(f"widgets {widgets} are not the schema's first widgets {first}, so the saved values would land on "
                     "the wrong widgets")
    values = node.get("widgets_values")
    if (isinstance(values, list) and len(values) != expected) or (values is None and expected):
        found.append(f"has {len(values or [])} widget values, but its widgets take {expected}")
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8188")
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--log")
    ap.add_argument("--pack-name", help="folder name under custom_nodes, if it differs from --pack-dir")
    args = ap.parse_args()
    url = args.url.rstrip("/")
    pack = Path(args.pack_dir).resolve()
    name = args.pack_name or pack.name
    cfg_path = Path(args.config)
    cfg = json.loads(cfg_path.read_text())
    fails, warns = [], []

    def fail(msg):
        fails.append(msg)
        print("FAIL:", msg, flush=True)

    if args.log and Path(args.log).exists():
        log = Path(args.log).read_text("utf8", "ignore")
        for line in log.splitlines():
            if "IMPORT FAILED" in line and name in line:
                fail(f"ComfyUI could not import the pack: {line.strip()}")
        m = re.search(r"Traceback \(most recent call last\):(?:.|\n)*?" + re.escape(name) + r"(?:.|\n)*?\n(\S[^\n]*Error[^\n]*)", log)
        if m:
            fail(f"a traceback in the server log mentions the pack: {m.group(1)}")

    _, body = get(url + "/object_info")
    info = json.loads(body)
    declared = set()
    for py in pack.rglob("*.py"):
        if "tests" in py.parts or ".github" in py.parts:
            continue
        declared |= set(re.findall(r"node_id\s*=\s*[\"']([\w.-]+)[\"']", py.read_text("utf8", "ignore")))
    declared |= set(cfg.get("nodes", []))
    missing = sorted(declared - set(info))
    print(f"{len(declared)} nodes declared in the pack, {len(declared) - len(missing)} registered")
    for t in missing:
        fail(f"node {t} is defined in the pack but ComfyUI did not register it")
    prefix = cfg.get("node_prefix")
    if prefix and not any(k.startswith(prefix) for k in info):
        fail(f"no registered node starts with {prefix}")

    external = set(cfg.get("external_nodes", []))
    ext_prefixes = tuple(cfg.get("external_prefixes", []))
    compared = 0

    def from_other_pack(t):
        return t in external or (ext_prefixes and t.startswith(ext_prefixes))

    folder = pack / cfg.get("examples_dir", "example_workflows")
    workflows = sorted(folder.glob("*.json"))
    _, body = get(url + "/api/workflow_templates")
    listed = Counter(json.loads(body).get(name, []))
    expected = Counter(wf.stem for wf in workflows)
    if not workflows:
        fail(f"No workflow templates found in {folder}")
    for template in expected - listed:
        fail(f"ComfyUI did not list {name}/{template} in the template browser")
    for template in listed - expected:
        fail(f"ComfyUI listed an extra or duplicate template for {name}: {template}")

    for wf in workflows:
        try:
            workflow = json.loads(wf.read_text(encoding="utf8"))
            types = node_types(workflow)
        except Exception as e:  # noqa: BLE001
            fail(f"{wf.name} is not readable JSON: {e}")
            continue
        gone = sorted(t for t in types if t not in info and t not in FRONTEND_ONLY)
        for t in gone:
            if from_other_pack(t):
                warns.append(f"{wf.name}: {t} comes from another pack, not checked")
            else:
                fail(f"{wf.name} uses node {t}, which this ComfyUI does not have (renamed or removed?)")
        checked = [n for n in all_nodes(workflow) if n.get("type") in info and not from_other_pack(n["type"])]
        for node in checked:
            for problem in schema_problems(node, info[node["type"]]):
                fail(f"{wf.name}: node {node.get('id')} ({node['type']}) {problem}")
        compared += len(checked)

    print(f"{compared} example nodes compared with their schemas")

    _, body = get(url + "/extensions")
    served = json.loads(body)
    web = cfg.get("web_dir")
    if web:
        local = sorted(p.relative_to(pack / web).as_posix() for p in (pack / web).rglob("*.js"))
        for rel in local:
            hits = [s for s in served if s.endswith("/" + rel) and f"/{name}/" in s]
            if not hits:
                fail(f"ComfyUI does not list the pack's script {web}/{rel} under /extensions")
                continue
            status, _ = get(url + hits[0])
            if status != 200:
                fail(f"{hits[0]} answered {status}")
        print(f"{len(local)} web script(s) served")

    for item in cfg.get("smoke_prompts", []):
        path = cfg_path.parent / item["file"]
        prompt = json.loads(path.read_text())
        client = str(uuid.uuid4())
        res = post(url + "/prompt", {"prompt": prompt, "client_id": client})
        if "prompt_id" not in res or res.get("node_errors"):
            fail(f"{path.name} was refused: {json.dumps(res)[:600]}")
            continue
        pid, deadline, entry = res["prompt_id"], time.time() + item.get("timeout", 300), None
        while time.time() < deadline:
            _, body = get(f"{url}/history/{pid}")
            entry = json.loads(body).get(pid)
            if entry and entry.get("status"):  # history gets the entry once the run has ended
                break
            time.sleep(1)
        else:
            fail(f"{path.name} did not finish within {item.get('timeout', 300)} s")
            continue
        status = entry["status"]
        if status.get("status_str") != "success":
            err = next((m[1] for m in status.get("messages", []) if m[0] == "execution_error"), {})
            fail(f"{path.name} failed in {err.get('node_type')}: {err.get('exception_message', '').strip()}")
            continue
        outputs = entry.get("outputs", {})
        expected = item.get("expect_text", [])  # node ids, or node id -> what its report has to say
        for nid in expected:
            text = outputs.get(str(nid), {}).get("text")
            if not text or not any(str(t).strip() for t in text):
                fail(f"{path.name}: node {nid} ({prompt[str(nid)]['class_type']}) returned no report text")
            elif isinstance(expected, dict) and not any(expected[nid] in str(t) for t in text):
                fail(f"{path.name}: node {nid} ({prompt[str(nid)]['class_type']}) reported {text}, not {expected[nid]!r}")
        print(f"{path.name} ran")

    for w in warns:
        print("note:", w)
    if fails:
        print(f"{len(fails)} problem(s)")
        sys.exit(1)
    print("Backend checks passed.")


if __name__ == "__main__":
    main()
