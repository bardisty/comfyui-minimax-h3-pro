"""Check a node pack's frontend scripts in a real browser against a running ComfyUI.

For each node layout (the classic canvas, and Nodes 2.0 where the frontend has it) this:
  1. opens ComfyUI in headless Chromium and waits for the pack's nodes to register
  2. checks the pack's extensions registered
  3. adds every pack node to a graph, checks the custom widgets compat.json lists, and hands each node a fake run
     report through onExecuted, the way ComfyUI does after a run, then checks the report shows on the node (except
     for the node types in report_widget.skip, which show their reports another way)
  4. opens every example workflow and checks none of the pack's nodes come up missing, and, with samples_key set,
     that each sample file the examples list under extra.<samples_key> is in ComfyUI's input folder afterwards. With
     notes_fit set, it also checks every note's text fits its box, at 100% zoom, since Nodes 2.0 spaces markdown
     more loosely than the classic canvas. Reopen included prompts as API JSON and check the writer controls and
     live guidance survive the import.
  5. runs the smoke prompts and the runnable examples through the frontend, and checks the real reports show. Each
     smoke run starts with ComfyUI's cache cleared (check_backend.py ran the same prompt), and every node its
     expect_text lists must report. With stage_event set, the run also starts by sending that event (the pack's live
     stage text) to the pack's nodes, which must show it, and each node's report must then replace it
  6. switches tabs while a simulated run is in progress and checks reports, interruptions and errors
  7. opens workflows whose models are in subfolders, chooses the local prompt writer with and without its model, and
     connects the outputs that older workflows use on Canvas & Timing
Any uncaught error from one of the pack's scripts fails the run.

usage: python check_frontend.py --url http://127.0.0.1:8188 --pack-dir PATH --config compat.json [--shots DIR]
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

from check_interactions import (check_canvas_setting, check_local_loader, check_model_subfolders, check_registration,
                                check_saved_provider, check_workflow_tabs)

MARK = "compat check: report line"
STAGE_MARK = "compat check: stage text"

# Each note at 100% zoom (the classic canvas hides note text when zoomed out), and how far its text overflows the
# box. A Markdown note's textarea is its hidden source editor, so only the rendered text counts there.
NOTE_FIT_JS = """async () => {
  const c = window.app.canvas, over = [];
  for (const n of window.app.rootGraph.nodes) {
    if (n.type !== 'MarkdownNote' && n.type !== 'Note') continue;
    c.ds.scale = 1; c.ds.offset = [40 - n.pos[0], 80 - n.pos[1]]; c.setDirty(true, true);
    // The editor mounts offscreen notes lazily. Retry only while there's no box to measure.
    let boxes = [];
    for (let attempt = 0; attempt < 8 && !boxes.length; attempt++) {
      await new Promise(r => setTimeout(r, attempt ? 100 : 300));
      const root = document.querySelector(`[data-node-id="${n.id}"]`) ?? n.widgets?.[0]?.element;
      boxes = root ? [root, ...root.querySelectorAll('*')].filter(e => getComputedStyle(e).overflowY !== 'visible'
        && e.clientHeight > 0 && (n.type === 'Note' || e.tagName !== 'TEXTAREA')) : [];
    }
    if (!boxes.length) { over.push([n.title || n.type, n.id, null]); continue; }
    const px = Math.max(...boxes.map(e => e.scrollHeight - e.clientHeight));
    if (px > 2) over.push([n.title || n.type, n.id, px]);
  }
  return over;
}"""


def post_json(url, data):
    req = urllib.request.Request(url, json.dumps(data).encode(), {"Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=30).read()


def history(url, pid):
    with urllib.request.urlopen(f"{url}/history/{pid}", timeout=30) as r:
        return json.loads(r.read()).get(pid)


class Run:
    def __init__(self, args, cfg):
        self.url = args.url.rstrip("/")
        self.pack = Path(args.pack_dir).resolve()
        self.name = args.pack_name or self.pack.name
        self.cfg = cfg
        self.fe = cfg.get("frontend", {})
        self.cfg_dir = Path(args.config).parent
        self.shots = Path(args.shots) if args.shots else None
        self.fails = []
        self.errors = []
        self.warnings = []  # (mode, text), shown when a report goes missing

    def fail(self, mode, msg):
        self.fails.append(f"[{mode}] {msg}")
        print(f"FAIL [{mode}]: {msg}", flush=True)

    def shot(self, page, name):
        if self.shots:
            self.shots.mkdir(parents=True, exist_ok=True)
            page.screenshot(path=str(self.shots / f"{name}.png"))

    def page_errors_from_pack(self, since):
        mine = []
        for mode, text in self.errors[since:]:
            if self.name in text or self.cfg.get("node_prefix", "\0") in text:
                mine.append(text)
        return mine

    def open(self, browser, mode):
        page = browser.new_page(viewport={"width": 1600, "height": 1000})

        # Keep each layout and popup preference local to the test page, including on failure.
        def browser_settings(route):
            if route.request.method != "GET":
                return route.continue_()
            response = route.fetch()
            settings = response.json()
            settings["Comfy.TutorialCompleted"] = True
            settings["Comfy.VueNodes.Enabled"] = mode == "nodes2"
            settings["Comfy.Notification.ShowVersionUpdates"] = False
            route.fulfill(response=response, json=settings)

        page.route("**/api/settings", browser_settings)
        page.on("pageerror", lambda e: self.errors.append((mode, f"page error: {e}\n{getattr(e, 'stack', '')}")))
        page.on("console", lambda m: m.type == "error" and self.errors.append(
            (mode, f"console error: {m.text} @ {m.location.get('url', '')}")))
        page.on("console", lambda m: m.type == "warning" and self.warnings.append(
            (mode, f"console warning: {m.text} @ {m.location.get('url', '')}")))
        page.goto(self.url + "/")
        first = self.nodes[0]
        page.wait_for_function(
            "(t) => window.app && window.LiteGraph && window.LiteGraph.registered_node_types && "
            "window.LiteGraph.registered_node_types[t] && window.app.rootGraph",
            arg=first, timeout=180_000)
        page.wait_for_timeout(1500)
        page.keyboard.press("Escape")
        if page.evaluate("app.ui.settings.getSettingValue('Comfy.VueNodes.Enabled')") != (mode == "nodes2"):
            self.fail(mode, "ComfyUI did not apply the requested node layout")
        # note which nodes the server's "executed" messages reach, to explain a missing report
        page.evaluate("""() => {
          window.__compat = { executed: {} };
          window.comfyAPI.api.api.addEventListener("executed", (e) => {
            const d = e.detail || {};
            window.__compat.executed[String(d.display_node ?? d.node)] = Object.keys(d.output || {});
          });
        }""")
        return page

    def check_extensions(self, page, mode):
        names = page.evaluate("() => (window.app.extensions || []).map(e => e.name)")
        for want in self.fe.get("extensions", []):
            if want not in names:
                self.fail(mode, f"extension {want} did not register")
        if "MiniMaxH3Pro.RunInfo" in names:
            check_registration(page)

    def check_nodes(self, page, mode):
        report = self.fe.get("report_widget") or {}
        result = page.evaluate(
            """async ({nodes, report, mark, created, onExec}) => {
              const raf = () => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
              const graph = window.app.rootGraph;
              graph.clear();
              const out = [];
              const textOf = (w) => {
                const v = w.value != null ? String(w.value) : "";
                const el = w.element;
                const t = el ? (el.querySelector?.("textarea")?.value ?? el.textContent ?? "") : "";
                return v + "\\n" + t;
              };
              let x = 0;
              for (const type of nodes) {
                const r = { type, problems: [] };
                out.push(r);
                let node;
                try {
                  node = window.LiteGraph.createNode(type);
                  if (!node) { r.problems.push("createNode returned nothing"); continue; }
                  node.pos = [x, 0]; x += 450;
                  graph.add(node);
                } catch (e) { r.problems.push("adding the node threw: " + (e?.stack || e)); continue; }
                await raf();
                for (const [input, wtype] of Object.entries(created[type] || {})) {
                  const w = node.widgets?.find(w => w.name === input);
                  if (!w) r.problems.push(`widget ${input} is missing`);
                  else if (wtype && w.type !== wtype) r.problems.push(`widget ${input} is ${w.type}, expected ${wtype}`);
                }
                if (report.prefix && type.startsWith(report.prefix) && !(report.skip || []).includes(type)) {
                  try {
                    node.onExecuted?.({ text: [mark, "WARNING: " + mark + " 2"] });
                  } catch (e) { r.problems.push("onExecuted threw with a text report: " + (e?.message || e)); }
                  await raf(); await raf();
                  const w = node.widgets?.find(w => w.name === report.widget);
                  if (!w) r.problems.push(`no ${report.widget} widget after a run report`);
                  else if (!textOf(w).includes(mark)) r.problems.push(`the ${report.widget} widget does not show the report text`);
                }
                for (const ex of onExec.filter(e => e.node === type)) {
                  try { node.onExecuted?.(ex.message); }
                  catch (e) { r.problems.push("onExecuted threw: " + (e?.message || e)); continue; }
                  await raf();
                  for (const [name, val] of Object.entries(ex.expect_widget_values || {})) {
                    const w = node.widgets?.find(w => w.name === name);
                    if (!w || w.value !== val) r.problems.push(`widget ${name} is ${w?.value}, expected ${val} after onExecuted`);
                  }
                }
              }
              return out;
            }""",
            {"nodes": self.nodes, "report": report, "mark": MARK,
             "created": self.fe.get("widgets_on_create", {}), "onExec": self.fe.get("on_executed", [])})
        for r in result:
            for p in r["problems"]:
                self.fail(mode, f"{r['type']}: {p}")
        print(f"[{mode}] {len(result)} nodes added and given a report")

    def in_input(self, name):
        query = urllib.parse.urlencode({"filename": name, "type": "input"})
        try:
            with urllib.request.urlopen(urllib.request.Request(f"{self.url}/view?{query}", method="HEAD"), timeout=30):
                return True
        except urllib.error.HTTPError:
            return False

    def check_examples_load(self, page, mode):
        samples = set()
        for wf in sorted((self.pack / self.cfg.get("examples_dir", "example_workflows")).glob("*.json")):
            data = json.loads(wf.read_text(encoding="utf-8"))
            for s in (data.get("extra") or {}).get(self.fe.get("samples_key", "\0")) or []:
                samples.add((wf.name, s["file"].rpartition("/")[2]))
            try:
                missing = page.evaluate(
                    """async ({data, name, nodes}) => {
                      await window.app.loadGraphData(data, true, true, name);
                      await new Promise(r => setTimeout(r, 300));
                      const reg = window.LiteGraph.registered_node_types;
                      return window.app.rootGraph.nodes.filter(n => nodes.includes(n.type) && !reg[n.type]).map(n => n.type);
                    }""", {"data": data, "name": wf.stem, "nodes": self.nodes})
            except Exception as e:  # noqa: BLE001
                self.fail(mode, f"{wf.name} did not open: {e}")
                continue
            page.keyboard.press("Escape")
            for t in sorted(set(missing)):
                self.fail(mode, f"{wf.name} opens with {t} missing")
            if self.fe.get("notes_fit"):
                for title, node_id, px in page.evaluate(NOTE_FIT_JS):
                    self.fail(mode, f"{wf.name}: note {title!r} (node {node_id}) " +
                              ("could not be measured" if px is None else f"overflows its box by {px} px; make it taller"))
            if wf.name in ("01_animate_an_old_photo.json", "02_keep_faces_through_a_cut.json", "03_make_a_scene_from_text.json",
                           "04_fill_the_gap_between_frames.json", "05_make_a_photo_speak.json",
                           "06_hires_pass_on_a_video.json", "07_new_character_long_shot.json",
                           "08_make_a_film_shot_from_text.json", "11_change_the_world_around_a_shot.json"):
                self.check_included_prompt(page, mode, wf)
            elif wf.name == "12_santa_swap_and_film_composite.json":
                self.check_film_prompts(page, mode, wf)
            else:
                continue
            self.check_api_import(page, mode, wf)
        placed = 0
        for example, name in sorted(samples):
            if self.in_input(name):
                placed += 1
            else:
                self.fail(mode, f"{example} opened, but its sample {name} is not in ComfyUI's input folder")
        print(f"[{mode}] example workflows opened" + (f", {placed} of {len(samples)} samples in place" if samples else ""))

    def check_api_import(self, page, mode, wf):
        """Reopen the CPU test graph as API JSON, which carries no example properties or widget layout."""
        problem = page.evaluate("""async example => {
          const app = window.app;
          const included = "included example prompt";
          const { output } = await app.graphToPrompt();
          const ids = Object.keys(output).filter(id => output[id].inputs.provider === included);
          if (ids.length !== (["08", "12"].includes(example) ? 2 : 1)) return "missing writer in API export";
          // API JSON has no original example ID to fall back on when an idea was edited before export.
          const inputs = output[ids[0]].inputs;
          const { idea, example_video } = inputs;
          if (example === "03") inputs.idea = "A lighthouse in a storm.";
          if (example === "06") delete inputs.example_video;
          await app.loadApiJson(output, "api-" + example);
          for (const id of ids) {
            const node = app.rootGraph.getNodeById(id);
            const widget = name => node.widgets.find(w => w.name === name);
            const provider = widget("provider");
            const hint = () => widget("preview_text")?.value ?? "";
            const set = (w, value) => { w.value = value; w.callback?.(value); };
            if (example === "03") {
              if (node._h3proStatus !== "warn" || !hint().includes("inputs have changed"))
                return "no warning for an edited idea";
              set(widget("idea"), idea);
            } else if (example === "06") {
              if (node._h3proStatus !== "warn" || !hint().includes("example_video"))
                return "disconnected video misidentified as Example 03";
              const [source, slot] = example_video;
              app.rootGraph.getNodeById(source).connect(slot, node, node.findInputSlot("example_video"));
            } else if (example === "05") {
              // Up to ComfyUI 0.47, the frontend rounds the imported 6.45 s to 6.5, which no longer fits the prompt.
              const length = Object.keys(output).find(id => output[id].class_type === "PrimitiveFloat");
              const control = app.rootGraph.getNodeById(length).widgets.find(w => w.name === "value");
              if (control.value !== output[length].inputs.value) {
                if (node._h3proStatus !== "warn" || !hint().includes("inputs have changed"))
                  return "no warning for a rounded length";
                set(control, output[length].inputs.value);
              }
            }
            if (node.properties.h3pro_example !== example || !hint().includes("Ready to render"))
              return "missing example guidance on " + id;
            if (provider.value !== included || !provider.options.values.includes(included))
              return "missing included option on " + id;
            if (widget("seed").value !== output[id].inputs.seed || !widget("seed").hidden
                || !widget("control_after_generate").hidden) return "incorrect seed controls on " + id;
            const field = widget("music") ?? widget("soundtrack") ?? widget("aspect_ratio");
            const original = field.value;
            set(field, field.name === "aspect_ratio" ? "1:1" : "Piano");
            if (node._h3proStatus !== "warn" || !hint().includes("inputs have changed"))
              return "no warning after editing " + id;
            if (example === "12" && field.name === "soundtrack" && !hint().includes("05 and 11"))
              return "missing two-writer instructions";
            set(field, original);
            if (node._h3proStatus !== "ok" || !hint().includes("Ready to render"))
              return "no ready message after restoring " + id;
          }
        }""", wf.stem.split("_")[0])
        if problem:
            self.fail(mode, f"{wf.name}: API import: {problem}")
        elif wf.name.startswith("03_"):
            check_saved_provider(page)

    def check_included_prompt(self, page, mode, wf):
        """Check prompt controls and run previews that don't need model weights on CPU."""
        problem = page.evaluate("""async () => {
          const graph = window.app.rootGraph;
          const find = type => graph.nodes.find(n => n.type === type);
          const remake = find("MiniMaxH3ProRemakePrompt");
          const writer = remake ?? find("MiniMaxH3ProContextIR");
          const widget = (n, name) => n.widgets.find(w => w.name === name);
          const included = "included example prompt";
          const fresh = window.LiteGraph.createNode(writer.type);
          if (widget(fresh, "provider").options.values.includes(included)) return "ordinary nodes offer the sample";
          const report = () => widget(writer, "preview_text")?.value ?? "";
          if (!report().includes("Ready to render")) return "no ready message on the prompt writer";
          const canvas = find("MiniMaxH3ProCanvas");
          const length = canvas?.getInputNode(canvas.findInputSlot("seconds"));
          const trim = find("TrimAudioDuration");
          const video = find("LoadVideo");
          const still = find("MiniMaxH3ProImagePrompt");
          const portraits = graph.nodes.filter(n => n.type === "MiniMaxH3ProGenerateReferences");
          const edits = [[widget(writer, "idea"), "She waves."], [widget(writer, remake ? "soundtrack" : "music"), "Piano"]];
          if (still || ["01", "03"].includes(writer.properties.h3pro_example)) {
            // Check the notice only. Restore the included provider before any prompt is queued.
            const target = still ?? writer;
            const notice = () => widget(target, "preview_text").value;
            const set = (w, value) => { w.value = value; w.callback?.(value); };
            const control = window.LiteGraph.createNode("PrimitiveBoolean");
            const upstream = window.LiteGraph.createNode("PrimitiveBoolean");
            graph.add(control);
            graph.add(upstream);
            set(widget(upstream, "value"), true);
            set(widget(target, "provider"), "claude");
            for (const name of still ? ["enhance"] : ["enhance", "enabled"]) {
              const local = widget(target, name);
              const off = name === "enhance" ? "No API call" : "Writing is off";
              set(local, false);
              if (!notice().includes(off)) return "incorrect notice with " + name + " off";
              set(widget(control, "value"), true);
              control.connect(0, target, target.findInputSlot(name));
              if (!notice().includes("API credit")) return "missing Claude notice for linked " + name;
              set(widget(control, "value"), false);
              if (!notice().includes(off)) return "stale notice after toggling linked " + name;
              upstream.connect(0, control, control.findInputSlot("value"));
              if (!notice().includes("API credit")) return "misleading notice for computed " + name;
              control.disconnectInput(control.findInputSlot("value"));
              if (!notice().includes(off)) return "stale notice after restoring the Boolean for " + name;
              set(widget(control, "value"), true);
              if (!notice().includes("API credit")) return "missing Claude notice after toggling " + name;
              target.disconnectInput(target.findInputSlot(name));
              if (!notice().includes(off)) return "stale notice after disconnecting " + name;
              set(local, true);
            }
            graph.remove(control);
            graph.remove(upstream);
            set(widget(target, "provider"), included);
          }
          if (portraits.length) {
            const render = widget(writer.getInputNode(writer.findInputSlot("enabled")), "value");
            render.value = false;
            render.callback?.(false);
            if (!report().includes("Reference views only")) return "missing reference-only notice";
            render.value = true;
            render.callback?.(true);
            for (const person of portraits) {
              const seed = widget(person, "seed");
              seed.value++;
              seed.callback?.(seed.value);
              if (!report().includes("Ready to render")) return "new portrait seed invalidated the sample";
              edits.push([widget(person, "subject"), "A sailor"], [widget(person, "view_2"), "off"],
                         [widget(person, "extra"), "A new hat"], [widget(person, "enabled"), false]);
            }
            edits.push([widget(writer, "reference_notes"), "Reversed."]);
          }
          if (remake) {
            const frame = widget(find("PrimitiveInt"), "value");
            const task = widget(writer, "task");
            edits.push([widget(video, "file"), "knight_turbo.mp4"], [frame, frame.value + 1],
                       [task, task.options.values.find(v => v !== task.value)],
                       [widget(find("PrimitiveStringMultiline"), "value"), "A sailor."], [widget(writer, "chunk_frames"), 107]);
            const render = widget(find("PrimitiveBoolean"), "value");
            render.value = false;
            render.callback?.(false);
            if (!report().includes("Repaint only")) return "missing repaint-only notice";
            render.value = true;
            render.callback?.(true);
            // The CPU job has no H3-Image weights. Stand in for the repaint with the selected frame.
            // Keep the actual video, reference control, edit text, pins and prompt preview in the test.
            find("ImageFromBatch").connect(0, writer, writer.findInputSlot("ref_1"));
            for (const n of graph.nodes) {
              if (n.type === "PreviewImage" && n.getInputNode(0)?.type === "VAEDecode") n.mode = 2;
            }
          } else if (video) {
            const converter = find("MiniMaxH3ProVideoTo24");
            const file = converter.findInputSlot("video");
            converter.disconnectInput(file);
            if (report().includes("Ready to render")) return "no notice after disconnecting the clip from Video to 24 fps";
            video.connect(0, converter, file);
            if (!report().includes("Ready to render")) return "no ready message after reconnecting the clip";
            for (const [target, name] of [[writer, "example_video"], [find("GetVideoComponents"), "video"]]) {
              const slot = target.findInputSlot(name);
              target.disconnectInput(slot);
              if (!report().includes("example_video")) return "missing notice after disconnecting " + name;
              converter.connect(0, target, slot);
              if (!report().includes("Ready to render")) return "no ready message after reconnecting " + name;
            }
            edits.push([widget(video, "file"), "dancer_1949.mp4"], [widget(length, "expression"), "a / 12"]);
          } else {
            edits.push([length ? widget(length, "value") : widget(canvas, "seconds"), 8]);
          }
          if (still) {
            const freshStill = window.LiteGraph.createNode(still.type);
            if (widget(freshStill, "provider").options.values.includes(included)) return "ordinary caption nodes offer the sample";
            if (!widget(still, "preview_text")?.value.includes("Ready to render")) return "missing caption notice";
            edits.push([widget(still, "idea"), "A lighthouse."], [widget(still, "aspect_ratio"), "1:1"],
                       [widget(still, "provider"), "claude"], [widget(still, "enhance"), false]);
            // Keep both writers and previews. Stand in for the approved still on CPU without the external packs.
            for (const n of [...graph.nodes]) {
              if (![still, canvas, writer].includes(n) && n.type !== "PreviewAny") graph.remove(n);
            }
            const frame = window.LiteGraph.createNode("EmptyImage");
            graph.add(frame);
            widget(frame, "width").value = 1344;
            widget(frame, "height").value = 768;
            frame.connect(0, canvas, canvas.findInputSlot("first_frame"));
          }
          if (trim) {
            const duration = widget(length, "value");
            if (duration.value !== 6.45 || duration.options.precision < 2) return "incorrect audio length display";
            // A shorter recording can still snap to the same 158 video frames.
            edits.push([widget(trim, "start_index"), 0], [duration, 6.4], [widget(writer, "dialogue"), "Hello!"]);
          }
          const images = graph.nodes.filter(n => n.type === "LoadImage").map(n => widget(n, "image"));
          if (images.length === 2) edits.push([images[0], images[1].value], [images[1], images[0].value]);
          for (const [w, edit] of edits) {
            const original = w.value;
            w.value = edit;
            w.callback?.(edit);
            if (!report().includes("inputs have changed")) return "no warning after editing " + w.name;
            w.value = original;
            w.callback?.(original);
            if (!report().includes("Ready to render")) return "no ready message after restoring " + w.name;
          }
          for (const n of graph.nodes) if (n.type === "SaveVideo") n.mode = 2;
          const size = video && find("MiniMaxH3ProHiResSize");
          if (size) {
            // Only the muted video needs the hi-res size. Give it a preview so that it runs here, too.
            const preview = window.LiteGraph.createNode("PreviewAny");
            graph.add(preview);
            size.connect(0, preview, 0);
          }
          const { output } = await window.app.graphToPrompt();
          if (output[writer.id]?.inputs.provider !== included || (still && output[still.id]?.inputs.provider !== included)
              || Object.values(output).some(n => n.class_type === "SaveVideo"))
            return "could not isolate the included prompt and previews";
          if (portraits.length) {
            const inputs = output[writer.id].inputs;
            for (const [i, person] of portraits.entries()) {
              for (const view of [0, 1]) {
                const link = inputs["character_refs.picture_" + (2 + 2 * i + view)];
                if (link?.[0] !== String(person.id) || link[1] !== view) return "incorrect portrait order";
              }
            }
          }
          return null;
        }""")
        if problem:
            self.fail(mode, f"{wf.name}: {problem}")
            return
        if wf.name.startswith("02_"):
            # The included prompt checks the actual H3-Image connections. CPU tests cover
            # execution with stand-in tensors and the queued graph in test_example_prompt.py.
            return
        entry = self.queue_current(page, mode, wf.name, 120)
        if entry:
            number = wf.stem.split("_")[0]
            original = "03" if number == "06" else number
            expected = (self.pack / f"minimax_h3_pro/example_{original}.txt").read_text(encoding="utf-8").strip()
            texts = [s for output in entry["outputs"].values() for s in output.get("text", [])]
            if number == "04":
                # Context-IR adds the two-frame timing line when it assembles the Paris prompt.
                texts = [s.partition("\n\n")[2] for s in texts if "Picture 2 (from Shot 1)" in s.split("\n", 1)[0]]
            if expected not in texts:
                self.fail(mode, f"{wf.name}: the prompt preview did not return the included text")
            if number == "05" and not any(out.get("audio") for out in entry["outputs"].values()):
                self.fail(mode, f"{wf.name}: the trimmed recording did not reach the audio preview")
            if number == "06" and not (any("1344x768, 124 frames" in s for s in texts)
                                       and any("2016x1152, 1.5x" in s for s in texts)):
                self.fail(mode, f"{wf.name}: the saved clip did not set the expected duration and hi-res size")
            if number in ("07", "11") and not any(out.get("images") for out in entry["outputs"].values()):
                self.fail(mode, f"{wf.name}: the original frame did not reach the image preview")
            if number == "08":
                caption = (self.pack / "minimax_h3_pro/example_08_caption.txt").read_text(encoding="utf-8").strip()
                if caption not in texts:
                    self.fail(mode, f"{wf.name}: the keyframe caption did not reach its preview")

    def check_film_prompts(self, page, mode, wf):
        """Run both writers from one sentence without FilmComp, KJNodes or model weights."""
        problem = page.evaluate("""async () => {
          const graph = window.app.rootGraph;
          const get = id => graph.getNodeById(id);
          const widget = (id, name) => get(id).widgets.find(w => w.name === name);
          if (!window.LiteGraph.registered_node_types.GetNode) {
            for (const id of [611, 613]) {
              if (!widget(id, "preview_text")?.value.includes("Install KJNodes") || get(id)._h3proStatus !== "warn")
                return "missing KJNodes warning on " + id;
            }
          }
          // Keep the workflow's formatters and previews. Replace Set/Get pairs with direct links,
          // and use the selected frame for the repaint and its head crop.
          const keep = [3, 5, 43, 99, 600, 602, 603, 604, 611, 612, 613, 878, 953, 954, 956];
          for (const n of [...graph.nodes]) if (!keep.includes(Number(n.id))) graph.remove(n);
          const clip = window.LiteGraph.createNode("GetVideoComponents");
          graph.add(clip);
          get(3).connect(0, clip, 0);
          const wire = (from, to, name, slot=0) => from.connect(slot, get(to), get(to).findInputSlot(name));
          wire(clip, 5, "image");
          wire(get(99), 5, "batch_index");
          wire(get(99), 603, "values.a");
          for (const id of [602, 604]) wire(get(600), id, "values.a");
          wire(get(600), 611, "idea");
          wire(clip, 611, "source");
          wire(clip, 611, "fps", 2);
          wire(get(5), 611, "ref_1");
          wire(get(3), 611, "example_video");
          wire(get(602), 611, "example_edit");
          wire(get(5), 613, "first_frame");
          wire(get(5), 613, "character_refs.picture_2");
          wire(get(611), 613, "example_swap");
          wire(get(43), 953, "switch");
          for (const [name, value] of [["width", 512], ["height", 512], ["length", 294]]) {
            const control = window.LiteGraph.createNode("PrimitiveInt");
            graph.add(control);
            widget(control.id, "value").value = value;
            wire(control, 613, name);
          }
          const both = text => [611, 613].every(id => widget(id, "preview_text")?.value.includes(text));
          for (const [id, key, value] of [[600, "value", "A sailor."], [99, "value", 73], [602, "f_string", "Edit {a}."]]) {
            const w = widget(id, key), original = w.value;
            w.value = value;
            w.callback?.(value);
            if (!both("inputs have changed")) return "no warning on both writers for " + id;
            w.value = original;
            w.callback?.(original);
            if (!both("Ready to render")) return "missing ready message after restoring " + id;
          }
          const { output } = await window.app.graphToPrompt();
          if (![611, 613].every(id => output[id]?.inputs.provider === "included example prompt"))
            return "one or both included prompts missing";
          return null;
        }""")
        if problem:
            self.fail(mode, f"{wf.name}: {problem}")
            return
        entry = self.queue_current(page, mode, wf.name, 120)
        if entry:
            for node, name in (("612", "12"), ("878", "12_face")):
                expected = (self.pack / f"minimax_h3_pro/example_{name}.txt").read_text(encoding="utf-8").strip()
                if expected not in entry["outputs"].get(node, {}).get("text", []):
                    self.fail(mode, f"{wf.name}: preview {node} did not return its included prompt")

    def queue_current(self, page, mode, label, timeout):
        res = page.evaluate(
            """async () => {
              // Queue the way the Run button does, so the frontend ties the job to the open workflow
              // (it ignores results for jobs it can't tie to the open workflow). The api call is
              // wrapped only to read the job id from the server's answer.
              const api = window.comfyAPI.api.api;
              const original = api.queuePrompt;
              let answer = null, thrown = null;
              api.queuePrompt = async function (...args) {
                try { answer = await original.apply(this, args); return answer; }
                catch (e) { thrown = e; throw e; }
              };
              try { await window.app.queuePrompt(0, 1); }
              catch (e) { thrown = thrown || e; }
              finally { api.queuePrompt = original; }
              if (thrown) return { id: null, errors: String(thrown?.message || thrown) + " " + JSON.stringify(thrown?.response ?? "") };
              return { id: answer?.prompt_id ?? null, errors: answer?.node_errors ?? (answer ? null : "the frontend did not queue the graph") };
            }""")
        if not res.get("id") or (res.get("errors") and res["errors"] != {}):
            self.fail(mode, f"{label} was refused: {json.dumps(res['errors'])[:600]}")
            return None
        deadline = time.time() + timeout
        while time.time() < deadline:
            entry = history(self.url, res["id"])
            if entry and entry.get("status"):
                break
            time.sleep(1)
        else:
            self.fail(mode, f"{label} did not finish within {timeout} s")
            return None
        if entry["status"].get("status_str") != "success":
            err = next((m[1] for m in entry["status"].get("messages", []) if m[0] == "execution_error"), {})
            self.fail(mode, f"{label} failed in {err.get('node_type')}: {str(err.get('exception_message', '')).strip()}")
            return None
        page.wait_for_timeout(1000)  # let the executed messages reach the nodes
        return entry

    def arm_stage(self, page):
        """as the next run starts, send the pack's stage event to each of its nodes, the way a long node does"""
        if not self.fe.get("stage_event"):
            return
        page.evaluate(
            """({event, nodes, mark, widget}) => {
              const api = window.comfyAPI.api.api;
              window.__compatStage = {};  // node id -> whether its box showed the stage it was sent
              const start = (e) => {
                api.removeEventListener('execution_start', start);
                const graph = window.app.rootGraph;
                for (const node of graph.nodes) {
                  if (!nodes.includes(node.type)) continue;
                  api.dispatchCustomEvent(event, {node: String(node.id), text: mark, prompt_id: e.detail?.prompt_id, workflow_id: graph.id});
                  window.__compatStage[String(node.id)] = String(node.widgets?.find(w => w.name === widget)?.value ?? '').includes(mark);
                }
              };
              api.addEventListener('execution_start', start);
            }""", {"event": self.fe["stage_event"], "nodes": self.nodes, "mark": STAGE_MARK,
                   "widget": (self.fe.get("report_widget") or {}).get("widget", "preview_text")})

    def check_reports_after_run(self, page, mode, label, entry, expect=()):
        report = dict(self.fe.get("report_widget") or {})
        if not report.get("prefix"):
            return
        report["nodes"] = self.nodes
        if self.fe.get("stage_event"):
            report["stageMark"] = STAGE_MARK
        texty = [nid for nid, o in entry.get("outputs", {}).items() if o.get("text")]
        # a node served from ComfyUI's cache sends no report, and a check of no nodes would pass
        for nid in expect:
            if str(nid) not in texty:
                self.fail(mode, f"{label}: node {nid} returned no report text, so its report couldn't be checked")
        problems = page.evaluate(
            """({ids, report}) => {
              const out = [];
              for (const id of ids) {
                const node = window.app.rootGraph.getNodeById(isNaN(+id) ? id : +id);
                if (!node || !report.nodes.includes(node.type) || (report.skip || []).includes(node.type)) continue;
                const w = node.widgets?.find(w => w.name === report.widget);
                if (!w) { out.push(`${node.type} (#${id}) shows no ${report.widget} after the run`); continue; }
                const v = (w.value != null ? String(w.value) : "") + (w.element?.textContent ?? "") + (w.element?.querySelector?.("textarea")?.value ?? "");
                if (!v.trim()) out.push(`${node.type} (#${id}) has an empty ${report.widget} after the run`);
                else if (report.stageMark && v.includes(report.stageMark)) out.push(`${node.type} (#${id}) still shows its stage text after its report`);
                if (report.stageMark && window.__compatStage?.[String(id)] !== true) out.push(`${node.type} (#${id}) never showed the stage text it was sent`);
              }
              return out;
            }""", {"ids": texty, "report": report})
        for p in problems:
            self.fail(mode, f"{label}: {p}")
        if problems:
            self.explain_missing_reports(page, mode, entry, report)

    def explain_missing_reports(self, page, mode, entry, report):
        """Print what the page got for each node, and what happens when its onExecuted is called by hand
        with the run's own output, so a missing report points at the message, the frontend or the script."""
        info = page.evaluate(
            """({outputs, report}) => {
              const out = [];
              for (const [id, output] of Object.entries(outputs)) {
                const node = window.app.rootGraph.getNodeById(isNaN(+id) ? id : +id);
                if (!node || !report.nodes.includes(node.type) || (report.skip || []).includes(node.type)) continue;
                const seen = window.__compat?.executed?.[id];
                let manual;
                try {
                  node.onExecuted?.(output);
                  manual = node.widgets?.some(w => w.name === report.widget) ? "report appears" : "still no report";
                } catch (e) { manual = "throws " + String(e?.stack || e).slice(0, 500); }
                out.push(`#${id} ${node.type}: executed message ${seen ? "arrived with " + seen.join(",") : "never arrived"}; onExecuted by hand: ${manual}`);
              }
              return out;
            }""", {"outputs": entry.get("outputs", {}), "report": report})
        for line in info:
            print(f"  [{mode}] {line}")
        for m, text in self.warnings:
            if m == mode and (self.name in text or "Unhandled" in text or "executed" in text):
                print(f"  [{mode}] {text[:500]}")

    def run_graphs(self, page, mode):
        if self.fe.get("run_smoke_prompts"):
            for item in self.cfg.get("smoke_prompts", []):
                prompt = json.loads((self.cfg_dir / item["file"]).read_text(encoding="utf-8"))
                page.evaluate("async ({p, n}) => { await window.app.loadApiJson(p, n); }", {"p": prompt, "n": item["file"]})
                page.keyboard.press("Escape")
                # check_backend.py (and the other canvas's pass) ran this prompt already; a cached run reports nothing
                post_json(self.url + "/free", {"free_memory": True})
                time.sleep(1)
                self.arm_stage(page)
                entry = self.queue_current(page, mode, item["file"], item.get("timeout", 300))
                if entry:
                    self.check_reports_after_run(page, mode, item["file"], entry, item.get("expect_text", []))
                    self.shot(page, f"{mode}-{Path(item['file']).stem}")
                    print(f"[{mode}] {item['file']} ran through the frontend")
        for name in self.fe.get("run_examples", []):
            wf = self.pack / self.cfg.get("examples_dir", "example_workflows") / name
            page.evaluate("async ({d, n}) => { await window.app.loadGraphData(d, true, true, n); }",
                          {"d": json.loads(wf.read_text(encoding="utf-8")), "n": wf.stem})
            page.keyboard.press("Escape")
            entry = self.queue_current(page, mode, name, 600)
            if entry:
                self.check_reports_after_run(page, mode, name, entry)
                self.shot(page, f"{mode}-{wf.stem}")
                print(f"[{mode}] {name} ran")

    def check_progress(self, page, mode):
        if self.fe.get("stage_event"):
            check_workflow_tabs(page, self.fe["stage_event"])
            print(f"[{mode}] workflow tabs, interruption and failure reports passed")

    def check_models(self, page, mode):
        if "MiniMaxH3Pro.Models" not in self.fe.get("extensions", []):
            return
        check_model_subfolders(page)
        example = self.pack / self.cfg.get("examples_dir", "example_workflows") / "03_make_a_scene_from_text.json"
        check_local_loader(page, json.loads(example.read_text(encoding="utf-8")))
        check_canvas_setting(page)
        print(f"[{mode}] models in subfolders, the local writer's loader and Canvas & Timing's older setting passed")

    def main(self):
        with urllib.request.urlopen(self.url + "/object_info", timeout=60) as r:
            info = json.loads(r.read())
        prefix = self.cfg["node_prefix"]
        self.nodes = sorted(k for k, v in info.items()
                            if k.startswith(prefix) and v.get("python_module") == f"custom_nodes.{self.name}")
        if not self.nodes:
            sys.exit(f"no {prefix} nodes are registered; run check_backend.py first")
        modes = self.fe.get("modes", ["classic", "nodes2"])
        with sync_playwright() as p:
            browser = p.chromium.launch()
            for mode in modes:
                since = len(self.errors)
                try:
                    page = self.open(browser, mode)
                except Exception as e:  # noqa: BLE001
                    self.fail(mode, f"ComfyUI did not finish loading in the browser: {e}")
                    continue
                for step in (self.check_extensions, self.check_nodes, self.check_examples_load,
                             self.run_graphs, self.check_progress, self.check_models):
                    try:
                        step(page, mode)
                    except Exception as e:  # noqa: BLE001
                        self.fail(mode, f"{step.__name__} stopped: {e}")
                        self.shot(page, f"{mode}-{step.__name__}-error")
                for text in self.page_errors_from_pack(since):
                    self.fail(mode, text[:800])
                page.close()
            browser.close()
        others = [t for _, t in self.errors if t not in " ".join(self.fails)]
        if others:
            print(f"{len(others)} other console error(s) from the page (not failing the run):")
            for t in others[:20]:
                print("  ", t[:300])
        if self.fails:
            print(f"{len(self.fails)} problem(s)")
            sys.exit(1)
        print("Frontend checks passed.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8188")
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--shots")
    ap.add_argument("--pack-name", help="folder name under custom_nodes, if it differs from --pack-dir")
    a = ap.parse_args()
    Run(a, json.loads(Path(a.config).read_text(encoding="utf-8"))).main()
