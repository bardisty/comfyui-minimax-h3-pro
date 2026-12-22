"""Exercise the editor's node hooks, saved widgets and workflow tabs without a model or API call."""

import uuid


def check_registration(page):
    # This real KJNodes type shares our prefix. Test the hook even on a bare CI install.
    page.evaluate("""async () => {
      const ext = app.extensions.find(e => e.name === "MiniMaxH3Pro.RunInfo");
      class PromptWeight { onExecuted() {} }
      const original = PromptWeight.prototype.onExecuted;
      await ext.beforeRegisterNodeDef(PromptWeight, {
        name: "MiniMaxH3PromptWeight", category: "KJNodes/experimental"
      });
      if (PromptWeight.prototype.onExecuted !== original ||
          Object.getOwnPropertyNames(PromptWeight.prototype).length !== 2)
        throw Error("RunInfo modified KJNodes' MiniMaxH3PromptWeight");
    }""")


def check_saved_provider(page):
    """Save and reopen the Example 03 graph after its API import. Never queue the selected writer."""
    page.evaluate("""async () => {
      const included = "included example prompt";
      const widget = name => app.rootGraph.nodes.find(n => n.type === "MiniMaxH3ProContextIR")
        .widgets.find(w => w.name === name);
      for (const provider of ["claude", "local LLM (llm input)", included]) {
        const combo = widget("provider");
        combo.value = provider;
        combo.callback?.(provider);
        const {workflow} = await app.graphToPrompt();
        await app.loadGraphData(structuredClone(workflow), true, true, "saved-" + provider.split(" ")[0]);
        if (widget("provider").value !== provider || !widget("provider").options.values.includes(included))
          throw Error("Provider or included option lost after reopening " + provider);
        if (!!widget("seed").hidden !== (provider === included))
          throw Error("Incorrect seed visibility after reopening " + provider);
        const hint = widget("preview_text").value;
        if (hint.includes("API credit") !== (provider === "claude") ||
            hint.includes("Ready to render") !== (provider === included))
          throw Error("Stale notice after reopening " + provider + ": " + hint);
      }
    }""")


def check_workflow_tabs(page, event):
    """Use real tabs and synthetic server events so no long-running job is needed."""
    def open_tab(name):
        return page.evaluate("""async name => {
          await app.loadGraphData({id: crypto.randomUUID(), nodes: [], links: [], groups: [], version: 0.4},
                                  true, true, name);
          const node = LiteGraph.createNode("MiniMaxH3ProCanvas");
          app.rootGraph.add(node);
          return {workflow_id: app.rootGraph.id, node: String(node.id), prompt_id: crypto.randomUUID()};
        }""", name)

    def send(kind, tab, **fields):
        page.evaluate("([kind, data]) => window.comfyAPI.api.api.dispatchCustomEvent(kind, data)",
                      [kind, {**tab, **fields}])

    def expect(tab, text, status):
        actual = page.evaluate("""node => {
          const n = app.rootGraph.getNodeById(node);
          return [app.rootGraph.id, n.widgets.find(w => w.name === "preview_text")?.value, n._h3proStatus];
        }""", tab["node"])
        assert actual == [tab["workflow_id"], text, status], (text, actual)

    frontend = page.evaluate("window.__COMFYUI_FRONTEND_VERSION__.split('.').map(Number)")
    name = "stage-" + uuid.uuid4().hex[:6]
    first = open_tab(name)
    send(event, first, text="Rendering A")
    expect(first, "Rendering A", None)
    second = open_tab("other-" + uuid.uuid4().hex[:6])
    assert first["node"] == second["node"] and first["workflow_id"] != second["workflow_id"]
    send(event, second, text="Rendering B")
    send(event, first, text="Finishing A")
    send("executed", first, output={"text": ["Report A"]})
    send("execution_success", first)
    if frontend < [1, 59, 15]:
        # Up to ComfyUI 0.46, the frontend gives a background tab's report to the open tab's node with the same id, on
        # stock nodes too. B's next stage has to replace it.
        expect(second, "Report A", "ok")
        send(event, second, text="Rendering B")
    expect(second, "Rendering B", None)
    send("execution_interrupted", second, executed=[])
    expect(second, "Run stopped.\nLast stage: Rendering B", "warn")

    page.get_by_test_id("workflow-tab").filter(has_text=name).click(timeout=5000)
    page.wait_for_function("id => window.app.rootGraph.id === id", arg=first["workflow_id"], timeout=5000)
    page.evaluate("() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))")
    if frontend < [1, 61]:
        # Up to ComfyUI 0.47, opening a tab again builds its nodes anew, and a finished report isn't put back.
        expect(first, None, None)
    else:
        expect(first, "Report A", "ok")
    retry = dict(first, prompt_id=str(uuid.uuid4()))
    send(event, retry, text="Retrying A")

    def fail(tab, reason):
        send("execution_error", tab, node_id=tab["node"], node_type="MiniMaxH3ProCanvas", exception_message=reason,
             exception_type="ValueError", traceback=[], executed=[])

    fail(retry, "Test failure\n")
    expect(retry, "Run failed.\nTest failure\nLast stage: Retrying A", "error")
    # the first stage says nothing the reason doesn't, and a node that has no stages says why it failed, too
    retry = dict(first, prompt_id=str(uuid.uuid4()))
    send(event, retry, text="starting")
    fail(retry, "No models")
    expect(retry, "Run failed.\nNo models", "error")
    retry = dict(first, prompt_id=str(uuid.uuid4()))
    fail(retry, "No stages")
    expect(retry, "Run failed.\nNo stages", "error")
    fail(second, "In the other tab")
    expect(retry, "Run failed.\nNo stages", "error")
    page.keyboard.press("Escape")


def check_model_subfolders(page):
    """A model kept in a subfolder is selected as its workflow opens; anything unclear stays as it was saved."""
    problem = page.evaluate("""async () => {
      const spec = LiteGraph.registered_node_types.UNETLoader.nodeData.input.required.unet_name;
      const list = Array.isArray(spec[0]) ? spec[0] : spec[1].options;
      const original = [...list];
      list.splice(0, list.length, "h3/kept.safetensors", "a/twice.safetensors", "b/twice.safetensors", "root.safetensors");
      const cases = [["kept.safetensors", "h3/kept.safetensors"], ["other\\\\kept.safetensors", "h3/kept.safetensors"],
        ["twice.safetensors", "twice.safetensors"], ["root.safetensors", "root.safetensors"],
        ["old/root.safetensors", "root.safetensors"], ["gone.safetensors", "gone.safetensors"]];
      const loader = (name, i) => ({id: i + 1, type: "UNETLoader", pos: [0, i * 120], size: [300, 82], flags: {}, order: i,
        mode: 0, inputs: [], outputs: [{name: "MODEL", type: "MODEL", links: null}], properties: {},
        widgets_values: [name, "default"]});
      const canvas = {id: 99, type: "MiniMaxH3ProCanvas", pos: [400, 0], size: [300, 300], flags: {}, order: 9, mode: 0,
        properties: {}};
      const open = async (extra) => {
        await app.loadGraphData({id: crypto.randomUUID(), last_node_id: 99, last_link_id: 0, links: [], groups: [],
          version: 0.4, nodes: [...cases.map(([name], i) => loader(name, i)), ...extra]}, true, true, "models-" + extra.length);
        return cases.map((_, i) => app.rootGraph.getNodeById(i + 1).widgets.find(w => w.name === "unet_name").value);
      };
      try {
        const selected = await open([canvas]);
        for (const [i, [saved, want]] of cases.entries()) {
          if (selected[i] !== want) return `${saved} opened as ${selected[i]}, expected ${want}`;
        }
        const others = await open([]);
        if (others.some((name, i) => name !== cases[i][0])) return "changed a workflow without a node of this pack";
      } finally {
        list.splice(0, list.length, ...original);
      }
    }""")
    page.keyboard.press("Escape")
    assert not problem, problem


def check_local_loader(page, example):
    """Example 03 ships with its local LLM bypassed. Choosing the local writer turns it on when its file is there."""
    problem = page.evaluate("""async example => {
      const file = "qwen3vl_8b_fp8_scaled.safetensors";
      const spec = LiteGraph.registered_node_types.CLIPLoader.nodeData.input.required.clip_name;
      const list = Array.isArray(spec[0]) ? spec[0] : spec[1].options;
      const original = [...list];
      const frame = () => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
      try {
        for (const installed of [false, true]) {
          list.splice(0, list.length, ...original.filter(f => f !== file), ...(installed ? [file] : []));
          await app.loadGraphData(structuredClone(example), true, true, "loader-" + installed);
          const writer = app.rootGraph.nodes.find(n => n.type === "MiniMaxH3ProContextIR");
          const loader = writer.getInputNode(writer.findInputSlot("llm"));
          const provider = writer.widgets.find(w => w.name === "provider");
          const says = (text, status) => writer._h3proStatus === status
            && writer.widgets.find(w => w.name === "preview_text").value.includes(text);
          if (loader.mode !== 4) return "the example's loader isn't bypassed";
          provider.value = "local LLM (llm input)";
          provider.callback?.(provider.value);
          if (!installed) {
            if (loader.mode !== 4) return "turned on a loader whose file is missing";
            if (!says(file, "warn")) return "no warning about the missing local LLM";
            continue;
          }
          if (loader.mode !== 0) return "the loader stayed bypassed";
          if (!says("writes the prompt", "ok")) return "no ready message for the local LLM";
          loader.mode = 4;  // as Ctrl+B does
          window.dispatchEvent(new KeyboardEvent("keyup", {key: "b", ctrlKey: true}));
          await frame();
          if (!says("loader is off", "warn")) return "no warning after bypassing the loader";
        }
      } finally {
        list.splice(0, list.length, ...original);
      }
    }""", example)
    page.keyboard.press("Escape")
    assert not problem, problem


def check_canvas_setting(page):
    """Canvas & Timing shows hires_scale only while one of the hires_ outputs that older workflows use is connected."""
    problem = page.evaluate("""async () => {
      const name = "canvas-" + crypto.randomUUID().slice(0, 6);
      await app.loadGraphData({id: crypto.randomUUID(), nodes: [], links: [], groups: [], version: 0.4}, true, true, name);
      const canvas = LiteGraph.createNode("MiniMaxH3ProCanvas"), size = LiteGraph.createNode("MiniMaxH3ProHiResSize");
      app.rootGraph.add(canvas);
      app.rootGraph.add(size);
      const slot = canvas.outputs.findIndex(o => o.name === "hires_width"), input = size.findInputSlot("width");
      const shown = node => !node.widgets.find(w => w.name === "hires_scale").hidden;
      if (shown(canvas)) return "a new node shows the older setting";
      if (!shown(size)) return "Hi-Res Size hides its own setting";
      canvas.connect(slot, size, input);
      if (!shown(canvas)) return "the setting stays hidden while its output is connected";
      const saved = (await app.graphToPrompt()).workflow;
      await app.loadGraphData(structuredClone(saved), true, true, name + "-saved");
      const reopened = app.rootGraph.nodes.find(n => n.type === "MiniMaxH3ProCanvas");
      if (!shown(reopened)) return "an older workflow opens with the setting hidden";
      const target = app.rootGraph.nodes.find(n => n.type === "MiniMaxH3ProHiResSize");
      target.disconnectInput(target.findInputSlot("width"));
      if (shown(reopened)) return "the setting stays after its output was disconnected";
    }""")
    page.keyboard.press("Escape")
    assert not problem, problem
