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
    send("execution_error", retry, node_id=retry["node"], node_type="MiniMaxH3ProCanvas",
         exception_message="Test failure", exception_type="ValueError", traceback=[], executed=[])
    expect(retry, "Run failed.\nLast stage: Retrying A", "error")
    page.keyboard.press("Escape")
