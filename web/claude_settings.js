// The prompt writers' settings for one provider are hidden while the other is selected: the Claude settings
// (claude_model, claude_effort) unless provider is claude, and the local LLM's (temperature, max_tokens) when it is.
// Otherwise a node on the local LLM looks as if Claude were in use, and a node on Claude looks as if temperature
// applied to it. Only the display changes: the inputs keep their place in the schema, and a hidden widget is still
// saved with the workflow and sent with the prompt, so workflows and API prompts saved before this load and run as
// they did. Spec-level advanced=True wouldn't do: the classic canvas has no advanced section and shows those rows,
// and on Nodes 2.0 it would leave an advanced section with nothing in it.
import { app } from "../../scripts/app.js";

const NODES = new Set(["MiniMaxH3ProContextIR", "MiniMaxH3ProImagePrompt", "MiniMaxH3ProRemakePrompt"]);
const CLAUDE = "claude"; // PROVIDERS[0] in minimax_h3_pro/nodes.py and image_prompt.py
const LOCAL = new Set(["temperature", "max_tokens"]); // tooltip "Local LLM only" on each node
// the provider a widget belongs to, or null for one both use
const owner = (w) => (w.name.startsWith("claude_") ? "claude" : LOCAL.has(w.name) ? "local" : null);

const linked = (node, name) => node.inputs?.some((i) => i.widget?.name === name && i.link != null);

function sync(node) {
  const provider = node.widgets?.find((w) => w.name === "provider");
  if (!provider) return;
  // a provider fed by a link could be either, so both sets of settings stay in view
  const active = linked(node, "provider") ? null : provider.value === CLAUDE ? "claude" : "local";
  let changed = false;
  let shown = false;
  for (const w of node.widgets) {
    const of = owner(w);
    if (!of) continue;
    // a linked setting keeps its row, which anchors the link
    const hide = active !== null && of !== active && !linked(node, w.name);
    if (w._h3proHidden === hide) continue;
    w._h3proHidden = hide;
    w.hidden = hide;
    changed = true;
    shown ||= !hide;
  }
  if (!changed) return;
  // Rows that come back may need room. Hiding keeps the node's size: the text boxes take up the space.
  if (shown) node.expandToFitContent?.();
  node.setDirtyCanvas?.(true, true);
}

app.registerExtension({
  name: "MiniMaxH3Pro.ClaudeSettings",
  beforeRegisterNodeDef(nodeType, nodeData) {
    if (!NODES.has(nodeData.name)) return;
    const onConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const r = onConfigure?.apply(this, arguments);
      sync(this); // the saved provider is in place by now
      return r;
    };
    const onConnectionsChange = nodeType.prototype.onConnectionsChange;
    nodeType.prototype.onConnectionsChange = function () {
      const r = onConnectionsChange?.apply(this, arguments);
      sync(this);
      return r;
    };
  },
  nodeCreated(node) {
    if (!NODES.has(node.comfyClass)) return;
    const provider = node.widgets?.find((w) => w.name === "provider");
    if (provider) {
      const callback = provider.callback;
      provider.callback = function () {
        const r = callback?.apply(this, arguments);
        sync(node);
        return r;
      };
    }
    sync(node);
  },
});
