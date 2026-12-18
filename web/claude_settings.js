// The prompt writers' Claude settings (claude_model, claude_effort) apply only when provider is claude. Hide them
// otherwise, so a node on the local LLM doesn't look as if Claude were in use. Only the display changes: the inputs keep
// their place in the schema, and a hidden widget is still saved with the workflow and sent with the prompt, so
// workflows and API prompts saved before this load and run as they did. Spec-level advanced=True wouldn't do: the
// classic canvas has no advanced section and shows those rows.
import { app } from "../../scripts/app.js";

const NODES = new Set(["MiniMaxH3ProContextIR", "MiniMaxH3ProImagePrompt", "MiniMaxH3ProRemakePrompt"]);
const CLAUDE = "claude"; // PROVIDERS[0] in minimax_h3_pro/nodes.py and image_prompt.py
const isClaude = (w) => w.name.startsWith("claude_");

const linked = (node, name) => node.inputs?.some((i) => i.widget?.name === name && i.link != null);

function sync(node) {
  const provider = node.widgets?.find((w) => w.name === "provider");
  if (!provider) return;
  // a provider fed by a link could be either, so its settings stay in view
  const claude = provider.value === CLAUDE || linked(node, "provider");
  let changed = false;
  let shown = false;
  for (const w of node.widgets) {
    if (!isClaude(w)) continue;
    const hide = !claude && !linked(node, w.name); // a linked setting keeps its row, which anchors the link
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
