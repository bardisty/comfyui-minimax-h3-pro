// Hides hires_scale on Canvas & Timing unless one of the node's hires_ outputs is connected. Those outputs are for older
// workflows: any change on Canvas & Timing renders pass 1 again, so the hi-res size is on its own node, Hi-Res Size.
// Shown without a connection, the setting would do nothing but cost that render. A hidden widget still saves and queues.
import { app } from "../../scripts/app.js";

const CANVAS = "MiniMaxH3ProCanvas";
const SETTING = "hires_scale";

function inUse(node) {
  const output = node.outputs?.some((o, slot) => o.name.startsWith("hires_") && node.isOutputConnected(slot));
  return output || !!node.inputs?.some((i, slot) => i.widget?.name === SETTING && node.isInputConnected(slot));
}

function sync(node) {
  const widget = node.widgets?.find((w) => w.name === SETTING);
  if (!widget) return;
  const hide = !inUse(node);
  if (!!widget.hidden === hide) return;
  widget.hidden = hide;
  if (!hide) node.expandToFitContent?.(); // the row that comes back needs its room
  node.setDirtyCanvas?.(true, true);
}

app.registerExtension({
  name: "MiniMaxH3Pro.CanvasSettings",
  nodeCreated(node) {
    if (node.comfyClass === CANVAS) sync(node);
  },
  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== CANVAS) return;
    // a saved workflow has its links in place by onConfigure; an API import connects them afterwards
    for (const event of ["onConfigure", "onConnectionsChange"]) {
      const original = nodeType.prototype[event];
      nodeType.prototype[event] = function () {
        const r = original?.apply(this, arguments);
        sync(this);
        return r;
      };
    }
  },
});
