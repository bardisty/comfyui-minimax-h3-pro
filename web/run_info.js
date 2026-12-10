// Shows the text each MiniMax H3 Pro node returns when it runs (the canvas size and duration, the prompt report,
// padding and preset notes) on the node itself, in the same text preview that Preview Any uses. The preview is added
// the first time a node has text, so fresh nodes stay compact, and its text is never saved in the workflow.
import { app } from "../../scripts/app.js";

const PREFIX = "MiniMaxH3Pro";
const LINE_HEIGHT = 15; // px per line of preview text at zoom 1
const PADDING = 28; // the text box's padding and its margin inside the preview, top and bottom together
const MAX_HEIGHT = 24 * LINE_HEIGHT + PADDING; // taller text scrolls inside the preview, with a visible scrollbar
const MIN_HEIGHT_TEXT = 76; // the text box is never shorter than 64 px, plus its 12 px margin
const CHAR_WIDTH = 5.5; // px per character of the 10 px monospace text, to estimate where lines wrap
const ADDED = "h3pro_preview_height"; // node property: the height the preview added to the node, saved with it
// fresh nodes wide enough for their titles and widget labels
const MIN_WIDTH = {
  MiniMaxH3ProEncodeFrames: 300,
  MiniMaxH3ProRegionHiRes: 300,
  MiniMaxH3ProSamplingPreset: 575,
};
// fresh Context-IR Prompt and H3-Image Prompt tall enough for a few lines in idea
const MIN_HEIGHT = { MiniMaxH3ProContextIR: 760, MiniMaxH3ProImagePrompt: 520 };

function textOf(output) {
  const text = output?.text;
  if (text == null) return "";
  return Array.isArray(text) ? text.filter((t) => t != null).join("\n\n") : String(text);
}

function estimate(text, width) {
  const perLine = Math.max(20, Math.floor((width - 60) / CHAR_WIDTH));
  const lines = text.split("\n").reduce((n, line) => n + Math.max(1, Math.ceil(line.length / perLine)), 0);
  return lines * LINE_HEIGHT + PADDING;
}

// The preview takes exactly `height`, so the node's own text boxes keep the space they had, and the node grows by
// whatever the preview needs beyond the height it already added (saved in its properties, so a node reopened from a
// saved workflow doesn't grow twice). A node never shrinks.
function fit(node, height) {
  height = Math.max(MIN_HEIGHT_TEXT, Math.min(MAX_HEIGHT, Math.ceil(height)));
  const preview = node.widgets?.find((w) => w.name === "preview_text");
  if (!preview?.options) return;
  node.properties ??= {};
  const added = node.properties[ADDED] ?? 0;
  const target = Math.max(height, added);
  preview.options.getMinHeight = () => target;
  preview.options.getMaxHeight = () => target;
  const wanted = Math.max(node.size[1] + target - added, node.computeSize()[1]);
  node.properties[ADDED] = target;
  if (wanted > node.size[1]) node.setSize([node.size[0], wanted]);
  node.setDirtyCanvas?.(true, true);
}

function showText(node, output) {
  const text = textOf(output);
  if (!text) return;
  const previews = window.comfyAPI?.textPreviewWidgets;
  if (!previews?.addTextPreviewWidgets) return; // a frontend without the shared text preview
  if (!node.widgets?.some((w) => w.name === "preview_text")) {
    const size = [...node.size];
    previews.addTextPreviewWidgets(node);
    // a status line has no use for the Plain text / Markdown switch
    const mode = node.widgets.find((w) => w.name === "preview_mode");
    if (mode) mode.hidden = true;
    node.setSize(size); // adding the widgets resized the node; fit() decides the size
  }
  if (previews.updateTextPreviewWidgets) {
    previews.updateTextPreviewWidgets(node, output);
  } else {
    // frontend 1.61 dropped the update helper and fills the preview only for Preview Any and Save Text; the widget's
    // own value setter writes the text where the preview reads it
    const preview = node.widgets.find((w) => w.name === "preview_text");
    if (preview) preview.value = text;
  }
  fit(node, estimate(text, node.size[0]));
  node._h3proMeasure = text;
  if (node._h3proRaf != null) cancelAnimationFrame(node._h3proRaf);
  // check the drawn text against the estimate once its box exists (only while the node is on screen)
  let frames = 0;
  const check = () => {
    node._h3proRaf = null;
    if (!node._h3proMeasure) return;
    measure(node);
    if (node._h3proMeasure && ++frames < 60) node._h3proRaf = requestAnimationFrame(check);
  };
  node._h3proRaf = requestAnimationFrame(check);
}

// Fit the preview to the drawn text's real height, which the estimate can miss by a line.
function measure(node) {
  const text = node._h3proMeasure;
  // the node's own text box; two nodes can show the same text
  const preview = node.widgets?.find((w) => w.name === "preview_text");
  let area = preview?.element?.querySelector?.("textarea") ?? null;
  if (!area) {
    for (const t of document.querySelectorAll("textarea")) {
      if (t.value === text) {
        area = t;
        break;
      }
    }
  }
  // wait until the box has its place in the node: a box that isn't laid out yet is narrow and wraps every few letters
  if (!area || area.clientWidth < node.size[0] * 0.6 || area.clientHeight < node.properties[ADDED] - 40) return;
  node._h3proMeasure = null;
  if (area.scrollHeight > area.clientHeight) fit(node, area.scrollHeight + (node.properties[ADDED] - area.clientHeight));
  // text past the cap scrolls: show the scrollbar, so the user can tell there is more
  requestAnimationFrame(() => {
    const more = area.scrollHeight > area.clientHeight + 1;
    area.style.overflowY = more ? "scroll" : "";
    area.style.scrollbarColor = more ? "rgba(255, 255, 255, 0.45) transparent" : "";
  });
}

app.registerExtension({
  name: "MiniMaxH3Pro.RunInfo",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (!nodeData.name.startsWith(PREFIX)) return;
    const onNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = onNodeCreated?.apply(this, arguments);
      const min = MIN_WIDTH[nodeData.name];
      if (min && this.size[0] < min) this.setSize([min, this.size[1]]);
      const minH = MIN_HEIGHT[nodeData.name];
      if (minH && this.size[1] < minH) this.setSize([this.size[0], minH]);
      return r;
    };
    const onExecuted = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (output) {
      onExecuted?.apply(this, arguments);
      showText(this, output);
    };
  },
});
