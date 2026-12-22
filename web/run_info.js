// Shows the text each MiniMax H3 Pro node returns when it runs (the canvas size and duration, the prompt report,
// padding and preset notes) on the node itself, in the same text preview that Preview Any uses. The preview is added
// the first time a node has text, so fresh nodes stay compact, and its text is never saved in the workflow.
// Also tints the readout by outcome (green / amber / red) and labels multiline inputs on classic canvas. While a
// long node runs, the same box shows the stage it is on (sent by minimax_h3_pro/progress.py) until its report arrives,
// or until the run is stopped or fails, when it says so above the last stage. The node that failed says why.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

// KJNodes' MiniMaxH3PromptWeight also starts with "MiniMaxH3Pro".
// Only route progress to types that registered this pack's report handlers.
const reportTypes = new Set();
const PROGRESS_EVENT = "minimax_h3_pro.progress"; // progress.EVENT in minimax_h3_pro/progress.py
const FIRST_STAGE = "starting"; // what a long node says before its first real stage
const LINE_HEIGHT = 15; // px per line of preview text at zoom 1
const PADDING = 28; // the text box's padding and its margin inside the preview, top and bottom together
const MAX_HEIGHT = 24 * LINE_HEIGHT + PADDING; // taller text scrolls inside the preview, with a visible scrollbar
const MIN_HEIGHT_TEXT = 76; // the text box is never shorter than 64 px, plus its 12 px margin
const CHAR_WIDTH = 5.5; // px per character of the 10 px monospace text, to estimate where lines wrap
const ADDED = "h3pro_preview_height"; // node property: the height the preview added to the node, saved with it
// fresh nodes wide enough for their titles and widget labels
const MIN_WIDTH = {
  MiniMaxH3ProEncodeFrames: 300,
  MiniMaxH3ProFastSampling: 300,
  MiniMaxH3ProHiResSize: 350,
  MiniMaxH3ProRegionHiRes: 300,
  MiniMaxH3ProSamplingPreset: 575,
  MiniMaxH3ProVideoTo24: 325,
};
// fresh Context-IR Prompt and H3-Image Prompt tall enough for a few lines in idea
const MIN_HEIGHT = { MiniMaxH3ProContextIR: 760, MiniMaxH3ProImagePrompt: 520 };
// multiline STRING widgets that lose their placeholder once filled on classic canvas (Nodes 2.0 labels them natively)
const MULTILINE_LABELS = { idea: "idea", dialogue: "dialogue", extra: "extra" };

const STATUS_STYLES = {
  ok: { dot: "#4caf7a", border: "rgba(76, 175, 122, 0.42)", bg: "rgba(76, 175, 122, 0.11)" },
  warn: { dot: "#e2a03f", border: "rgba(226, 160, 63, 0.48)", bg: "rgba(226, 160, 63, 0.13)" },
  error: { dot: "#e05a5a", border: "rgba(224, 90, 90, 0.52)", bg: "rgba(224, 90, 90, 0.14)" },
};

const ERROR_RE =
  /^- (?:dialogue line \d+ (?:is missing or reworded|isn't in your text|isn't marked as speech)|missing field\(s\)|(?:#\d+\s+)?(?:missing|empty) section\(s\)|fields out of order|\[Shot [^\]]+\] cut time)|identity vs photo:\s*(?:no face found|-\d+\.\d+|0\.[0-3]\d\d)\b/im;
const WARN_RE =
  /^- |^WARNING:|below H3's trained range|isn't in the Context-IR format|runs below the hi-res|lock_first_frame is on after a ref2va|turbo_lora (?:is set, but|is a 768p LoRA, but|isn't a 768p LoRA)|denoise 1\.0 redraws|reference generation is off|all three views are off|hi-res pass is off|writing is off|off \(stock\)|not a MiniMax H3 model|Sol-Attn unavailable|identity vs photo:\s*0\.[45]\d\d\b/im;

function classifyStatus(text) {
  if (!text || !text.trim()) return null;
  if (ERROR_RE.test(text)) return "error";
  if (WARN_RE.test(text)) return "warn";
  return "ok";
}

// a stage has no color of its own, but warnings that are known before a long render show under it in amber
const stageStatus = (text) => (/^- /m.test(text) ? "warn" : null);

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

// node ids come from the workflow file, so escape them before they go into a selector
const nodeSelector = (id) => `[data-node-id="${CSS.escape(String(id))}"]`;

function findPreviewArea(node, text) {
  if (node.id != null) {
    const vueArea = document.querySelector(`${nodeSelector(node.id)} .widget-text-preview textarea`);
    if (vueArea) return vueArea;
  }
  const preview = node.widgets?.find((w) => w.name === "preview_text");
  const el = preview?.inputEl ?? preview?.element;
  if (el?.tagName === "TEXTAREA") return el;
  const fromEl = el?.querySelector?.("textarea") ?? null;
  if (fromEl) return fromEl;
  // last resort, for a frontend that keeps the widget's element elsewhere
  for (const t of document.querySelectorAll("textarea")) {
    if (t.value === text) return t;
  }
  return null;
}

function stylePreviewArea(area, status) {
  if (!area) return;
  // no status (a stage still running) clears the tint an earlier report left
  const st = STATUS_STYLES[status];
  area.style.border = st ? `1px solid ${st.border}` : "";
  area.style.borderRadius = st ? "6px" : "";
  area.style.backgroundColor = st ? st.bg : "";
}

// On classic canvas, multiline text widgets drop their placeholder once they have text, leaving unlabeled boxes.
// ComfyUI mounts .dom-widget overlays lazily as nodes enter the viewport, so check both on create and on draw.
// Nodes 2.0 already draws a header above each textarea (and leaves w.element.parentElement null), so skip it there.
function ensureMultilineLabels(node) {
  const widgets = (node.widgets || []).filter((w) => w.type === "customtext" && MULTILINE_LABELS[w.name]);
  if (!widgets.length) return true;
  if (node.id != null && document.querySelector(nodeSelector(node.id))) return true;
  let allDone = true;
  for (const w of widgets) {
    const el = w.inputEl || w.element;
    const parent = el?.parentElement;
    if (!parent || !parent.classList?.contains("dom-widget")) {
      allDone = false;
      continue;
    }
    if (parent.querySelector(".h3pro-field-label")) continue;
    const label = document.createElement("div");
    label.className = "h3pro-field-label";
    label.textContent = MULTILINE_LABELS[w.name];
    Object.assign(label.style, {
      font: "11px/16px sans-serif",
      height: "18px",
      boxSizing: "border-box",
      color: "rgba(255, 255, 255, 0.58)",
      padding: "0 4px 2px",
      pointerEvents: "none",
      userSelect: "none",
    });
    parent.insertBefore(label, el);
    el.style.setProperty("height", "calc(100% - 18px)", "important");
    el.style.boxSizing = "border-box";
  }
  return allDone;
}

function labelMultilineWidgets(node) {
  let frames = 0;
  const attach = () => {
    if (ensureMultilineLabels(node)) return;
    if (++frames < 45) requestAnimationFrame(attach);
  };
  requestAnimationFrame(attach);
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

// status: from the text for a report; stageStatus for a stage still running, where null is no color and no dot
export function showText(node, output, status) {
  const text = textOf(output);
  if (!text) return;
  node._h3proStatus = status === undefined ? classifyStatus(text) : status;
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
  const area = findPreviewArea(node, text);
  if (area) stylePreviewArea(area, node._h3proStatus);
  // wait until the box has its place in the node: a box that isn't laid out yet is narrow and wraps every few letters
  if (!area || area.clientWidth < node.size[0] * 0.6 || area.clientHeight < node.properties[ADDED] - 40) return;
  node._h3proMeasure = null;
  if (area.scrollHeight > area.clientHeight) fit(node, area.scrollHeight + (node.properties[ADDED] - area.clientHeight));
  // text past the cap scrolls: show the scrollbar, so the user can tell there is more
  requestAnimationFrame(() => {
    stylePreviewArea(area, node._h3proStatus);
    const more = area.scrollHeight > area.clientHeight + 1;
    area.style.overflowY = more ? "scroll" : "";
    area.style.scrollbarColor = more ? "rgba(255, 255, 255, 0.45) transparent" : "";
  });
}

// Stages no report has replaced yet, by "<workflow id> <node id>". A stage names the workflow that queued its run, so
// it only ever touches a node of that workflow while it is the one open, never a same-numbered node in another tab.
const staged = new Map();
const stageKey = (workflowId, nodeId) => `${workflowId} ${nodeId}`;

// the stage's node, while its workflow is the one open; the server names a node inside a subgraph by its path, "12:2"
function stageNode(stage) {
  if (!stage.workflowId || stage.workflowId !== app.rootGraph?.id) return null;
  let graph = app.rootGraph;
  let node = null;
  for (const id of stage.nodeId.split(":")) {
    node = graph?.getNodeById?.(id);
    graph = node?.subgraph;
  }
  return reportTypes.has(node?.type) ? node : null;
}

function showStage({ node: nodeId, text, prompt_id: promptId, workflow_id: workflowId } = {}) {
  if (nodeId == null || !text) return;
  const stage = { workflowId: workflowId || app.rootGraph?.id, nodeId: String(nodeId), text, promptId };
  staged.set(stageKey(stage.workflowId, stage.nodeId), stage);
  const node = stageNode(stage);
  if (node) showText(node, { text: [text] }, stageStatus(text));
}

const ENDED = {
  stopped: ["Run stopped.", "warn"],
  failed: ["Run failed.", "error"],
  done: ["Finished.", null], // a node whose report never reached this page
};

function showEnded(node, stage) {
  if (stage.report) return showText(node, stage.report);
  const [head, status] = ENDED[stage.ended];
  const lines = [head];
  if (stage.reason) lines.push(stage.reason);
  if (stage.text && stage.text !== FIRST_STAGE) lines.push(`Last stage: ${stage.text}`);
  showText(node, { text: [lines.join("\n")] }, status);
}

// ComfyUI shows an error's text only in its Errors panel, which starts closed. Keep it for the node that failed, also
// for one that has no stages, so that endStages shows it there now or when the node's tab opens again.
function keepReason({ node_id: id, node_type: type, exception_message: message, prompt_id: promptId,
  workflow_id: workflow } = {}) {
  const reason = String(message ?? "").trim();
  if (id == null || !reason || !reportTypes.has(type)) return;
  const workflowId = workflow || app.rootGraph?.id;
  const nodeId = String(id);
  const key = stageKey(workflowId, nodeId);
  const stage = staged.get(key);
  const text = stage && !stage.ended && stage.promptId === promptId ? stage.text : null;
  staged.set(key, { workflowId, nodeId, text, promptId, reason });
}

// ComfyUI keeps a tab's nodes, text and all, while another tab is open, but hands a node its report only while its
// workflow is the one open, and only in the tab that queued the run. The report reaches this page either way, so it
// is kept for a staged node in the background and shown when that tab opens again. An open node shows it at once:
// ComfyUI does too when this is the tab that queued the run, but not in a copy of the workflow opened since.
function keepReport({ node: nodeId, prompt_id: promptId, output } = {}) {
  if (nodeId == null || !promptId || !textOf(output)) return;
  for (const [key, stage] of staged) {
    if (stage.ended || stage.nodeId !== String(nodeId) || stage.promptId !== promptId) continue;
    const node = stageNode(stage);
    if (node) {
      staged.delete(key);
      showText(node, output);
      continue;
    }
    stage.ended = "done";
    stage.report = output;
  }
}

function reviveStages() {
  for (const [key, stage] of staged) {
    const node = stageNode(stage);
    if (!node) continue;
    if (!stage.ended) {
      showText(node, { text: [stage.text] }, stageStatus(stage.text));
      continue;
    }
    staged.delete(key);
    showEnded(node, stage);
  }
}

// A run that stops or fails sends no report, so a stage would read as if its node were still at work. A node that has
// reported is left alone. In a background tab the outcome waits for the tab to open again.
function endStages(detail, outcome) {
  for (const [key, stage] of staged) {
    if (stage.ended || (detail?.prompt_id && stage.promptId && stage.promptId !== detail.prompt_id)) continue;
    stage.ended = outcome;
    const node = stageNode(stage);
    if (!node) continue;
    staged.delete(key);
    showEnded(node, stage);
  }
}

app.registerExtension({
  name: "MiniMaxH3Pro.RunInfo",
  setup() {
    api.addEventListener(PROGRESS_EVENT, (event) => showStage(event.detail ?? {}));
    api.addEventListener("executed", (event) => keepReport(event.detail ?? {}));
    api.addEventListener("execution_interrupted", (event) => endStages(event.detail, "stopped"));
    api.addEventListener("execution_error", (event) => {
      keepReason(event.detail ?? {});
      endStages(event.detail, "failed");
    });
    api.addEventListener("execution_success", (event) => endStages(event.detail, "done"));
    // switching workflow tabs swaps in that tab's graph without configuring it again
    app.canvas?.canvas?.addEventListener("litegraph:set-graph", () => requestAnimationFrame(reviveStages));
  },
  // A workflow loaded afresh (an example opened again, which keeps its id) is a new copy: an earlier copy's run that
  // already ended doesn't belong on it, while a run still going does. A frontend that rebuilds a tab's graph when the
  // tab opens also lands here.
  afterConfigureGraph() {
    for (const [key, stage] of staged) {
      if (stage.ended && stage.workflowId === app.rootGraph?.id) staged.delete(key);
    }
    reviveStages();
  },
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (!nodeData.name.startsWith("MiniMaxH3Pro") || nodeData.category !== "MiniMax H3 Pro") return;
    reportTypes.add(nodeData.name);
    const onNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = onNodeCreated?.apply(this, arguments);
      const min = MIN_WIDTH[nodeData.name];
      if (min && this.size[0] < min) this.setSize([min, this.size[1]]);
      const minH = MIN_HEIGHT[nodeData.name];
      if (minH && this.size[1] < minH) this.setSize([this.size[0], minH]);
      labelMultilineWidgets(this);
      return r;
    };
    const onConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const r = onConfigure?.apply(this, arguments);
      labelMultilineWidgets(this);
      return r;
    };
    const onDrawForeground = nodeType.prototype.onDrawForeground;
    nodeType.prototype.onDrawForeground = function (ctx) {
      const r = onDrawForeground?.apply(this, arguments);
      if (!this.flags?.collapsed) {
        ensureMultilineLabels(this);
        const st = STATUS_STYLES[this._h3proStatus];
        if (st && ctx) {
          const titleH = window.LiteGraph?.NODE_TITLE_HEIGHT ?? 30;
          ctx.save();
          ctx.fillStyle = st.dot;
          ctx.beginPath();
          ctx.arc(this.size[0] - 14, -titleH / 2, 4.5, 0, Math.PI * 2);
          ctx.fill();
          ctx.restore();
        }
      }
      return r;
    };
    const onExecuted = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (output) {
      onExecuted?.apply(this, arguments);
      // keepReport forgets this node's stage: it reads the same report from the executed event, by the node's full
      // path (a node inside a subgraph has its own id there, not its path) and the run's prompt id
      showText(this, output);
    };
  },
});
