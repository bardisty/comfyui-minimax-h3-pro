// Show only the selected writer's settings. A hidden widget still saves and queues in its original position.
import { app } from "../../scripts/app.js";
import { showText } from "./run_info.js";

const NODES = new Set(["MiniMaxH3ProContextIR", "MiniMaxH3ProImagePrompt", "MiniMaxH3ProRemakePrompt"]);
const CLAUDE = "claude"; // PROVIDERS[0] in minimax_h3_pro/nodes.py and image_prompt.py
const INCLUDED = "included example prompt";
const IMAGE = "MiniMaxH3ProImagePrompt";
const REMAKE = "MiniMaxH3ProRemakePrompt";
const FRAMES = ["first_frame", "last_frame"]; // Canvas & Timing outputs in slot order
const CHANGED = "Your inputs have changed.";
const CHOOSE_WRITER = CHANGED + "\nChoose claude or local LLM (llm input) in provider to write a new prompt.";
const LOCAL = new Set(["temperature", "max_tokens"]); // tooltip "Local LLM only" on each node

const linked = (node, name) => node.inputs?.some((i) => i.widget?.name === name && i.link != null);
const widget = (node, name) => node?.widgets?.find((w) => w.name === name);
const source = (node, name) => node?.getInputNode?.(node.findInputSlot(name));
const frameWidget = (node, name) => widget(source(source(node, name), name), "image");

// Example 05 shares a length control with the audio trim. Example 06 counts the loaded frames.
function timingWidgets(node) {
  const canvas = source(node, "length");
  const trim = source(node, "example_audio");
  const number = (n, name) => {
    const control = source(n, name);
    return control ? widget(control, "value") : widget(n, name);
  };
  return {
    seconds: number(canvas, "seconds"),
    expression: widget(source(canvas, "seconds"), "expression"),
    recording: widget(source(trim, "audio"), "audio"),
    start: number(trim, "start_index"),
    duration: number(trim, "duration"),
    video: widget(source(node, "example_video"), "file"),
  };
}

function remakeWidgets(node) {
  const pins = source(node, "pins");
  return {
    render: widget(source(node, "enabled"), "value") ?? widget(node, "enabled"),
    video: widget(source(node, "example_video"), "file"),
    edit: widget(source(node, "example_edit"), "value"),
    frame: widget(source(pins, "values.a"), "value"),
    format: widget(pins, "f_string"),
  };
}

// The schema accepts the option for API runs. Offer it in the editor only on a writer from the example,
// including after it was saved with another provider. Never modify the shared list of combo choices.
function configureExample(node) {
  if (!NODES.has(node.comfyClass)) return;
  const provider = widget(node, "provider");
  const spec = node.constructor.nodeData?.input?.required?.provider?.[1];
  if (!provider?.options || !spec?.options?.includes(INCLUDED)) return;
  const examples = spec.h3pro_examples ?? {};
  const id = node.properties?.h3pro_example;
  const included = provider.value === INCLUDED;
  // API-format exports lack node properties. Match their original idea the same way as the server.
  let example = Object.hasOwn(examples, id) ? examples[id] : null;
  if (!example && included) {
    const video = node.inputs?.some((i) => i.name === "example_video" && i.link != null);
    example = Object.values(examples).find((s) => s.inputs.idea === widget(node, "idea")?.value && !!s.video === video);
  }
  const available = example || included;
  provider.options.values = spec.options.filter((v) => available || v !== INCLUDED);
  node._h3proExample = example;
}

function changedInputs(node, scene) {
  return Object.entries(scene.inputs).some(([name, v]) => linked(node, name) || widget(node, name)?.value !== v);
}

function sceneStatus(node, scene) {
  const value = (name) => widget(node, name)?.value;
  const image = node.comfyClass === IMAGE;
  const remake = node.comfyClass === REMAKE ? remakeWidgets(node) : null;
  if (remake && !remake.render?.value) return "Repaint only. Turn on Render the video to use the window prompts.";
  if (!image && !remake && !value("enabled")) return "Writing is off. Turn on enabled to render.";
  const finished = remake ? /subject_definitions:/ : /integrated_multimodal_description:|subject_definitions:/;
  if ((!remake && !value("enhance")) || (!image && finished.test(value("idea")))) {
    return "Using the text in idea as written. No API call.";
  }
  if (linked(node, "provider")) return "The connected provider selects the prompt writer.";
  if (value("provider") === CLAUDE) {
    if (image) return "Claude receives your keyframe idea. A new caption uses API credit.";
    if (scene.caption) return "Claude receives your keyframe and text. A new video prompt uses API credit.";
    if (remake) return "Claude receives your text, the repaint and a contact sheet for each window. New prompts use API credit.";
    const count = FRAMES.filter((name) => source(node, name)).length;
    const inputs = ["your text", "your photo and text", "both frames and your text"][count];
    const media = scene.audio ? "recording" : scene.video ? "video" : "";
    const privacy = media ? ` The ${media} stays on your machine.` : "";
    return `Claude receives ${inputs}.${privacy} A new prompt uses API credit.`;
  }
  if (value("provider") !== INCLUDED) return "If Local prompt LLM is bypassed, select it and press Ctrl+B to enable it.";
  if (changedInputs(node, scene)) return CHOOSE_WRITER;
  if (image) return "Using the included keyframe caption.\nReady to render. No API key or local LLM needed.";
  if (remake) {
    if (remake.video?.value !== scene.video || remake.edit?.value !== scene.edit
        || remake.frame?.value !== scene.pins[0] || remake.format?.value !== "{a}"
        || ["ref_2", "ref_3", "ref_4"].some((name) => source(node, name))) return CHOOSE_WRITER;
    return "Using the three included window prompts.\nReady to render. No API key or local LLM needed.";
  }
  const timing = timingWidgets(node);
  if (scene.caption) {
    const still = source(node, "example_caption");
    if (!still?._h3proExample || widget(still, "provider")?.value !== INCLUDED
        || !widget(still, "enhance")?.value || changedInputs(still, still._h3proExample)) {
      return CHANGED + "\nThe keyframe caption has changed. Choose a writer here for a new video prompt.";
    }
  }
  if (scene.video && timing.video?.value !== scene.video) {
    return CHANGED + "\nPaste your clip's full prompt into idea, or describe the shot and select a writer.";
  }
  if (scene.video && timing.expression && timing.expression.value.replace(/\s/g, "") !== "a/24") {
    return CHANGED + "\nRestore a / 24 in Seconds at 24 fps to match the clip's duration.";
  }
  const audioChanged = scene.audio && (timing.recording?.value !== scene.audio.file
    || timing.start?.value !== scene.audio.start_index || timing.duration?.value !== scene.audio.duration);
  if (audioChanged) return CHOOSE_WRITER + "\nPlay Trimmed recording and update dialogue to match the words you hear.";
  const frameChanged = FRAMES.some((name, slot) => {
    const link = node.getInputLink?.(node.findInputSlot(name));
    if (scene.caption && name === "first_frame") return link?.origin_slot !== slot || !source(source(node, name), name);
    if (!scene[name]) return !!source(node, name);
    // Swapping the two canvas outputs keeps the same image filenames upstream.
    return (link && link.origin_slot !== slot) || frameWidget(node, name)?.value !== scene[name];
  });
  // The server checks the clip and counts its decoded frames when duration is automatic.
  const seconds = scene.video && timing.expression ? scene.length / 24 : timing.seconds?.value;
  const frames = 5 + 17 * Math.ceil((seconds * 24 - 5 - 1e-6) / 17);
  const changed = frameChanged || frames !== scene.length
    || node.inputs?.some((i) => i.link != null && i.name.startsWith("character_refs."));
  if (changed) return CHOOSE_WRITER;
  return "Using the included example prompt.\nReady to render. No API key or local LLM needed.";
}

function updateExample(node) {
  if (!node._h3proExample) return;
  const text = sceneStatus(node, node._h3proExample);
  if (text === node._h3proHint) return; // leave the last run report in place until the state changes
  node._h3proHint = text;
  showText(node, { text: [text] }, text.startsWith(CHANGED) ? "warn" : undefined);
}

// Multiline edits call the widget callback even when the frontend sends no graph change event.
function watchExample(node) {
  const remake = node.comfyClass === REMAKE;
  const timing = remake ? remakeWidgets(node) : timingWidgets(node);
  // PrimitiveFloat normally shows 6.45 as 6.5. Match Trim Audio Duration's hundredths.
  if (node._h3proExample.audio && timing.seconds?.options && timing.seconds === timing.duration) {
    Object.assign(timing.seconds.options, { precision: 2, step: 0.1, step2: 0.01 });
  }
  const images = remake ? [] : FRAMES.map((name) => frameWidget(node, name));
  const still = source(node, "example_caption");
  if (still) images.push(...["idea", "aspect_ratio", "provider", "enhance"].map((name) => widget(still, name)));
  const inputs = [...Object.keys(node._h3proExample.inputs), "enhance", "enabled"];
  for (const w of [...inputs.map((name) => widget(node, name)), ...Object.values(timing), ...images]) {
    if (!w) continue;
    // In Example 08 changes to the still affect both writers.
    if (w._h3proWatching) {
      w._h3proWatching.add(node);
      continue;
    }
    w._h3proWatching = new Set([node]);
    const callback = w.callback;
    w.callback = function () {
      const r = callback?.apply(this, arguments);
      for (const target of w._h3proWatching) updateExample(target);
      return r;
    };
  }
  updateExample(node);
}

function sync(node) {
  const provider = widget(node, "provider");
  if (!provider) return;
  // a provider fed by a link could be either, so both sets of settings stay in view
  const active = linked(node, "provider") ? null : provider.value;
  let changed = false;
  let shown = false;
  for (const w of node.widgets) {
    let visible;
    if (w.name.startsWith("claude_")) visible = active === CLAUDE;
    else if (LOCAL.has(w.name)) visible = active !== CLAUDE && active !== INCLUDED;
    else if (node._h3proExample && (w.name === "seed" || w.name === "control_after_generate")) visible = active !== INCLUDED;
    else continue;
    // a linked setting keeps its row, which anchors the link
    const hide = active !== null && !visible && !linked(node, w.name);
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
  refreshComboInNodes() {
    // A model refresh restores the full schema list on every combo, including ordinary Context-IR nodes.
    for (const node of app.rootGraph?.nodes ?? []) configureExample(node);
  },
  afterConfigureGraph() {
    for (const node of app.rootGraph?.nodes ?? []) {
      if (node._h3proExample) watchExample(node);
    }
  },
  beforeRegisterNodeDef(nodeType, nodeData) {
    if (!NODES.has(nodeData.name)) return;
    const onConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const r = onConfigure?.apply(this, arguments);
      configureExample(this);
      sync(this); // the saved provider is in place by now
      return r;
    };
    const onConnectionsChange = nodeType.prototype.onConnectionsChange;
    nodeType.prototype.onConnectionsChange = function () {
      const r = onConnectionsChange?.apply(this, arguments);
      sync(this);
      if (this._h3proExample && !app.configuringGraph) watchExample(this);
      return r;
    };
  },
  nodeCreated(node) {
    if (!NODES.has(node.comfyClass)) return;
    configureExample(node);
    const provider = widget(node, "provider");
    if (provider) {
      const callback = provider.callback;
      provider.callback = function () {
        const r = callback?.apply(this, arguments);
        sync(node);
        updateExample(node);
        return r;
      };
    }
    sync(node);
  },
});
