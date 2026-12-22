// Show only the selected writer's settings. A hidden widget still saves and queues in its original position.
// Choosing the local writer also turns on its bypassed loader.
import { app } from "../../scripts/app.js";
import { showText } from "./run_info.js";

const NODES = new Set(["MiniMaxH3ProContextIR", "MiniMaxH3ProImagePrompt", "MiniMaxH3ProRemakePrompt"]);
const CLAUDE = "claude"; // PROVIDERS[0] in minimax_h3_pro/nodes.py and image_prompt.py
const LOCAL_WRITER = "local LLM (llm input)"; // PROVIDERS[1]
const INCLUDED = "included example prompt";
// An API import can still select the sample after the idea was edited. Watch for the original text.
const UNMATCHED = { inputs: { idea: null } };
const IMAGE = "MiniMaxH3ProImagePrompt";
const REMAKE = "MiniMaxH3ProRemakePrompt";
const FRAMES = ["first_frame", "last_frame"]; // Canvas & Timing outputs in slot order
const CHANGED = "Your inputs have changed.";
const MISSING_KJ = "Install KJNodes for the Set/Get connections. See Dependencies in 01.";
const NO_LOADER = "Connect a vision LLM's loader to llm.";
const LOADER_OFF = "The local LLM's loader is off.";
const LOADER_EMPTY = "The local LLM isn't installed.";
const CHOOSE_WRITER = CHANGED + "\nChoose claude or local LLM (llm input) in provider to write a new prompt.";
const LOCAL = new Set(["temperature", "max_tokens"]); // tooltip "Local LLM only" on each node

const linked = (node, name) => node.inputs?.some((i) => (i.name === name || i.widget?.name === name) && i.link != null);
const widget = (node, name) => node?.widgets?.find((w) => w.name === name);

// Example 12 routes the shared controls through KJNodes Set/Get pairs.
function source(node, name) {
  const input = node?.getInputNode?.(node.findInputSlot(name));
  if (input?.type === "GetNode") return input.findSetter?.(input.graph)?.getInputNode?.(0);
  return input;
}

// The loader connected to llm: whether it runs, and whether its file is on the list that ComfyUI gave this page.
function localLoader(node) {
  const loader = source(node, "llm");
  if (!loader) return null;
  const file = widget(loader, "clip_name");
  const files = file?.options?.values;
  return { loader, file, installed: !Array.isArray(files) || files.includes(file.value),
    off: loader.mode === 2 || loader.mode === 4 }; // muted or bypassed
}

// The examples ship with the loader bypassed. It is lazy, so leaving it on costs nothing when another writer is chosen
// later. A loader whose file isn't there stays off, because ComfyUI refuses to run a graph that names a missing file.
function enableLoader(node) {
  const llm = localLoader(node);
  if (!llm?.off || !llm.installed) return;
  llm.loader.mode = 0;
  llm.loader.setDirtyCanvas?.(true, true);
}

function localStatus(node) {
  const llm = localLoader(node);
  if (!llm) return NO_LOADER;
  if (!llm.installed) {
    return `${LOADER_EMPTY}\nPut ${llm.file.value} in ComfyUI/models/text_encoders/, press R to refresh the lists `
      + `${llm.off ? "and choose local LLM (llm input) again." : "and select it in the loader."}`;
  }
  if (llm.off) return `${LOADER_OFF}\nSelect ${llm.loader.title ?? "it"} and press Ctrl+B to turn it on.`;
  return `The local LLM${llm.file ? ` (${llm.file.value})` : ""} writes the prompt.\nYour inputs stay on this machine.`;
}

// A link overrides the saved toggle. Only a literal Boolean is known before the graph runs.
function switchWidget(node, name) {
  if (!linked(node, name)) return widget(node, name);
  const control = source(node, name);
  if (control?.type === "PrimitiveBoolean" && !linked(control, "value")) return widget(control, "value");
}

function textWidgets(node, name) {
  const input = source(node, name);
  const format = widget(input, "f_string");
  return { format, text: widget(format ? source(input, "values.a") : input, "value") };
}

function inputText(node, name) {
  if (!source(node, name)) return widget(node, name)?.value;
  const { format, text } = textWidgets(node, name);
  if (format && text) return format.value.replace("{a}", () => text.value);
  return text?.value;
}

function faceSwitch(node) {
  const preview = node.getOutputNodes?.(0)?.find((n) => n?.type === "ComfySwitchNode");
  return widget(source(preview, "switch"), "value");
}

// Load Video behind example_video, also when Video to 24 fps sits in between.
const CONVERTER = "MiniMaxH3ProVideoTo24";
function clipFile(node) {
  const clip = source(node, "example_video");
  return widget(clip?.type === CONVERTER ? source(clip, "video") : clip, "file");
}

const frameWidget = (node, name) => widget(source(source(node, name), name), "image");

function videoComponents(node) {
  const frames = source(source(node, "length"), "first_frame");
  return frames?.type === "GetVideoComponents" ? frames : null;
}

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
    video: clipFile(node),
  };
}

function remakeWidgets(node) {
  const pins = source(node, "pins");
  const edit = textWidgets(node, "example_edit");
  return {
    video: clipFile(node),
    edit: edit.text,
    editFormat: edit.format,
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
  let example = Object.hasOwn(examples, id) ? examples[id] : null;
  // API exports lose node properties. Keep the recovered ID when the user switches writers and saves.
  if (!example && (provider.value === INCLUDED || node._h3proExample === UNMATCHED)) {
    const idea = inputText(node, "idea");
    // Examples 03 and 06 share an idea. A disconnected video check in 06 still needs its warning.
    const video = linked(node, "example_video") || !!videoComponents(node);
    const match = Object.keys(examples).find((key) => {
      const scene = examples[key];
      return scene.inputs.idea === idea && (node.comfyClass === REMAKE || !!scene.video === video);
    });
    if (match) {
      node.properties ??= {};
      node.properties.h3pro_example = match;
    }
    example = match ? examples[match] : UNMATCHED;
  }
  provider.options.values = spec.options.filter((v) => example || v !== INCLUDED);
  node._h3proExample = example;
}

function changedInputs(node, scene) {
  if (scene === UNMATCHED) return true;
  return Object.entries(scene.inputs).some(([name, v]) => name === "idea"
    ? inputText(node, name) !== v : linked(node, name) || widget(node, name)?.value !== v);
}

function matchesRemake(node, scene, controls) {
  return controls.video?.value === scene.video && inputText(node, "example_edit") === scene.edit
    && controls.frame?.value === scene.pins[0] && controls.format?.value === "{a}"
    && !["ref_2", "ref_3", "ref_4"].some((name) => source(node, name));
}

// Example 02 assigns two consecutive picture slots to each person. Seeds can change freely.
function matchesPortraits(node, portraits) {
  const photo = source(source(node, "first_frame"), "first_frame");
  const refs = node.inputs.filter((i) => i.link != null && i.name.startsWith("character_refs."));
  if (refs.length !== 2 * portraits.length) return false;
  return portraits.every((expected, index) => {
    const front = "character_refs.picture_" + (2 + index * 2);
    const side = "character_refs.picture_" + (3 + index * 2);
    const generator = source(node, front);
    return generator?.comfyClass === "MiniMaxH3ProGenerateReferences" && source(generator, "image") === photo
      && source(node, side) === generator && node.getInputLink(node.findInputSlot(front))?.origin_slot === 0
      && node.getInputLink(node.findInputSlot(side))?.origin_slot === 1
      && Object.entries(expected).every(([key, v]) => !linked(generator, key) && widget(generator, key)?.value === v);
  });
}

function sceneStatus(node, scene) {
  const value = (name) => name === "idea" ? inputText(node, name) : widget(node, name)?.value;
  const image = node.comfyClass === IMAGE;
  const film = node.properties?.h3pro_example === "12";
  if (film && node.inputs.some((_, index) => {
    const input = node.getInputNode(index);
    return input?.type === "GetNode" && !input.findSetter;
  })) return MISSING_KJ;
  if (scene.swap && faceSwitch(node)?.value === false) return "Refine face is off in 01. The face prompt will be skipped.";
  const remake = node.comfyClass === REMAKE ? remakeWidgets(node) : null;
  const enabled = image || switchWidget(node, "enabled")?.value;
  const enhance = !!remake || switchWidget(node, "enhance")?.value;
  if (enabled === false) {
    if (remake) return film ? "Repaint only. Turn on enabled to run the swap."
      : "Repaint only. Turn on Render the video to use the window prompts.";
    if (scene.portraits) return "Reference views only. Turn on Render the video to use the prompt.";
    return "Writing is off. Turn on enabled to render.";
  }
  const finished = remake ? /subject_definitions:/ : /integrated_multimodal_description:|subject_definitions:/;
  if (enhance === false || (!image && finished.test(value("idea")))) {
    return "Using the text in idea as written. No API call.";
  }
  if (linked(node, "provider")) {
    return "The connected provider selects the writer. Claude may receive your inputs and use API credit.";
  }
  if (enabled !== true || enhance !== true) {
    const notice = `A connection controls ${enabled !== true ? "enabled" : "enhance"} at run time.`;
    return value("provider") === CLAUDE ? notice + " Claude may receive your inputs and use API credit." : notice;
  }
  if (value("provider") === CLAUDE) {
    if (image) return "Claude receives your keyframe idea. A new caption uses API credit.";
    if (scene.portraits) return "Claude receives your photo, connected reference views and text. A new prompt uses API credit.";
    if (scene.caption) return "Claude receives your keyframe and text. A new video prompt uses API credit.";
    if (scene.swap) return "Claude receives your text, the head crop and the full repaint. A new face prompt uses API credit.";
    if (remake) return "Claude receives your text, the repaint and a contact sheet for each window. New prompts use API credit.";
    const count = FRAMES.filter((name) => source(node, name)).length;
    const inputs = ["your text", "your photo and text", "both frames and your text"][count];
    const media = scene.audio ? "recording" : scene.video ? "video" : "";
    const privacy = media ? ` The ${media} stays on your machine.` : "";
    return `Claude receives ${inputs}.${privacy} A new prompt uses API credit.`;
  }
  if (value("provider") !== INCLUDED) return localStatus(node);
  const changed = changedInputs(node, scene);
  if (remake && (changed || !matchesRemake(node, scene, remake))) {
    return film
      ? CHANGED + "\nChoose a writer in 05 and 11. With Refine face off, only 05 needs a writer."
      : CHOOSE_WRITER;
  }
  if (changed) return CHOOSE_WRITER;
  if (image) return "Using the included keyframe caption.\nReady to render. No API key or local LLM needed.";
  if (remake) return "Using the three included window prompts.\nReady to render. No API key or local LLM needed.";
  if (scene.swap) {
    const swap = source(node, "example_swap");
    const sample = swap?._h3proExample;
    if (!sample || widget(swap, "provider")?.value !== INCLUDED || changedInputs(swap, sample)
        || !matchesRemake(swap, sample, remakeWidgets(swap))) {
      return CHANGED + "\nChoose a writer for the face prompt in 11 or turn off Refine face in 01.";
    }
    if (!source(node, "first_frame") || source(node, "last_frame") || !source(node, "character_refs.picture_2")
        || node.inputs.some((i) => i.link != null && i.name.startsWith("character_refs.") && i.name !== "character_refs.picture_2")) {
      return CHOOSE_WRITER;
    }
    return "Using the included face prompt.\nReady to render. No API key or local LLM needed.";
  }
  const timing = timingWidgets(node);
  if (scene.caption) {
    const still = source(node, "example_caption");
    if (!still?._h3proExample || widget(still, "provider")?.value !== INCLUDED
        || switchWidget(still, "enhance")?.value !== true || changedInputs(still, still._h3proExample)) {
      return CHANGED + "\nThe keyframe caption has changed. Choose a writer here for a new video prompt.";
    }
  }
  if (scene.video) {
    const components = videoComponents(node);
    const video = source(node, "example_video");
    if (!video || (components && video !== source(components, "video"))) {
      return CHANGED + "\nConnect the same clip to both example_video and Get Video Components.";
    }
    if (timing.video?.value !== scene.video) {
      return CHANGED + "\nPaste your clip's full prompt into idea, or describe the shot and select a writer.";
    }
    if (timing.expression && timing.expression.value.replace(/\s/g, "") !== "a/24") {
      return CHANGED + "\nRestore a / 24 in Seconds at 24 fps to match the clip's duration.";
    }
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
  if (frameChanged || frames !== scene.length) return CHOOSE_WRITER;
  if (scene.portraits) {
    if (!matchesPortraits(node, scene.portraits)) return CHOOSE_WRITER + "\nCheck the picture order in reference_notes.";
  } else if (node.inputs?.some((i) => i.link != null && i.name.startsWith("character_refs."))) return CHOOSE_WRITER;
  return "Using the included example prompt.\nReady to render. No API key or local LLM needed.";
}

function updateExample(node) {
  if (!node._h3proExample) return;
  const text = sceneStatus(node, node._h3proExample);
  if (text === node._h3proHint) return; // leave the last run report in place until the state changes
  node._h3proHint = text;
  const warns = [MISSING_KJ, CHANGED, NO_LOADER, LOADER_OFF, LOADER_EMPTY].some((start) => text.startsWith(start));
  showText(node, { text: [text] }, warns ? "warn" : undefined);
}

// In Examples 08 and 12 some edits affect both writers. Wrap each callback only once.
function watch(node, subject, event = "callback") {
  if (!subject) return;
  if (!subject._h3proWatching) {
    subject._h3proWatching = new Set();
    const callback = subject[event];
    subject[event] = function () {
      const r = callback?.apply(this, arguments);
      for (const target of subject._h3proWatching) {
        if (target._h3proExample === UNMATCHED) watchExample(target);
        else updateExample(target);
      }
      return r;
    };
  }
  subject._h3proWatching.add(node);
}

// Multiline edits call the widget callback even when the frontend sends no graph change event.
function watchExample(node) {
  // Once an edited API import matches again, watch the controls specific to that example.
  if (node._h3proExample === UNMATCHED) configureExample(node);
  const remake = node.comfyClass === REMAKE;
  const timing = remake ? remakeWidgets(node) : timingWidgets(node);
  // PrimitiveFloat normally shows 6.45 as 6.5. Match Trim Audio Duration's hundredths.
  if (node._h3proExample.audio && timing.seconds?.options && timing.seconds === timing.duration) {
    Object.assign(timing.seconds.options, { precision: 2, step: 0.1, step2: 0.01 });
  }
  const upstream = [...Object.values(textWidgets(node, "idea")), localLoader(node)?.file];
  if (node._h3proExample.video && !remake) watch(node, videoComponents(node), "onConnectionsChange");
  const clip = source(node, "example_video");
  if (clip?.type === CONVERTER) watch(node, clip, "onConnectionsChange");
  if (node._h3proExample.portraits) {
    node._h3proExample.portraits.forEach((expected, index) => {
      const generator = source(node, "character_refs.picture_" + (2 + index * 2));
      upstream.push(...Object.keys(expected).map((key) => widget(generator, key)));
    });
  }
  if (node._h3proExample.swap) upstream.push(faceSwitch(node));
  if (!remake) upstream.push(...FRAMES.map((name) => frameWidget(node, name)));
  const swap = source(node, "example_swap");
  if (swap?._h3proExample) {
    upstream.push(...Object.values(remakeWidgets(swap)), ...Object.values(textWidgets(swap, "idea")),
      ...["provider", ...Object.keys(swap._h3proExample.inputs)].map((name) => widget(swap, name)));
  }
  const still = source(node, "example_caption");
  if (still) upstream.push(...["idea", "aspect_ratio", "provider", "enhance"].map((name) => widget(still, name)));
  for (const control of [source(node, "enabled"), source(node, "enhance"), source(still, "enhance")]) {
    if (control?.type !== "PrimitiveBoolean") continue;
    // An input connected to the Boolean itself overrides its toggle, even if wired later.
    watch(node, control, "onConnectionsChange");
    upstream.push(widget(control, "value"));
  }
  const inputs = [...Object.keys(node._h3proExample.inputs), "enhance", "enabled"];
  for (const w of [...inputs.map((name) => widget(node, name)), ...Object.values(timing), ...upstream]) watch(node, w);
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

function promptWriters() {
  const root = app.rootGraph;
  const graphs = [root, ...(root?.subgraphs?.values?.() ?? [])];
  return graphs.flatMap((graph) => graph?.nodes ?? []).filter((node) => NODES.has(node.comfyClass));
}

app.registerExtension({
  name: "MiniMaxH3Pro.ClaudeSettings",
  setup() {
    // Bypassing the loader calls no widget, and on Nodes 2.0 ComfyUI sends no graph change event for Ctrl+B. Look again
    // after any key or click. An unchanged state leaves the node alone, so a run report stays.
    const refresh = () => requestAnimationFrame(() => promptWriters().forEach(updateExample));
    for (const event of ["keyup", "pointerup"]) window.addEventListener(event, refresh, true);
  },
  refreshComboInNodes() {
    // A model refresh restores the full schema list on every combo, including ordinary Context-IR nodes.
    for (const node of promptWriters()) {
      configureExample(node);
      updateExample(node); // the local LLM may be on the list now
    }
  },
  afterConfigureGraph() {
    // API imports populate inputs after nodeCreated and skip onConfigure. Resolve all writers
    // before attaching watchers because the second writer in 08 and 12 reads the first one.
    const writers = promptWriters();
    for (const node of writers) {
      configureExample(node);
      sync(node);
    }
    for (const node of writers) {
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
        if (provider.value === LOCAL_WRITER) enableLoader(node);
        sync(node);
        updateExample(node);
        return r;
      };
    }
    sync(node);
  },
});
