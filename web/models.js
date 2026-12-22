// Selects a workflow's model files in the subfolder they're kept in. A workflow names each model by its path under
// ComfyUI/models/<folder>/, and the examples name files directly in that folder. With the same file in
// diffusion_models/minimax/, ComfyUI would report it missing and offer to download it again. This looks the file up by
// name in the loader's own list and selects it before the nodes are built, so nothing counts as missing.
// It only touches workflows that use this pack, only a file that isn't on its loader's list, and only when exactly one
// file on that list has its name.
import { app } from "../../scripts/app.js";

const CATEGORY = "MiniMax H3 Pro";
const MODEL_FILE = /\.(safetensors|sft|ckpt|pt|pth|bin|gguf)$/i;
const fileName = (path) => path.split(/[\\/]/).pop();
const nodeData = (type) => globalThis.LiteGraph?.registered_node_types?.[type]?.nodeData;

// the lists of model files that a node's inputs offer
function modelLists(type) {
  const { required, optional } = nodeData(type)?.input ?? {};
  return [required, optional]
    .flatMap((inputs) => Object.values(inputs ?? {}))
    .map((spec) => (Array.isArray(spec?.[0]) ? spec[0] : spec?.[1]?.options))
    .filter((list) => Array.isArray(list) && list.some((v) => MODEL_FILE.test(v)));
}

function inSubfolder(lists, value) {
  if (typeof value !== "string" || !MODEL_FILE.test(value)) return null;
  if (lists.some((list) => list.includes(value))) return null;
  const name = fileName(value);
  const found = new Set(lists.flat().filter((v) => typeof v === "string" && fileName(v) === name));
  return found.size === 1 ? [...found][0] : null;
}

function selectModels(nodes) {
  const selected = new Set();
  for (const node of nodes) {
    const lists = modelLists(node?.type);
    if (!lists.length) continue;
    // widgets_values is a list, or an object in some packs; widgets_values_named repeats it by input name
    for (const values of [node.widgets_values, node.widgets_values_named]) {
      if (!values || typeof values !== "object") continue;
      for (const [key, value] of Object.entries(values)) {
        const path = inSubfolder(lists, value);
        if (!path) continue;
        values[key] = path;
        selected.add(path);
      }
    }
  }
  return [...selected];
}

app.registerExtension({
  name: "MiniMaxH3Pro.Models",
  // the frontend waits for this before it builds the nodes and looks for missing models
  beforeConfigureGraph(graph) {
    try {
      const nodes = [graph, ...(graph?.definitions?.subgraphs ?? [])].flatMap((g) => g?.nodes ?? []);
      if (!nodes.some((n) => nodeData(n?.type)?.category === CATEGORY)) return;
      const selected = selectModels(nodes);
      if (!selected.length) return;
      app.extensionManager?.toast?.add({ severity: "info", summary: "MiniMax H3 Pro", life: 6000,
        detail: selected.length === 1 ? `Found the workflow's model at ${selected[0]}.`
          : `Found ${selected.length} of the workflow's models in your subfolders and selected them.` });
    } catch (err) {
      console.warn("[MiniMaxH3Pro] couldn't look for models in subfolders:", err);
    }
  },
});
