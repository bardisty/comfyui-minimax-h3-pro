// Copies an example's sample media (photos, video clips, a recording) into ComfyUI's input folder as the example
// opens, so its Load Image, Load Video and Load Audio nodes find their files on the first run. The pack ships the
// media in example_workflows/media/, and ComfyUI serves the template folder at /api/workflow_templates/<pack folder>/.
// Each example lists its samples in extra.minimax_h3_pro_samples, one entry per loader node:
//   {"nodeId": 3, "widget": "file", "file": "media/knight_turbo.mp4"}
// The file goes straight into input/, and the widget holds its name. An entry is skipped once its widget names
// another file, so a saved copy of an example that loads your own media never gets the samples back. A file already
// in the input folder is left as it is. Copying samples never changes the loader's selection. ComfyUI's own
// templates fetch their inputs the same way, from GitHub; this reads them from the installed pack, offline.
// Adapted from Photo Finish's js/samples.js.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const KEY = "minimax_h3_pro_samples";
// the pack's folder under custom_nodes, as ComfyUI serves this script: minimax-h3-pro for a registry install,
// comfyui-minimax-h3-pro for a clone
const PACK = decodeURIComponent(import.meta.url.match(/\/extensions\/([^/?#]+)\//)?.[1] ?? "minimax-h3-pro");
// samples whose copy failed this session, so the warning shows once per file
const warned = new Set();

// a relative path with forward slashes, inside its folder: workflows come from anywhere
const isRelative = (p) => typeof p === "string" && p !== "" && !/(^|\/)\.\.(\/|$)|^\/|\\|:/.test(p);
const baseName = (p) => p.slice(p.lastIndexOf("/") + 1);
const timeout = (ms) => AbortSignal.timeout?.(ms);

// Older examples and FilmComp 09 link to the former examples/media folder on main.
// Repair just those Markdown links in the loaded notes, in both saved widget formats.
function repairSampleLinks(graph, samples) {
  const old = "https://github.com/bardisty/comfyui-minimax-h3-pro/raw/main/examples/";
  const pinned = "https://raw.githubusercontent.com/bardisty/comfyui-minimax-h3-pro/45b8d02eab7fe5263d72586c7e929259d89ca342/example_workflows/";
  const files = samples.map((s) => s?.file).filter((file) => typeof file === "string" && /^media\/[\w.-]+$/.test(file));
  for (const node of graph.nodes ?? []) {
    if (node.type !== "MarkdownNote") continue;
    for (const values of [node.widgets_values, node.widgets_values_named]) {
      const key = Array.isArray(values) ? 0 : "text";
      const text = values?.[key];
      if (typeof text !== "string" || !text.includes(old)) continue;
      for (const file of files) values[key] = values[key].replaceAll(`](${old}${file})`, `](${pinned}${file})`);
    }
  }
}

function savedValue(node, widget, expected) {
  const named = node.widgets_values_named;
  if (named && typeof named === "object" && widget in named) return named[widget];
  const values = node.widgets_values;
  if (Array.isArray(values)) return values.includes(expected) ? expected : undefined;
  return values && typeof values === "object" ? values[widget] : undefined;
}

// asked on every open, so a sample deleted while ComfyUI runs is copied again (switching tabs doesn't open a graph again)
async function inInput(name) {
  const q = `filename=${encodeURIComponent(name)}&type=input`;
  const r = await api.fetchApi(`/view?${q}`, { method: "HEAD", cache: "no-store", signal: timeout(15000) });
  return r.ok;
}

async function copy(file) {
  const path = [PACK, ...file.split("/")].map(encodeURIComponent).join("/");
  // the clips are a few MB, so allow a slow link to a remote ComfyUI
  const src = await api.fetchApi(`/workflow_templates/${path}`, { signal: timeout(120000) });
  if (!src.ok) throw new Error(`the pack doesn't serve ${file} (HTTP ${src.status})`);
  const body = new FormData();
  body.append("image", new File([await src.blob()], baseName(file)));
  body.append("type", "input");
  // no overwrite: ComfyUI keeps an existing file and saves different bytes under a new name
  const up = await api.fetchApi("/upload/image", { method: "POST", body, signal: timeout(120000) });
  if (!up.ok) throw new Error(`upload refused (HTTP ${up.status})`);
}

// Load Image, Load Video and Load Audio list the input files ComfyUI had when the page loaded, and the frontend calls
// a file that isn't on the list missing media, even once it's there. Reload the lists before the nodes are built, as
// the frontend does after copying its own templates' inputs.
async function refreshInputLists() {
  try {
    if (app.reloadNodeDefs) await app.reloadNodeDefs();
    else await app.refreshComboInNodes?.();
  } catch (err) {
    console.warn("[MiniMaxH3Pro] couldn't refresh the input file lists:", err);
  }
}

// Whether the loader's list has the file. The list is what the input folder held when this page last loaded the node
// types, so a file another page copied since is missing from it. A list this page can't read counts as having it.
function onList(type, widget, name) {
  const spec = globalThis.LiteGraph?.registered_node_types?.[type]?.nodeData?.input?.required?.[widget];
  const options = Array.isArray(spec?.[0]) ? spec[0] : spec?.[1]?.options;
  return !Array.isArray(options) || options.includes(name);
}

const describe = (names) => (names.length > 2 ? `${names.length} files` : names.join(" and "));

async function prepareSamples(graph, samples) {
  const copied = [];
  const failed = [];
  const jobs = [];
  const queued = new Set(); // two nodes can load the same file
  let stale = false; // a sample is in the input folder but not on its loader's list yet
  for (const s of samples) {
    const node = (graph.nodes ?? []).find((n) => String(n?.id) === String(s?.nodeId));
    if (!node || !isRelative(s?.file)) continue;
    const name = baseName(s.file);
    if (savedValue(node, s.widget, name) !== name) continue; // it loads something else now
    if (queued.has(name)) continue;
    queued.add(name);
    jobs.push((async () => {
      try {
        if (await inInput(name)) {
          if (!onList(node.type, s.widget, name)) stale = true;
          return;
        }
        await copy(s.file);
        copied.push(name);
      } catch (err) {
        console.warn(`[MiniMaxH3Pro] couldn't copy the sample ${s.file} into the input folder:`, err);
        if (!warned.has(name)) failed.push(name);
        warned.add(name);
      }
    })());
  }
  await Promise.all(jobs);
  if (copied.length || stale) await refreshInputLists();
  // name the files in the example's order, not the order their copies finished
  const inOrder = (names) => [...queued].filter((n) => names.includes(n));
  const toast = app.extensionManager?.toast;
  if (copied.length) {
    toast?.add({ severity: "info", summary: "MiniMax H3 Pro",
      detail: `Copied the example's ${describe(inOrder(copied))} into ComfyUI/input/.`, life: 5000 });
  }
  if (failed.length) {
    toast?.add({ severity: "warn", summary: "MiniMax H3 Pro",
      detail: `Couldn't copy ${describe(inOrder(failed))} into ComfyUI/input/. The pack has the samples in example_workflows/media/.`,
      life: 10000 });
  }
}

app.registerExtension({
  name: "MiniMaxH3Pro.Samples",
  // The frontend waits for this before it builds the nodes, so the loaders find their files on the first draw.
  async beforeConfigureGraph(graph) {
    const samples = graph?.extra?.[KEY];
    if (!Array.isArray(samples) || !samples.length) return;
    try {
      await prepareSamples(graph, samples);
      repairSampleLinks(graph, samples);
    } catch (err) {
      console.warn("[MiniMaxH3Pro] sample media:", err);
    }
  },
});
